"""Phase 13: a second LLM rates the explanations (LLM as judge).

For every test pair the judge sees the parent, the reply and one explanation (written by another LLM) and answers two
questions, without being told the gold label:
  accurate: "yes" | "partly" | "no"  is what the explanation says about the reply correct?
  relation: "yes" | "no"             does it say how the reply relates to the parent (what it answers, whom it addresses)?
One JSON line per (dataset, explanation kind, idx); the file is appended after every batch and finished lines are
skipped, so an interrupted session continues where it stopped (copy an earlier file in with --resume_from).

The judge must be a different LLM from the one that wrote the explanations (here OLMo judges Qwen's).

Sanity check of the judge (Phase 14): a KIND ending in "_shuf" (e.g. rel_shuf) gives every pair the explanation of
another pair of the same set (a fixed derangement, seed --shuffle_seed), i.e. an explanation known to be wrong. A useful
judge rejects most of them; the record keeps the pair the explanation came from (explanation_from).

Example (Kaggle, 2 x T4):
  python judge_llm.py --model allenai/OLMo-2-1124-7B-Instruct --out /kaggle/working/judge/judge.jsonl \
      --item yu rel data/counter_context/data llm/llm_outputs.jsonl reddit \
      --item yu gen data/counter_context/data llm_generic/llm_outputs.jsonl reddit
"""

import argparse
import json
import os
import random
import re
import shutil
import time

from generate_llm import generate, load_llm, load_pairs

SYSTEM = {"reddit": "You check explanations of Reddit conversations written by another AI. You answer only with JSON.",
          "twitter_hinglish": ("You check explanations of Twitter conversations written by another AI. Tweets may be in "
                               "Hindi, English or code-mixed Hindi-English (Hinglish). You answer only with JSON.")}

PROMPT = """Earlier message(s) in the conversation:
\"\"\"{context}\"\"\"

Reply:
\"\"\"{target}\"\"\"

Explanation of the reply, written by another AI:
\"\"\"{explanation}\"\"\"

Return a JSON object with three keys:
"accurate": "yes" if what the explanation says about the reply is correct, "partly" if it is partly correct or misses the main point of the reply, "no" if it is wrong or describes something that is not in the reply.
"relation": "yes" if the explanation says how the reply relates to the earlier message(s) (what it responds to or whom it addresses), "no" if it only describes the reply on its own.
"reason": one short sentence.
Do not judge whether the reply is hateful or offensive. Return only the JSON object."""

ACCURATE = ("yes", "partly", "no")


def parse(text):
    """(accurate, relation, reason, parse_ok); a regex fallback for malformed JSON."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if m:
        try:
            o = json.loads(m.group(0))
            acc, rel = str(o.get("accurate", "")).strip().lower(), str(o.get("relation", "")).strip().lower()
            if acc in ACCURATE and rel in ("yes", "no"):
                return acc, rel, " ".join(str(o.get("reason", "")).split()), True
        except json.JSONDecodeError:
            pass
    am = re.search(r'"?accurate"?\s*:\s*"?(yes|partly|no)', text or "", re.I)
    rm = re.search(r'"?relation"?\s*:\s*"?(yes|no)', text or "", re.I)
    return (am.group(1).lower() if am else "unknown", rm.group(1).lower() if rm else "unknown",
            " ".join((text or "").split())[:300], False)


def derangement(ids, seed):
    """{id: other id}: a random cycle through all ids, so no id keeps its own explanation."""
    order = list(ids)
    random.Random(seed).shuffle(order)
    return {a: order[(k + 1) % len(order)] for k, a in enumerate(order)}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="allenai/OLMo-2-1124-7B-Instruct")
    p.add_argument("--item", nargs=5, action="append", required=True,
                   metavar=("DATASET", "KIND", "DATA_DIR", "LLM_FILE", "DOMAIN"),
                   help="one set to judge: dataset name, explanation kind (rel / gen), data dir, explanation file "
                        "(generate_llm.py output), domain (reddit / twitter_hinglish); repeat for more sets")
    p.add_argument("--split", default="test")
    p.add_argument("--out", required=True)
    p.add_argument("--resume_from", nargs="*", default=[])
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_new_tokens", type=int, default=100)
    p.add_argument("--max_context_chars", type=int, default=1500)
    p.add_argument("--max_target_chars", type=int, default=1500)
    p.add_argument("--limit", type=int, default=0, help="only the first N pairs of each set (smoke test)")
    p.add_argument("--shuffle_seed", type=int, default=0, help="seed of the derangement for KINDs ending in _shuf")
    args = p.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if not os.path.exists(args.out):
        for prev in args.resume_from:
            if os.path.isfile(prev):
                shutil.copyfile(prev, args.out)
                print(f"continuing from {prev}")
                break
    done = {(o["dataset"], o["kind"], o["idx"]) for o in read_jsonl(args.out)} if os.path.exists(args.out) else set()

    todo = []
    for dataset, kind, data_dir, llm_file, domain in args.item:
        if domain not in SYSTEM:
            p.error(f"unknown domain {domain}")
        expl = {o["idx"]: o["explanation"] for o in read_jsonl(llm_file) if o.get("split", "test") == args.split}
        pairs = load_pairs(data_dir, [args.split], args.limit)
        missing = [x["idx"] for x in pairs if x["idx"] not in expl]
        if missing:
            raise SystemExit(f"{llm_file} has no {args.split} explanation for {len(missing)} pairs (e.g. {missing[:5]})")
        src = {x["idx"]: x["idx"] for x in pairs}
        if kind.endswith("_shuf"):
            src = derangement(sorted(src), args.shuffle_seed)  # every pair gets another pair's explanation
        todo += [{**x, "dataset": dataset, "kind": kind, "domain": domain, "explanation": expl[src[x["idx"]]],
                  "explanation_from": src[x["idx"]]}
                 for x in pairs if (dataset, kind, x["idx"]) not in done]
    print(f"{len(done)} judgements already done, {len(todo)} to do")
    if not todo:
        return

    tok, model = load_llm(args.model)

    def messages(x, chars=None):
        c, t = args.max_context_chars, args.max_target_chars
        if chars:
            c, t = min(c, chars), min(t, chars)
        return [{"role": "system", "content": SYSTEM[x["domain"]]},
                {"role": "user", "content": PROMPT.format(context=x["context"][:c] or "(none)", target=x["target"][:t],
                                                          explanation=x["explanation"])}]

    todo.sort(key=lambda x: len(x["context"]) + len(x["target"]))  # similar lengths per batch: less padding
    start, n_done, n_bad = time.time(), 0, 0
    with open(args.out, "a", encoding="utf-8") as f:
        for b in range(0, len(todo), args.batch_size):
            batch = todo[b:b + args.batch_size]
            texts = generate(tok, model, [messages(x) for x in batch], args.max_new_tokens)
            for x, text in zip(batch, texts):
                for chars in (750, 300):  # a pair too long for GPU memory: retry with shorter text
                    if text is not None:
                        break
                    text = generate(tok, model, [messages(x, chars)], args.max_new_tokens)[0]
                acc, rel, reason, ok = parse(text)
                n_bad += not ok
                f.write(json.dumps({"dataset": x["dataset"], "kind": x["kind"], "split": args.split, "idx": x["idx"],
                                    "accurate": acc, "relation": rel, "reason": reason, "parse_ok": ok,
                                    "raw": (text or "").strip(), "judge": args.model,
                                    "explanation_from": x["explanation_from"]}, ensure_ascii=False) + "\n")
            f.flush()
            n_done += len(batch)
            rate = n_done / (time.time() - start)
            print(f"{n_done}/{len(todo)} judged | {rate:.2f} /s | ~{(len(todo) - n_done) / rate / 60:.0f} min left | "
                  f"unparsed so far: {n_bad}", flush=True)
    print(f"finished: {n_done} in {(time.time() - start) / 60:.1f} min, {n_bad} needed the fallback parser")


if __name__ == "__main__":
    main()
