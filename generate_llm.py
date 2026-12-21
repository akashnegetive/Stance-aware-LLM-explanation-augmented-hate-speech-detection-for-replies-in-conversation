"""Phase 3a: ask an instruction-tuned LLM, once, about every gold parent->reply pair.

For each pair it writes one JSON line:
  {"split": "train", "idx": 12, "stance": "support"|"oppose"|"neutral",
   "explanation": "...", "parse_ok": true, "raw": "..."}

The LLM never sees the hate/counter/neutral label and is told not to judge hatefulness, so its
outputs can be used as model input on the test set without leaking labels.

The output file is appended after every batch and existing lines are skipped on restart, so an
interrupted Kaggle session continues where it stopped (copy the earlier file in with --resume_from).

Example (Kaggle, 2 x T4):
  python generate_llm.py --out /kaggle/working/llm/llm_outputs.jsonl

Control experiments (Phase 7), same output format:
  --mode generic       the LLM sees only the reply and explains the reply itself (what earlier LLM-rationale work does:
                       HARE, SHIELD, TARGE); no stance is asked, "stance" is written as "neutral".
  --mode wrong_parent  the relation prompt, but each reply is shown with the parent of another pair from the same split
                       (fixed random pairing, --pair_seed); the record keeps the reply's own idx and notes "parent_from".
"""

import argparse
import json
import os
import re
import shutil
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM = "You analyse conversations from Reddit. You answer only with JSON."

PROMPT = """Parent comment:
\"\"\"{context}\"\"\"

Reply to the parent comment:
\"\"\"{target}\"\"\"

Return a JSON object with two keys:
"stance": the reply's stance toward the parent comment, exactly one of "support", "oppose", "neutral".
"explanation": one or two sentences on how the reply relates to the parent comment: what it responds to, who (if anyone) it targets, and any implied meaning or sarcasm.
Do not say whether the reply is hateful or offensive. Return only the JSON object."""

# Control: the same instructions about content, but only the reply is shown and explained (no relation to a parent).
GENERIC_PROMPT = """Reddit comment:
\"\"\"{target}\"\"\"

Return a JSON object with one key:
"explanation": one or two sentences on what the comment says: what it is about, who (if anyone) it targets, and any implied meaning or sarcasm.
Do not say whether the comment is hateful or offensive. Return only the JSON object."""

# ICHCL (HASOC 2021): Twitter conversations in Hindi, English or code-mixed Hinglish. Same questions; the parent may be the
# original tweet plus the comment being answered; explanations are asked for in English so every dataset is alike.
SYSTEM_TWITTER = ("You analyse conversations from Twitter. Tweets may be in Hindi, English or code-mixed Hindi-English "
                  "(Hinglish, in Latin or Devanagari script). You answer only with JSON, and you write in English.")

PROMPT_TWITTER = """Earlier tweet(s) in the conversation (the reply answers the last one):
\"\"\"{context}\"\"\"

Reply:
\"\"\"{target}\"\"\"

Return a JSON object with two keys:
"stance": the reply's stance toward the tweet it answers, exactly one of "support", "oppose", "neutral".
"explanation": one or two sentences in English on how the reply relates to the earlier tweet(s): what it responds to, who (if anyone) it targets, and any implied meaning or sarcasm.
Do not say whether the reply is hateful or offensive. Return only the JSON object."""

GENERIC_PROMPT_TWITTER = """Tweet:
\"\"\"{target}\"\"\"

Return a JSON object with one key:
"explanation": one or two sentences in English on what the tweet says: what it is about, who (if anyone) it targets, and any implied meaning or sarcasm.
Do not say whether the tweet is hateful or offensive. Return only the JSON object."""

DOMAINS = {"reddit": (SYSTEM, PROMPT, GENERIC_PROMPT),
           "twitter_hinglish": (SYSTEM_TWITTER, PROMPT_TWITTER, GENERIC_PROMPT_TWITTER)}

STANCES = ("support", "oppose", "neutral")


def wrong_parents(pairs, seed):
    """Give every pair the parent of a different pair from the same split (a fixed derangement)."""
    import random
    rng = random.Random(seed)
    out = []
    for split in sorted({x["split"] for x in pairs}):
        group = [x for x in pairs if x["split"] == split]
        order = list(range(len(group)))
        rng.shuffle(order)
        donor = {order[i]: order[(i + 1) % len(order)] for i in range(len(order))}  # cycle: never the own parent
        for i, x in enumerate(group):
            d = group[donor[i]] if len(group) > 1 else x
            out.append({**x, "context": d["context"], "parent_from": d["idx"]})
    return out


def parse(text, need_stance=True):
    """Return (stance, explanation, parse_ok). Falls back to a regex when the JSON is malformed."""
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            stance = str(obj.get("stance", "")).strip().lower()
            expl = " ".join(str(obj.get("explanation", "")).split())
            if not need_stance and expl:
                return "neutral", expl, True
            if stance in STANCES and expl:
                return stance, expl, True
        except json.JSONDecodeError:
            pass
    sm = re.search(r'"?stance"?\s*:\s*"?(support|oppose|neutral)', text, re.I)
    em = re.search(r'"?explanation"?\s*:\s*"(.*?)("\s*[,}]|$)', text, re.S | re.I)
    stance = sm.group(1).lower() if sm else "neutral"
    expl = " ".join((em.group(1) if em else text).split())[:400]
    return stance, expl, False


def load_llm(name):
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, device_map="auto")
    model.eval()
    return tok, model


def chat_prompt(tok, messages):
    """Chat template; for models whose template has no system role (e.g. some Mistral versions), the system text is
    put in front of the first user message instead."""
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        if not messages or messages[0]["role"] != "system":
            raise
        system, rest = messages[0]["content"], [dict(m) for m in messages[1:]]
        rest[0]["content"] = system + "\n\n" + rest[0]["content"]
        return tok.apply_chat_template(rest, tokenize=False, add_generation_prompt=True)


def generate(tok, model, conversations, max_new_tokens):
    """Greedy-decode one answer per chat (a list of {"role", "content"} messages).

    Long prompts (e.g. many few-shot examples) can exhaust GPU memory; the batch is then split in
    halves and retried, down to one chat at a time. A single chat that still does not fit gives None.
    """
    prompts = [chat_prompt(tok, m) for m in conversations]
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    try:
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    except torch.cuda.OutOfMemoryError:
        del enc
        torch.cuda.empty_cache()
        if len(conversations) == 1:
            print("out of GPU memory on a single chat; it is retried with shorter text", flush=True)
            return [None]
        half = len(conversations) // 2
        print(f"out of GPU memory with batch {len(conversations)}; retrying as {half} + {len(conversations) - half}",
              flush=True)
        return (generate(tok, model, conversations[:half], max_new_tokens)
                + generate(tok, model, conversations[half:], max_new_tokens))
    return tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def split_path(data_dir, split):
    """File of a split: gold/<split>.jsonl; "silver_train" / "silver_val" = Yu et al.'s silver data (silver/<split>.jsonl).
    Silver idx values restart at 0, so silver pairs are always kept under their own split name."""
    if split.startswith("silver_"):
        return os.path.join(data_dir, "silver", f"{split[len('silver_'):]}.jsonl")
    return os.path.join(data_dir, "gold", f"{split}.jsonl")


def load_pairs(data_dir, splits, limit=0):
    pairs = []
    for split in splits:
        with open(split_path(data_dir, split), encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        for r in rows[:limit] if limit else rows:
            pairs.append({"split": split, "idx": r["idx"],
                          "context": (r.get("context") or "").strip(), "target": (r.get("target") or "").strip()})
    return pairs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--data_dir", default="data/counter_context/data")
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"],
                   help="gold splits; silver_train / silver_val = Yu et al.'s silver pairs (Phase 16)")
    p.add_argument("--out", default="llm/llm_outputs.jsonl")
    p.add_argument("--resume_from", nargs="*", default=[], help="earlier output files to continue from")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_new_tokens", type=int, default=120)
    p.add_argument("--max_context_chars", type=int, default=1500)
    p.add_argument("--limit", type=int, default=0, help="only the first N pairs of each split (smoke test)")
    p.add_argument("--mode", choices=["relation", "generic", "wrong_parent"], default="relation",
                   help="relation = the main prompt; generic / wrong_parent = control experiments (see top of file)")
    p.add_argument("--pair_seed", type=int, default=0, help="wrong_parent: seed of the random parent pairing")
    p.add_argument("--domain", choices=list(DOMAINS), default="reddit",
                   help="prompt wording: reddit (Yu et al., CAD) or twitter_hinglish (ICHCL)")
    args = p.parse_args()
    system, prompt, generic_prompt = DOMAINS[args.domain]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if not os.path.exists(args.out):
        for prev in args.resume_from:
            if os.path.isfile(prev):
                shutil.copyfile(prev, args.out)
                print(f"continuing from {prev}")
                break

    done = set()
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    o = json.loads(line)
                    done.add((o["split"], o["idx"]))

    pairs = load_pairs(args.data_dir, args.splits, args.limit)
    if args.mode == "wrong_parent":
        pairs = wrong_parents(pairs, args.pair_seed)
    todo = [x for x in pairs if (x["split"], x["idx"]) not in done]
    print(f"{len(pairs)} pairs, {len(done)} already done, {len(todo)} to generate")
    if not todo:
        return

    tok, model = load_llm(args.model)

    def messages(x, max_target=None, max_context=args.max_context_chars):
        target = x["target"] if max_target is None else x["target"][:max_target]
        if args.mode == "generic":
            return [{"role": "system", "content": system},
                    {"role": "user", "content": generic_prompt.format(target=target)}]
        return [{"role": "system", "content": system},
                {"role": "user", "content": prompt.format(context=x["context"][:max_context], target=target)}]

    def shortened(x):
        """A chat too long for GPU memory: retry with the reply and parent cut shorter (marked in the output)."""
        for chars in (3000, 1500, 750):
            text = generate(tok, model, [messages(x, chars, min(args.max_context_chars, chars))],
                            args.max_new_tokens)[0]
            if text is not None:
                return text, chars
        raise RuntimeError(f"pair {x['split']}/{x['idx']} does not fit in GPU memory even when shortened")

    # Similar lengths in a batch waste less padding.
    todo.sort(key=lambda x: (0 if args.mode == "generic" else len(x["context"])) + len(x["target"]))
    start, n_done, n_bad = time.time(), 0, 0
    with open(args.out, "a", encoding="utf-8") as f:
        for b in range(0, len(todo), args.batch_size):
            batch = todo[b:b + args.batch_size]
            texts = generate(tok, model, [messages(x) for x in batch], args.max_new_tokens)
            for x, text in zip(batch, texts):
                cut = None
                if text is None:
                    text, cut = shortened(x)
                stance, expl, ok = parse(text, need_stance=args.mode != "generic")
                n_bad += not ok
                rec = {"split": x["split"], "idx": x["idx"], "stance": stance,
                       "explanation": expl, "parse_ok": ok, "raw": text.strip(), "mode": args.mode}
                if cut:
                    rec["shortened_to_chars"] = cut
                if "parent_from" in x:
                    rec["parent_from"] = x["parent_from"]
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n_done += len(batch)
            rate = n_done / (time.time() - start)
            print(f"{n_done}/{len(todo)} done | {rate:.2f} pairs/s | "
                  f"~{(len(todo) - n_done) / rate / 60:.0f} min left | unparsed so far: {n_bad}", flush=True)

    print(f"finished: {n_done} pairs in {(time.time() - start) / 60:.1f} min, {n_bad} needed the fallback parser")


if __name__ == "__main__":
    main()
