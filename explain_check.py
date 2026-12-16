"""Phase 13: how good are the explanations, and do they leak the label? (CPU only, a minute)

For each dataset's test pairs, with the relational (rel) and the generic (gen) explanation:
  1. Label words: how often an explanation names a class (label_words.py), per gold class, and how well a rule that
     reads only those words predicts the label (weighted F1). High = the explanation carries the label itself.
  2. Parent words: share of an explanation's content words that occur in the parent but not in the reply
     (a rough measure of how much it talks about the parent; ICHCL per level, CAD per context-dependent).
  3. LLM judge (judge_llm.py): accurate yes / partly / no and "describes the relation", per set and subset.
  4. Judge vs the classifier: accuracy of the fine-tuned model (majority vote over seeds) when the explanation was
     judged correct, partly correct or wrong.
It also writes the human check sheet (--sheet): a blind sample of relational explanations to rate by hand, and
scores filled sheets against the judge and each other (--score).

  python explain_check.py --set yu data/counter_context/data llm/llm_outputs.jsonl llm_generic/llm_outputs.jsonl \
      --judge judge/judge.jsonl --pred yu rel "outputs/roberta-base_target_expl_lr1e-05_selweighted_f1_s*" \
      --sheet human_check.csv --out explain_check.md
  python explain_check.py --score human_check_key.json rater1.csv rater2.csv --out human_check_scores.md
"""

import argparse
import collections
import csv
import glob
import json
import os
import random
import re

import label_words

LABELS = {"yu": {0: "hate", 1: "neutral", 2: "counter"}, "cad": {0: "hate", 1: "neutral", 2: "counter"},
          "ichcl": {0: "hate", 1: "not_hate"}}
NAMES = {"yu": "Yu et al.", "cad": "CAD", "ichcl": "ICHCL"}
KINDS = {"rel": "relational", "gen": "generic", "rel_shuf": "relational, shuffled (known wrong)",
         "gen_shuf": "generic, shuffled (known wrong)"}
STOP = set("""about above after again against also among because been before being below between both cannot could does
doing down during each from further have having here hers herself himself into itself just more most myself only other
ought ours over same should some such than that their theirs them themselves then there these they this those through
under until very were what when where which while whom with would your yours yourself reply replies replying comment
comments commented parent tweet tweets user users says saying said suggests suggesting implies implying seems appears
author original post posts poster message responds response responding expresses expressing person people""".split())


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def words(text):
    return {w for w in re.findall(r"[a-zऀ-ॿ]+", (text or "").lower()) if len(w) > 3 and w not in STOP}


def weighted_f1(y, p, classes):
    out, n = 0.0, len(y)
    for c in classes:
        tp = sum(a == c and b == c for a, b in zip(y, p))
        prec_d, rec_d = sum(b == c for b in p), sum(a == c for a in y)
        f = 2 * tp / (prec_d + rec_d) if prec_d + rec_d else 0.0
        out += f * rec_d / n
    return 100 * out


def kappa(a, b):
    """Cohen's kappa of two equally long lists of labels."""
    n = len(a)
    if not n:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def pct(k, n):
    return f"{100 * k / n:.1f}%" if n else "–"


def subset_of(ds, row):
    if ds == "ichcl":
        return row.get("level", "")
    if ds == "cad":
        return "context-dependent" if row.get("context_dependent") else "other"
    return ""


def load_sets(specs):
    sets = {}
    for ds, data_dir, rel_file, gen_file in specs:
        if ds not in LABELS:
            raise SystemExit(f"unknown dataset {ds} (use yu, cad or ichcl)")
        rows = read_jsonl(os.path.join(data_dir, "gold", "test.jsonl"))
        ex = {}
        for kind, path in (("rel", rel_file), ("gen", gen_file)):
            if path and path != "-":
                ex[kind] = {o["idx"]: o["explanation"] for o in read_jsonl(path) if o.get("split", "test") == "test"}
        sets[ds] = (rows, ex)
    return sets


def label_word_section(sets):
    lines = ["## 1. Label words in the explanations (test pairs)", "",
             "Share of explanations that contain a word naming a class (hate words: hateful, insult, racist, mocks, ...; "
             "counter words: counters, condemns, pushes back, ...). Rule = predict hate if a hate word is present, else "
             "counter if a counter word is present, else neutral / not hate; its weighted F1 shows how much of the label "
             "the words alone give away.", "",
             "| dataset | explanation | gold class | pairs | with hate words | with counter words | rule weighted F1 |",
             "|---|---|---|---|---|---|---|"]
    for ds, (rows, ex) in sets.items():
        names = LABELS[ds]
        for kind, e in ex.items():
            y, p = [], []
            by = collections.defaultdict(lambda: [0, 0, 0])
            for r in rows:
                f = label_words.found(e[r["idx"]])
                gold = names[int(r["label"])]
                pred = "hate" if f["hate"] else ("counter" if f["counter"] and "counter" in names.values() else
                                                 [v for v in names.values() if v != "hate" and v != "counter"][0])
                y.append(gold)
                p.append(pred)
                for key in (gold, "all"):
                    by[key][0] += 1
                    by[key][1] += bool(f["hate"])
                    by[key][2] += bool(f["counter"])
            f1 = weighted_f1(y, p, list(names.values()))
            for cls in list(names.values()) + ["all"]:
                n, h, c = by[cls]
                lines.append(f"| {NAMES[ds]} | {KINDS[kind]} | {cls} | {n} | {pct(h, n)} | {pct(c, n)} | "
                             f"{f'{f1:.2f}' if cls == 'all' else ''} |")
    common = collections.Counter()
    for ds, (rows, ex) in sets.items():
        for e in ex.values():
            for t in e.values():
                for ws in label_words.found(t).values():
                    common.update(ws)
    lines += ["", "Most frequent label words: " + ", ".join(f"{w} ({n})" for w, n in common.most_common(15)), ""]
    return lines


def parent_section(sets):
    lines = ["## 2. How much the explanation talks about the parent", "",
             "Share of the explanation's content words (longer than 3 letters, common words removed) found in the parent "
             "but not in the reply, and share found in the reply. A rough measure: for Hinglish the parent and reply are "
             "code-mixed while the explanation is English, so the shares are lower there.", "",
             "| dataset | subset | explanation | pairs | parent-only words | reply words |", "|---|---|---|---|---|---|"]
    for ds, (rows, ex) in sets.items():
        subsets = sorted({subset_of(ds, r) for r in rows})
        for sub in ([""] + [s for s in subsets if s]):
            for kind, e in ex.items():
                par, rep, n = 0.0, 0.0, 0
                for r in rows:
                    if sub and subset_of(ds, r) != sub:
                        continue
                    w = words(e[r["idx"]])
                    if not w:
                        continue
                    wc, wt = words(r.get("context")), words(r.get("target"))
                    par += len(w & (wc - wt)) / len(w)
                    rep += len(w & wt) / len(w)
                    n += 1
                lines.append(f"| {NAMES[ds]} | {sub or 'all'} | {KINDS[kind]} | {n} | {pct(par, n)} | {pct(rep, n)} |")
    return lines + [""]


def judge_section(sets, judge):
    lines = ["## 3. LLM judge", "",
             "The judge saw the parent, the reply and one explanation (not the gold label). Accurate = what the explanation "
             "says about the reply is correct; relation = it says how the reply relates to the parent.", "",
             "| dataset | subset | explanation | judged | accurate: yes | partly | no | describes the relation | unparsed |",
             "|---|---|---|---|---|---|---|---|---|"]
    for ds, (rows, ex) in sets.items():
        sub_of = {r["idx"]: subset_of(ds, r) for r in rows}
        subsets = sorted({s for s in sub_of.values() if s})
        for sub in [""] + subsets:
            kinds = list(ex) + sorted({k for (d, k, i) in judge if d == ds and k not in ex})
            for kind in kinds:
                js = [j for (d, k, i), j in judge.items() if d == ds and k == kind and (not sub or sub_of.get(i) == sub)]
                n = len(js)
                if not n:
                    continue
                a = collections.Counter(j["accurate"] for j in js)
                rel = sum(j["relation"] == "yes" for j in js)
                bad = sum(not j["parse_ok"] for j in js)
                lines.append(f"| {NAMES[ds]} | {sub or 'all'} | {KINDS.get(kind, kind)} | {n} | {pct(a['yes'], n)} | "
                             f"{pct(a['partly'], n)} | {pct(a['no'], n)} | {pct(rel, n)} | {bad} |")
    return lines + [""]


def majority(pred_files):
    votes = collections.defaultdict(collections.Counter)
    gold = {}
    for path in pred_files:
        for o in read_jsonl(path):
            votes[o["idx"]][o["pred"]] += 1
            gold[o["idx"]] = o["label"]
    return {i: (v.most_common(1)[0][0], gold[i]) for i, v in votes.items()}


def model_section(judge, preds):
    lines = ["## 4. Is the classifier right when the explanation is right?", "",
             "Fine-tuned model on reply + explanation, majority vote over its seeds; accuracy on the test pairs whose "
             "explanation the judge rated correct, partly correct or wrong.", "",
             "| dataset | explanation | runs | judged yes: pairs, accuracy | partly | no |", "|---|---|---|---|---|---|"]
    for ds, kind, pattern in preds:
        files = sorted(f for d in sorted(set(glob.glob(pattern, recursive=True)))
                       for f in [os.path.join(d, "test_predictions.jsonl")] if os.path.isfile(f))
        names = {}
        for f in files:  # the same run can be attached twice: keep one per run folder name
            names.setdefault(os.path.basename(os.path.dirname(f)), f)
        files = list(names.values())
        if not files:
            lines.append(f"| {NAMES.get(ds, ds)} | {KINDS.get(kind, kind)} | 0 | no runs found for {pattern} | | |")
            continue
        maj = majority(files)
        cells = []
        for verdict in ("yes", "partly", "no"):
            ids = [i for (d, k, i), j in judge.items() if d == ds and k == kind and j["accurate"] == verdict and i in maj]
            ok = sum(maj[i][0] == maj[i][1] for i in ids)
            cells.append(f"{len(ids)}, {pct(ok, len(ids))}")
        lines.append(f"| {NAMES.get(ds, ds)} | {KINDS.get(kind, kind)} | {len(files)} | " + " | ".join(cells) + " |")
    return lines + [""]


def write_sheet(sets, judge, per_dataset, path, seed=0):
    rng = random.Random(seed)
    items, key = [], {}
    for ds, (rows, ex) in sets.items():
        if "rel" not in ex:
            continue
        pool = [r for r in rows if r["idx"] in ex["rel"]]
        for r in rng.sample(pool, min(per_dataset, len(pool))):
            items.append((ds, r))
    rng.shuffle(items)  # datasets mixed, so the raters do not rate one dataset in a block
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "earlier_messages", "reply", "explanation", "accurate (yes/partly/no)", "relation (yes/no)",
                    "notes"])
        for n, (ds, r) in enumerate(items, 1):
            item = f"Q{n:03d}"
            w.writerow([item, r.get("context", ""), r.get("target", ""), sets[ds][1]["rel"][r["idx"]], "", "", ""])
            j = judge.get((ds, "rel", r["idx"]), {})
            key[item] = {"dataset": ds, "idx": r["idx"], "label": LABELS[ds][int(r["label"])],
                         "subset": subset_of(ds, r), "judge_accurate": j.get("accurate"),
                         "judge_relation": j.get("relation")}
    key_path = os.path.splitext(path)[0] + "_key.json"
    with open(key_path, "w") as f:
        json.dump(key, f, indent=1)
    print(f"human check sheet: {path} ({len(items)} items); answer key (do not show the raters): {key_path}")


def norm(v, allowed):
    v = (v or "").strip().lower()
    v = {"y": "yes", "n": "no", "p": "partly", "part": "partly", "partial": "partly"}.get(v, v)
    return v if v in allowed else None


def score(key_path, sheets):
    key = json.load(open(key_path))
    raters = []
    for path in sheets:
        with open(path, encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        head = rows[0]
        ia, ir = head.index("accurate (yes/partly/no)"), head.index("relation (yes/no)")
        raters.append((os.path.basename(path), {r[0]: (norm(r[ia], ("yes", "partly", "no")), norm(r[ir], ("yes", "no")))
                                                 for r in rows[1:] if r and r[0] in key}))
    lines = ["# Human check of the explanations", "",
             f"{len(key)} relational explanations, rated blind by {len(raters)} rater(s) and by the LLM judge.", "",
             "## Ratings", "", "| rater | rated | accurate: yes | partly | no | describes the relation |",
             "|---|---|---|---|---|---|"]
    for name, ans in raters + [("LLM judge", {k: (v["judge_accurate"], v["judge_relation"]) for k, v in key.items()})]:
        a = [v[0] for v in ans.values() if v[0]]
        r = [v[1] for v in ans.values() if v[1]]
        c = collections.Counter(a)
        lines.append(f"| {name} | {len(a)} | {pct(c['yes'], len(a))} | {pct(c['partly'], len(a))} | "
                     f"{pct(c['no'], len(a))} | {pct(r.count('yes'), len(r))} |")
    lines += ["", "## Agreement (exact agreement, Cohen's kappa)", "",
              "| between | items | accurate: agreement | kappa | relation: agreement | kappa |", "|---|---|---|---|---|---|"]
    judge = {k: (v["judge_accurate"], v["judge_relation"]) for k, v in key.items()}
    pairs = [(n, ans, "LLM judge", judge) for n, ans in raters]
    if len(raters) >= 2:
        pairs.append((raters[0][0], raters[0][1], raters[1][0], raters[1][1]))
    for n1, a1, n2, a2 in pairs:
        row = [f"{n1} vs {n2}"]
        for q in (0, 1):
            ids = [k for k in key if a1.get(k, (None, None))[q] and a2.get(k, (None, None))[q]]
            x, y = [a1[k][q] for k in ids], [a2[k][q] for k in ids]
            if q == 0:
                row.append(str(len(ids)))
            row += [pct(sum(p == r for p, r in zip(x, y)), len(ids)), f"{kappa(x, y):.2f}"]
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "Kappa: below 0.2 slight, 0.2–0.4 fair, 0.4–0.6 moderate, 0.6–0.8 substantial, above 0.8 almost perfect.",
              ""]
    if raters:
        lines += ["## Human ratings per dataset (first rater)", "", "| dataset | items | accurate: yes | partly | no |",
                  "|---|---|---|---|---|"]
        name, ans = raters[0]
        for ds in sorted({v["dataset"] for v in key.values()}):
            a = [ans[k][0] for k, v in key.items() if v["dataset"] == ds and ans.get(k, (None,))[0]]
            c = collections.Counter(a)
            lines.append(f"| {NAMES.get(ds, ds)} | {len(a)} | {pct(c['yes'], len(a))} | {pct(c['partly'], len(a))} | "
                         f"{pct(c['no'], len(a))} |")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", nargs=4, action="append", default=[], metavar=("DATASET", "DATA_DIR", "REL_FILE", "GEN_FILE"),
                    help="dataset (yu / cad / ichcl), its data dir, relational and generic explanation files ('-' = none)")
    ap.add_argument("--judge", nargs="*", default=[], help="judge_llm.py output file(s)")
    ap.add_argument("--pred", nargs=3, action="append", default=[], metavar=("DATASET", "KIND", "RUN_GLOB"),
                    help="run folders of a fine-tuned model on reply + that explanation kind (rel / gen)")
    ap.add_argument("--sheet", default="", help="write the human check sheet (CSV) here")
    ap.add_argument("--sheet_per_dataset", type=int, default=20)
    ap.add_argument("--score", nargs="+", metavar=("KEY_JSON", "SHEET"), help="score filled sheets: key file, then sheets")
    ap.add_argument("--out", default="explain_check.md")
    args = ap.parse_args()

    if args.score:
        lines = score(args.score[0], args.score[1:])
    else:
        sets = load_sets(args.set)
        judge = {}
        for path in args.judge:
            for o in read_jsonl(path):
                judge.setdefault((o["dataset"], o["kind"], o["idx"]), o)
        lines = ["# Phase 13: explanation quality and label leakage", ""]
        lines += label_word_section(sets) + parent_section(sets)
        if judge:
            lines += judge_section(sets, judge) + model_section(judge, args.pred)
        if args.sheet:
            write_sheet(sets, judge, args.sheet_per_dataset, args.sheet)
    report = "\n".join(lines)
    print(report)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(report + "\n")


if __name__ == "__main__":
    main()
