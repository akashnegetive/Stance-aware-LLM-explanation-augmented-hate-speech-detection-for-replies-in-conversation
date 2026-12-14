"""Compare any systems from their saved test predictions (CPU only, a few minutes).

A system = a set of runs (seeds, or LLM example sets) whose run folders match a glob; each folder holds results.json and
test_predictions.jsonl (written by baseline.py, llm_classify.py or lora_classify.py). The score of a system is the mean
over its runs. Every requested pair A:B gets a paired bootstrap over test pairs (Δ = A − B, 95% CI, p).

  python compare_runs.py --dirs outputs /kaggle/input/**/outputs \
      --system "Qwen=roberta-base_target_expl_lr1e-05_selweighted_f1_s*" \
      --system "Llama=roberta-base_target_expl_xm-llama_lr1e-05_selweighted_f1_s*" \
      --pair Llama:Qwen --title "Second LLM, Yu et al." --out outputs/compare_llm.md

With --ctx_data_dir (CAD), each pair is also tested on context-dependent and other pairs;
with --subset_field (e.g. level for ICHCL), on each value of that field.
"""

import argparse
import fnmatch
import glob
import json
import os

import numpy as np


def f1_scores(y, p, k=3):
    """(weighted F1, macro F1) from a confusion matrix."""
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    support, predicted = cm.sum(1), cm.sum(0)
    denom = support + predicted
    f1 = np.divide(2 * tp, denom, out=np.zeros(k), where=denom > 0)
    # Macro F1 over the classes that occur (as sklearn): binary datasets such as ICHCL leave class 2 empty.
    return float((f1 * support).sum() / support.sum()), float(f1[denom > 0].mean())


def read_preds(path):
    with open(path) as f:
        rows = sorted((json.loads(l) for l in f if l.strip()), key=lambda o: o["idx"])
    return np.array([o["idx"] for o in rows]), np.array([o["label"] for o in rows]), np.array([o["pred"] for o in rows])


def boot(y, A, B, n_boot, rng):
    n = len(y)
    full = 100 * (np.mean([f1_scores(y, p) for p in A], 0) - np.mean([f1_scores(y, p) for p in B], 0))
    d = np.empty((n_boot, 2))
    for b in range(n_boot):
        s = rng.integers(0, n, n)
        d[b] = np.mean([f1_scores(y[s], p[s]) for p in A], 0) - np.mean([f1_scores(y[s], p[s]) for p in B], 0)
    d *= 100
    out = []
    for j in range(2):
        p = min(1.0, 2 * min((d[:, j] <= 0).mean(), (d[:, j] >= 0).mean()))
        out.append(f"{full[j]:+.2f} [{np.percentile(d[:, j], 2.5):+.2f}, {np.percentile(d[:, j], 97.5):+.2f}], "
                   f"p {max(p, 1 / n_boot):.4f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True, help="folders holding run folders (globs allowed)")
    ap.add_argument("--system", action="append", required=True, help="NAME=GLOB of run-folder names")
    ap.add_argument("--pair", action="append", default=[], help="A:B, tested as A - B")
    ap.add_argument("--ctx_data_dir", default="", help="data dir whose gold/test.jsonl gives subsets (CAD: context_dependent)")
    ap.add_argument("--subset_field", default="context_dependent",
                    help="field of gold/test.jsonl that defines the subsets (e.g. level for ICHCL: comment / reply)")
    ap.add_argument("--title", default="System comparison")
    ap.add_argument("--n_boot", type=int, default=5000)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    folders = {}  # run name -> folder (the same run may be attached several times)
    for pat in args.dirs:
        for d in glob.glob(pat, recursive=True):
            for res in glob.glob(os.path.join(d, "*", "results.json")):
                run = os.path.dirname(res)
                if os.path.isfile(os.path.join(run, "test_predictions.jsonl")):
                    folders.setdefault(os.path.basename(run), run)

    systems = {}
    for spec in args.system:
        name, pat = spec.split("=", 1)
        runs = sorted(r for r in folders if fnmatch.fnmatch(r, pat))
        systems[name] = [folders[r] for r in runs]

    lines = [f"# {args.title}", "", "Score = mean over a system's runs. Train time = mean training time per run "
             "(fine-tuned systems only).", "", "| system | runs | weighted F1 | macro F1 | train time (min) |",
             "|---|---|---|---|---|"]
    preds = {}
    for name, runs in systems.items():
        if not runs:
            lines.append(f"| {name} | 0 | no runs found | | |")
            continue
        P = [read_preds(os.path.join(r, "test_predictions.jsonl")) for r in runs]
        idx, y = P[0][0], P[0][1]
        if not all(np.array_equal(p[0], idx) for p in P):
            raise SystemExit(f"{name}: runs are scored on different test pairs")
        preds[name] = (idx, y, [p[2] for p in P])
        s = np.array([f1_scores(y, p[2]) for p in P]) * 100
        times = []
        for r in runs:
            with open(os.path.join(r, "results.json")) as f:
                t = json.load(f).get("train_runtime_sec")
            if t:
                times.append(t / 60)
        tt = f"{np.mean(times):.1f}" if times else "–"
        lines.append(f"| {name} | {len(runs)} | {s[:, 0].mean():.2f} ± {s[:, 0].std():.2f} | "
                     f"{s[:, 1].mean():.2f} ± {s[:, 1].std():.2f} | {tt} |")
    lines.append("")

    ctx = {}
    if args.ctx_data_dir:
        with open(os.path.join(args.ctx_data_dir, "gold", "test.jsonl"), encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                ctx[o["idx"]] = (bool(o.get("context_dependent")) if args.subset_field == "context_dependent"
                                 else str(o.get(args.subset_field)))

    if args.pair:
        lines += ["## Paired bootstrap (Δ = A − B)", "", "| A | B | subset | pairs | Δ weighted F1 [95% CI], p | "
                  "Δ macro F1 [95% CI], p |", "|---|---|---|---|---|---|"]
        for pr in args.pair:
            a, b = pr.split(":")
            if a not in preds or b not in preds:
                lines.append(f"| {a} | {b} | – | – | missing runs | |")
                continue
            (ia, ya, A), (ib, yb, B) = preds[a], preds[b]
            if not (np.array_equal(ia, ib) and np.array_equal(ya, yb)):
                lines.append(f"| {a} | {b} | – | – | different test sets | |")
                continue
            subsets = [("all", np.ones(len(ya), bool))]
            if ctx and all(int(i) in ctx for i in ia):
                vals = np.array([ctx[int(i)] for i in ia])
                if args.subset_field == "context_dependent":
                    subsets += [("context-dependent", vals.astype(bool)), ("other", ~vals.astype(bool))]
                else:
                    subsets += [(f"{args.subset_field} = {v}", vals == v) for v in sorted(set(vals.tolist()))]
            for sub, m in subsets:
                w, mf = boot(ya[m], [p[m] for p in A], [p[m] for p in B], args.n_boot, rng)
                lines.append(f"| {a} | {b} | {sub} | {int(m.sum())} | {w} | {mf} |")
        lines.append("")

    report = "\n".join(lines)
    print(report)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(report + "\n")


if __name__ == "__main__":
    main()
