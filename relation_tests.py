"""Phase 8: is the relational explanation better than the generic (reply-only) one? (CPU only, a few minutes)

Three tests, each for two comparisons with the same input except who wrote the explanation:
  * parent + reply + relational explanation (llm)   vs  parent + reply + generic explanation (llm_generic)
  * reply + relational explanation (reply_llm)      vs  reply + generic explanation (reply_llm_generic), no parent text

  1. Per dataset, all shared seeds: paired bootstrap over test pairs (score = mean over seeds) and a paired t-test over seeds.
  2. Interaction on CAD: is (relational - generic) larger on context-dependent pairs than on the other pairs?
     Stratified bootstrap: the two subsets are resampled independently; statistic = delta(context-dependent) - delta(other).
  3. Pooled over datasets: stratified bootstrap (each dataset resampled on its own); statistic = mean of the per-dataset deltas
     (equal weight per dataset), so one test instead of two small ones.

Example (Kaggle):
  python relation_tests.py --yu_dirs outputs /kaggle/input/**/outputs --cad_dirs outputs_cad /kaggle/input/**/outputs_cad \
      --cad_data_dir /kaggle/working/cad_data --out outputs/relation_tests.md
"""

import argparse
import glob
import json
import os

import numpy as np
from scipy import stats

from significance import f1_scores, load_runs, read_preds, variant_name

PAIRS = [("llm", "llm_generic", "parent + reply + explanation"),
         ("reply_llm", "reply_llm_generic", "reply + explanation (no parent text)")]
METRICS = ("weighted_f1", "macro_f1")


def collect(dirs, dataset, model, lr, class_weights, select_metric):
    """variant -> seed -> prediction file, for one encoder / learning rate / class-weight setting."""
    dirs = sorted({d for pat in dirs for d in glob.glob(pat, recursive=True)})
    runs, _ = load_runs(dirs, select_metric)
    out = {}
    for cfg, r, pred_path in runs.values():
        if (cfg["dataset"] != dataset or cfg["model"] != model or abs(cfg["lr"] - lr) > 1e-12
                or cfg.get("class_weights", "none") != class_weights or cfg.get("use_llm_label") or cfg["stance_weight"]):
            continue
        out.setdefault(variant_name(cfg), {})[cfg["seed"]] = (r, pred_path)
    return out


def samples(y, preds_a, preds_b, n_boot, rng):
    """Full-sample delta (a - b, x100) and n_boot bootstrap deltas, shape (n_boot, 2) for (weighted, macro)."""
    n = len(y)
    full = 100 * (np.mean([f1_scores(y, p) for p in preds_a], 0) - np.mean([f1_scores(y, p) for p in preds_b], 0))
    d = np.empty((n_boot, 2))
    for b in range(n_boot):
        s = rng.integers(0, n, n)
        d[b] = np.mean([f1_scores(y[s], p[s]) for p in preds_a], 0) - np.mean([f1_scores(y[s], p[s]) for p in preds_b], 0)
    return full, 100 * d


def summary(full, d, j):
    p = min(1.0, 2 * min((d[:, j] <= 0).mean(), (d[:, j] >= 0).mean()))
    return f"{full[j]:+.2f} [{np.percentile(d[:, j], 2.5):+.2f}, {np.percentile(d[:, j], 97.5):+.2f}], p {max(p, 1 / len(d)):.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yu_dirs", nargs="+", required=True)
    ap.add_argument("--cad_dirs", nargs="+", required=True)
    ap.add_argument("--cad_data_dir", required=True, help="CAD data dir with gold/test.jsonl (context_dependent flags)")
    ap.add_argument("--model", default="roberta-base")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--select_metric", default="weighted_f1")
    ap.add_argument("--n_boot", type=int, default=5000)
    ap.add_argument("--explainer", default="", help="LLM that wrote the explanations (e.g. llama); empty = Qwen2.5-7B")
    ap.add_argument("--out", default="outputs/relation_tests.md")
    args = ap.parse_args()
    sfx = f"_{args.explainer}" if args.explainer else ""
    pairs = [(a + sfx, b + sfx, desc) for a, b, desc in PAIRS]
    rng = np.random.default_rng(0)

    data = {"Yu et al.": collect(args.yu_dirs, "yu2022", args.model, args.lr, "none", args.select_metric),
            "CAD": collect(args.cad_dirs, "cad", args.model, args.lr, "none", args.select_metric)}
    ctx = {}
    with open(os.path.join(args.cad_data_dir, "gold", "test.jsonl"), encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            ctx[o["idx"]] = bool(o.get("context_dependent"))

    lines = [f"# Relational vs generic explanation, explanations by {args.explainer or 'Qwen2.5-7B-Instruct'} "
             f"({args.model}, lr {args.lr:g}, selected on validation {args.select_metric})", "",
             f"Δ = relational − generic (positive = relational better), mean over the shared seeds; paired bootstrap over test "
             f"pairs ({args.n_boot} samples, 95% CI); t-test = paired t-test over seeds on test F1.", "",
             "## Runs found (seeds per variant)", "", "| dataset | " + " | ".join(v for a, b, _ in pairs for v in (a, b)) + " | base |",
             "|---|" + "---|" * (2 * len(pairs) + 1)]
    for ds, runs in data.items():
        lines.append(f"| {ds} | " + " | ".join(str(len(runs.get(v, {}))) for a, b, _ in pairs for v in (a, b))
                     + f" | {len(runs.get('base', {}))} |")
    lines.append("")

    # 1. per dataset; keep the bootstrap samples for tests 2 and 3
    lines += ["## 1. Relational vs generic, per dataset", "",
              "| dataset | input | seeds | relational W | generic W | Δ weighted F1 [95% CI], p | Δ macro F1 [95% CI], p "
              "| seeds better (W) | t-test p (W) | t-test p (macro) |", "|---|---|---|---|---|---|---|---|---|---|"]
    boots = {}  # (dataset, pair, subset) -> (full, samples)
    for ds, runs in data.items():
        for a, b, desc in pairs:
            if a not in runs or b not in runs:
                lines.append(f"| {ds} | {desc} | 0 | – | – | missing runs | | | | |")
                continue
            seeds = sorted(set(runs[a]) & set(runs[b]))
            if len(seeds) < 2:
                lines.append(f"| {ds} | {desc} | {len(seeds)} | – | – | fewer than 2 shared seeds | | | | |")
                continue
            pa = [read_preds(runs[a][s][1]) for s in seeds]
            pb = [read_preds(runs[b][s][1]) for s in seeds]
            idx, y = pa[0][0], pa[0][1]
            assert all(np.array_equal(p[0], idx) for p in pa + pb), f"{ds}: runs scored on different test pairs"
            full, d = samples(y, [p[2] for p in pa], [p[2] for p in pb], args.n_boot, rng)
            boots[(ds, a, "all")] = (full, d)
            sa = {m: np.array([runs[a][s][0]["test"][f"test_{m}"] for s in seeds]) * 100 for m in METRICS}
            sb = {m: np.array([runs[b][s][0]["test"][f"test_{m}"] for s in seeds]) * 100 for m in METRICS}
            tp = {m: stats.ttest_rel(sa[m], sb[m]).pvalue for m in METRICS}
            rw = 100 * np.mean([f1_scores(y, p[2])[0] for p in pa])
            gw = 100 * np.mean([f1_scores(y, p[2])[0] for p in pb])
            lines.append(f"| {ds} | {desc} | {len(seeds)} | {rw:.2f} | {gw:.2f} | {summary(full, d, 0)} | {summary(full, d, 1)} | "
                         f"{int((sa['weighted_f1'] > sb['weighted_f1']).sum())}/{len(seeds)} | {tp['weighted_f1']:.4f} | "
                         f"{tp['macro_f1']:.4f} |")
            if ds == "CAD" and all(int(i) in ctx for i in idx):
                dep = np.array([ctx[int(i)] for i in idx])
                for name, mask in (("context-dependent", dep), ("other", ~dep)):
                    boots[(ds, a, name)] = samples(y[mask], [p[2][mask] for p in pa], [p[2][mask] for p in pb],
                                                   args.n_boot, rng)
    lines.append("")

    # 2. interaction on CAD
    lines += ["## 2. CAD: is the relational advantage larger where the label needs the parent?", "",
              "Interaction = Δ(context-dependent) − Δ(other); the two subsets are resampled independently.", "",
              "| input | Δ context-dependent [95% CI], p | Δ other [95% CI], p | interaction, weighted F1 [95% CI], p "
              "| interaction, macro F1 [95% CI], p |", "|---|---|---|---|---|"]
    for a, b, desc in pairs:
        if ("CAD", a, "context-dependent") not in boots:
            lines.append(f"| {desc} | missing | | | |")
            continue
        fc, dc = boots[("CAD", a, "context-dependent")]
        fo, do = boots[("CAD", a, "other")]
        fi, di = fc - fo, dc - do
        lines.append(f"| {desc} | {summary(fc, dc, 0)} | {summary(fo, do, 0)} | {summary(fi, di, 0)} | {summary(fi, di, 1)} |")
    lines.append("")

    # 3. pooled over datasets
    lines += ["## 3. Pooled over Yu et al. and CAD (one test)", "",
              "Statistic = mean of the two per-dataset Δs (equal weight); each dataset resampled on its own.", "",
              "| input | Δ Yu | Δ CAD | pooled Δ weighted F1 [95% CI], p | pooled Δ macro F1 [95% CI], p |",
              "|---|---|---|---|---|"]
    for a, b, desc in pairs:
        if ("Yu et al.", a, "all") not in boots or ("CAD", a, "all") not in boots:
            lines.append(f"| {desc} | missing | | | |")
            continue
        fy, dy = boots[("Yu et al.", a, "all")]
        fc, dc = boots[("CAD", a, "all")]
        fp, dp = (fy + fc) / 2, (dy + dc) / 2
        lines.append(f"| {desc} | {fy[0]:+.2f} | {fc[0]:+.2f} | {summary(fp, dp, 0)} | {summary(fp, dp, 1)} |")
    lines.append("")

    report = "\n".join(lines)
    print(report)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(report + "\n")


if __name__ == "__main__":
    main()
