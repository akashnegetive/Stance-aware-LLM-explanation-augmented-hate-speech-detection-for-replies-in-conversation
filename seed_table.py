"""Per-seed table of finished runs: seed, epochs trained, best epoch, validation and test F1.

The best checkpoint is deleted after each run, so the best epoch is recovered from early stopping: a run that stopped
before --epochs stopped `patience` epochs after its best one; a run that used every epoch has its best in the last
`patience` + 1 epochs (shown as a range).

  python seed_table.py --dirs "/kaggle/input/**/outputs" --system "Yu main=roberta-base_target_expl_lr1e-05_selweighted_f1_s*"
"""
import argparse
import fnmatch
import glob
import json
import os
import statistics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True, help="folders holding run folders (globs allowed)")
    ap.add_argument("--system", action="append", required=True, help="NAME=GLOB of run-folder names")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    runs = {}
    for pat in args.dirs:
        for d in glob.glob(pat, recursive=True):
            for res in glob.glob(os.path.join(d, "*", "results.json")):
                runs.setdefault(os.path.basename(os.path.dirname(res)), res)

    lines = ["| system | seed | epochs trained | best epoch | val weighted F1 | test weighted F1 | test macro F1 |",
             "|---|---|---|---|---|---|---|"]
    for spec in args.system:
        name, pat = spec.split("=", 1)
        rows = []
        for run in sorted(r for r in runs if fnmatch.fnmatch(r, pat)):
            with open(runs[run]) as f:
                r = json.load(f)
            a, val, test = r["args"], r["val"], r["test"]
            ep = round(val.get("epoch", 0))
            max_ep, pat_ = a.get("epochs", 10), a.get("patience", 3)
            if not ep:
                ep, best = "?", "?"
            else:
                best = str(ep - pat_) if ep < max_ep else f"{max(1, max_ep - pat_)}–{max_ep}"
            rows.append((a["seed"], ep, best, 100 * val["val_weighted_f1"], 100 * test["test_weighted_f1"],
                         100 * test["test_macro_f1"]))
        if not rows:
            lines.append(f"| {name} | – | no runs found for {pat} | | | | |")
            continue
        for s, ep, best, v, tw, tm in sorted(rows):
            lines.append(f"| {name} | {s} | {ep} | {best} | {v:.2f} | {tw:.2f} | {tm:.2f} |")
        tw = [x[4] for x in rows]
        lines.append(f"| {name} | **mean of {len(rows)}** | | | {statistics.mean(x[3] for x in rows):.2f} | "
                     f"**{statistics.mean(tw):.2f} ± {statistics.pstdev(tw):.2f}** | "
                     f"{statistics.mean(x[5] for x in rows):.2f} |")
    report = "\n".join(lines)
    print(report)
    if args.out:
        with open(args.out, "w") as f:
            f.write(report + "\n")


if __name__ == "__main__":
    main()
