"""Phase 3-4 ablation: base / +LLM explanation / +stance / +LLM+stance, for every encoder.
Hybrid variants (Phase 4c): +label (few-shot LLM's predicted label as input) and +llm_label (explanation + label);
they need --llm_label_file and are run only when listed in --variants.

Every run goes through baseline.py, so finished runs are cached and an interrupted session
continues where it stopped. Seeds are the outer loop, so a partial run still covers all variants.

Example:
  python ablation.py --llm_file llm/llm_outputs.jsonl \
      --models roberta-base=2e-5 microsoft/deberta-v3-base=2e-5 --select_metric weighted_f1
"""

import argparse
import json
import os
import subprocess
import sys

import numpy as np

from baseline import build_parser, make_run_name

VARIANTS = {
    "base": [],
    "llm": ["--use_explanation"],
    "stance": ["--stance_weight", "{w}"],
    "llm_stance": ["--use_explanation", "--stance_weight", "{w}"],
    "label": ["--use_llm_label"],
    "llm_label": ["--use_explanation", "--use_llm_label"],
    "reply_llm": ["--input", "target", "--use_explanation"],  # control: explanation without the parent text
    "reply": ["--input", "target"],  # reply only: no parent, no explanation
    "expl_only": ["--input", "explanation", "--use_explanation"],  # Phase 13: the explanation alone
    "reply_llm_label": ["--input", "target", "--use_explanation", "--use_llm_label"],  # Phase 15: hybrid without the parent
}
DEFAULT_VARIANTS = ["base", "llm", "stance", "llm_stance"]


def run_args(model, lr, variant, seed, args):
    a = ["--model", model, "--lr", str(lr), "--input", "context_target", "--seed", str(seed), "--dataset", args.dataset,
         "--class_weights", args.class_weights,
         "--select_metric", args.select_metric, "--data_dir", args.data_dir, "--output_dir", args.output_dir]
    a += [x.format(w=args.stance_weight) for x in VARIANTS[variant]]
    if "--use_explanation" in a or "--stance_weight" in a:
        a += ["--llm_file", args.llm_file]
    if ("--use_explanation" in a or "--stance_weight" in a) and args.explainer_name:
        a += ["--explainer_name", args.explainer_name]
    if "--use_explanation" in a and args.explanation_variant:
        a += ["--explanation_variant", args.explanation_variant]
    if "--use_llm_label" in a:
        a += ["--llm_label_file", args.llm_label_file]
        if args.llm_label_name:
            a += ["--llm_label_name", args.llm_label_name]
    if args.epochs:
        a += ["--epochs", str(args.epochs)]
    if args.limit:
        a += ["--limit", str(args.limit), "--epochs", "1"]
    if args.prev_results:
        a += ["--prev_results", *args.prev_results]
    return a


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["roberta-base=2e-5"],
                   help="model=learning_rate pairs (use the learning rate chosen in tuning)")
    p.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS, choices=list(VARIANTS))
    p.add_argument("--seeds", nargs="+", type=int, default=[13, 42, 87, 123, 2024])
    p.add_argument("--stance_weight", type=float, default=0.5)
    p.add_argument("--select_metric", choices=["macro_f1", "weighted_f1"], default="weighted_f1")
    p.add_argument("--llm_file", default="llm/llm_outputs.jsonl")
    p.add_argument("--llm_label_file", default=None, help="llm_classify.py raw.jsonl with train/val/test labels")
    p.add_argument("--explanation_variant", default="", choices=["", "generic", "wrongparent", "shuffled", "masked"],
                   help="control experiments: kind of explanation for the variants that use one (needs the matching --llm_file)")
    p.add_argument("--explainer_name", default="",
                   help="name of the LLM that wrote --llm_file (e.g. llama); empty = Qwen2.5-7B-Instruct; kept in run names")
    p.add_argument("--llm_label_name", default="",
                   help="name of the label source, e.g. 4shot (empty = original 2-shot labels); kept in run names")
    p.add_argument("--data_dir", default="data/counter_context/data")
    p.add_argument("--dataset", default="yu2022", help="dataset name; must match --data_dir (e.g. cad)")
    p.add_argument("--class_weights", choices=["none", "balanced", "sqrt"], default="none")
    p.add_argument("--output_dir", default="outputs")
    p.add_argument("--prev_results", nargs="*", default=[])
    p.add_argument("--epochs", type=int, default=0, help="maximum epochs (0 = baseline.py default, 10); kept in run names")
    p.add_argument("--limit", type=int, default=0, help="smoke test: N pairs per split, 1 epoch")
    args = p.parse_args()
    if any(v in ("label", "llm_label") for v in args.variants) and not args.llm_label_file:
        p.error("the label / llm_label variants need --llm_label_file")

    models = [(m.split("=")[0], float(m.split("=")[1]) if "=" in m else 2e-5) for m in args.models]
    parser = build_parser()
    defaults = vars(parser.parse_args([]))

    results = {}
    for model, lr in models:
        for seed in args.seeds:
            for variant in args.variants:
                a = run_args(model, lr, variant, seed, args)
                subprocess.run([sys.executable, "baseline.py", *a], check=True)
                name = make_run_name(parser.parse_args(a), defaults)
                with open(os.path.join(args.output_dir, name, "results.json")) as f:
                    results.setdefault((model, variant), []).append(json.load(f))

    src = (f", LLM labels: {args.llm_label_name}" if args.llm_label_name else "") + \
          (f", explanations: {args.explanation_variant}" if args.explanation_variant else "") + \
          (f", explainer: {args.explainer_name}" if args.explainer_name else "")
    lines = [f"# Ablation (selected on validation {args.select_metric}, stance weight {args.stance_weight:g}, "
             f"{len(args.seeds)} seeds{src})", "",
             "| model | variant | weighted F1 | Δ vs base | macro F1 | Δ vs base | hate F1 | neutral F1 | counter F1 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for model, lr in models:
        base = results.get((model, "base"))
        for variant in args.variants:
            runs = results[(model, variant)]
            w = np.array([r["test"]["test_weighted_f1"] for r in runs]) * 100
            m = np.array([r["test"]["test_macro_f1"] for r in runs]) * 100
            per = {c: (np.mean([r["test_report"][c]["f1-score"] for r in runs]) * 100
                       if c in runs[0]["test_report"] else float("nan")) for c in ("hate", "neutral", "counter")}
            if base and variant != "base":
                bw = np.mean([r["test"]["test_weighted_f1"] for r in base]) * 100
                bm = np.mean([r["test"]["test_macro_f1"] for r in base]) * 100
                dw, dm = f"{w.mean() - bw:+.2f}", f"{m.mean() - bm:+.2f}"
            else:
                dw = dm = "–"
            lines.append(f"| {model} (lr {lr:g}) | {variant} | {w.mean():.2f} ± {w.std():.2f} | {dw} | "
                         f"{m.mean():.2f} ± {m.std():.2f} | {dm} | {per['hate']:.1f} | {per['neutral']:.1f} | {per['counter']:.1f} |")

    report = "\n".join(lines)
    print(report)
    suffix = "".join(f"_{x}" for x in (args.llm_label_name, args.explanation_variant, args.explainer_name) if x) + ("_smoke" if args.limit else "")
    with open(os.path.join(args.output_dir, f"ablation_{args.select_metric}{suffix}.md"), "w") as f:
        f.write(report + "\n")


if __name__ == "__main__":
    main()
