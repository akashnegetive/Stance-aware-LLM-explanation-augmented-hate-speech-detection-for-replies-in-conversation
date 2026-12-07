"""Phase 6/7 summary: LLM alone (0/2/4-shot) vs fine-tuned RoBERTa variants (incl. the Phase 7 controls), one table per dataset.

Reads results.json files written by llm_classify.py and baseline.py (CPU only, no model loading).
Fine-tuned rows: RoBERTa-base, parent + reply, selected on validation weighted F1; the hybrid rows say which
LLM labels they were trained with (2-shot = the original labels, 4-shot = --llm_label_name 4shot).

  python summarize_shots.py --results_dirs outputs /kaggle/input/**/outputs --name "Yu et al."
  python summarize_shots.py --results_dirs outputs_cad --dataset cad --class_weights balanced --name CAD
"""

import argparse
import glob
import json
import os
import re

import numpy as np

VARIANT_NAMES = {"base": "RoBERTa base", "llm": "+ explanation", "label": "+ LLM label", "llm_label": "hybrid (explanation + label)",
                 "llm_generic": "+ generic explanation (reply only, control)",
                 "llm_wrongparent": "+ wrong-parent explanation (control)",
                 "llm_shuffled": "+ shuffled explanation (control)",
                 "reply_llm": "reply + explanation, no parent text (control)",
                 "reply_llm_generic": "reply + generic explanation, no parent text (control)"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dirs", nargs="+", required=True)
    p.add_argument("--dataset", default="yu2022")
    p.add_argument("--class_weights", default="none")
    p.add_argument("--model", default="roberta-base")
    p.add_argument("--name", default="")
    args = p.parse_args()

    dirs = sorted({d for pat in args.results_dirs for d in glob.glob(pat, recursive=True)})
    llm, ft = {}, {}
    for d in dirs:
        for path in glob.glob(os.path.join(d, "*", "results.json")):
            with open(path) as f:
                r = json.load(f)
            a = r.get("args", {})
            if a.get("limit"):
                continue
            w, m = 100 * r["test"]["test_weighted_f1"], 100 * r["test"]["test_macro_f1"]
            if r.get("system") == "llm_baseline":
                if a.get("dataset", "yu2022") != args.dataset:
                    continue
                shots = a.get("shots", 0)
                llm.setdefault(shots, {})[r["run_name"]] = (w, m)
                continue
            if (a.get("dataset", "yu2022") != args.dataset or a.get("model") != args.model
                    or (a.get("input") != "context_target" and not (a.get("input") == "target" and a.get("use_explanation")))
                    or a.get("select_metric") != "weighted_f1"
                    or a.get("class_weights", "none") != args.class_weights or a.get("stance_weight", 0)):
                continue
            lab = a.get("use_llm_label", False)
            var = ("llm" if a.get("use_explanation") else "") + ("_label" if lab else "")
            var = var.strip("_") or "base"
            if a.get("use_explanation") and a.get("explanation_variant"):
                var += "_" + a["explanation_variant"]
            if (a.get("use_explanation") or a.get("stance_weight")) and a.get("explainer_name"):
                var += "_" + a["explainer_name"]
            if a.get("input") == "target":
                var = "reply_" + var
            src = (a.get("llm_label_name") or "2shot") if lab else ""
            ft.setdefault((var, src), {})[a["seed"]] = (w, m)

    title = f"## {args.name or args.dataset}" + (f" (class weights: {args.class_weights})" if args.class_weights != "none" else "")
    lines = [title, "", "| system | runs | weighted F1 | macro F1 |", "|---|---|---|---|"]
    for shots in sorted(llm):
        vals = np.array(list(llm[shots].values()))
        lines.append(f"| LLM alone, {shots}-shot | {len(vals)} example set(s) | {vals[:, 0].mean():.2f} ± {vals[:, 0].std():.2f} | "
                     f"{vals[:, 1].mean():.2f} ± {vals[:, 1].std():.2f} |")
    order = ["base", "llm", "label", "llm_label", "llm_generic", "llm_wrongparent", "llm_shuffled", "reply_llm", "reply_llm_generic"]
    for (var, src) in sorted(ft, key=lambda k: (order.index(k[0]) if k[0] in order else 9, k[1])):
        vals = np.array(list(ft[(var, src)].values()))
        label = VARIANT_NAMES.get(var, var) + (f", {re.sub(r'(\d)shot', r'\1-shot', src)} labels" if src else "")
        lines.append(f"| {label} | {len(vals)} seeds | {vals[:, 0].mean():.2f} ± {vals[:, 0].std():.2f} | "
                     f"{vals[:, 1].mean():.2f} ± {vals[:, 1].std():.2f} |")
    print("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
