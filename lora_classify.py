"""Fine-tuned LLM baseline: Qwen2.5-7B-Instruct trained with QLoRA as a 3-class classifier (hate / neutral / counter).

Answers "why not just fine-tune the LLM?": the LLM itself is trained on the same gold data (4-bit weights, LoRA adapters
on every linear layer, a classification head on the last token), one T4 GPU per run. Inputs as in baseline.py:
  --input context_target   parent + reply (the standard setting)
  --input target --use_explanation --llm_file F   reply + LLM explanation (our main input, for a like-for-like test)
  --use_llm_label --llm_label_file F               Phase 16: also the prompted LLM's own label (our hybrid's three inputs)
  --dataset ichcl                                  Phase 16: binary hate / not hate (HASOC 2021 ICHCL)
  --explanation_variant generic                    names a run whose --llm_file holds reply-only explanations

The best epoch is chosen on validation weighted F1. Output: <output_dir>/<run>/results.json and test_predictions.jsonl
in the same format as baseline.py, so compare_runs.py can test it against any other system. Finished runs are skipped
(also when found under --prev_results).

  python lora_classify.py --dataset yu2022 --seed 13 --output_dir outputs_lora
"""

import argparse
import json
import math
import os
import shutil

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score

LABEL_NAMES = {0: "hate", 1: "neutral", 2: "counter"}
DATASET_LABELS = {"ichcl": {0: "hate", 1: "not_hate"}}  # same ids as prepare_ichcl.py / baseline.py


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for r in rows:
        r["label"] = int(r["label"])
        r["context"] = (r.get("context") or "").strip()
        r["target"] = (r.get("target") or "").strip()
    return rows


def read_llm_file(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                o = json.loads(line)
                out[(o.get("split", "test"), o["idx"])] = o
    return out


def make_text(r, args):
    parts = []
    if args.input == "context_target":
        parts.append(f"Parent comment: {r['context'][:args.max_context_chars]}")
    parts.append(f"Reply: {r['target']}")
    if args.use_explanation:
        parts.append(f"Explanation: {r['explanation']}")
    if args.use_llm_label:
        parts.append(f"LLM label: {r['llm_label']}")
    return "\n".join(parts)


def run_name(args):
    model = args.model.split("/")[-1]
    expl = ("_expl" + (f"_xm-{args.explainer_name}" if args.explainer_name else "")
            + (f"_ex-{args.explanation_variant}" if args.explanation_variant else "")) if args.use_explanation else ""
    lab = ("_lab" + (f"_src-{args.llm_label_name}" if args.llm_label_name else "")) if args.use_llm_label else ""
    lim = f"_lim{args.limit}" if args.limit else ""
    return (f"lora_{model}_{args.dataset}_{args.input}{expl}{lab}_r{args.lora_r}_ep{args.epochs}_lr{args.lr:g}{lim}"
            f"_s{args.seed}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--dataset", default="yu2022")
    p.add_argument("--data_dir", default="data/counter_context/data")
    p.add_argument("--input", choices=["target", "context_target"], default="context_target")
    p.add_argument("--use_explanation", action="store_true")
    p.add_argument("--llm_file", default=None)
    p.add_argument("--explainer_name", default="")
    p.add_argument("--explanation_variant", default="", choices=["", "generic"])
    p.add_argument("--use_llm_label", action="store_true")
    p.add_argument("--llm_label_file", default=None, help="raw.jsonl from llm_classify.py --splits train val test")
    p.add_argument("--llm_label_name", default="")
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--max_len", type=int, default=320)
    p.add_argument("--max_context_chars", type=int, default=1500)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--limit", type=int, default=0, help="smoke test: first N pairs per split")
    p.add_argument("--output_dir", default="outputs_lora")
    p.add_argument("--prev_results", nargs="*", default=[])
    args = p.parse_args()
    if args.use_explanation and not args.llm_file:
        p.error("--use_explanation needs --llm_file")
    if args.use_llm_label and not args.llm_label_file:
        p.error("--use_llm_label needs --llm_label_file")
    label_names = DATASET_LABELS.get(args.dataset, LABEL_NAMES)

    name = run_name(args)
    out_dir = os.path.join(args.output_dir, name)
    for base in [args.output_dir] + list(args.prev_results):
        if os.path.isfile(os.path.join(base, name, "results.json")):
            if os.path.abspath(os.path.join(base, name)) != os.path.abspath(out_dir):
                shutil.copytree(os.path.join(base, name), out_dir, dirs_exist_ok=True, ignore=shutil.ignore_patterns("ckpt"))
            print(f"[{name}] cached result found in {base}; skipping")
            return

    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig,
                              DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

    set_seed(args.seed)
    splits = {s: read_jsonl(os.path.join(args.data_dir, "gold", f"{s}.jsonl")) for s in ("train", "val", "test")}
    if args.limit:
        splits = {s: rows[:args.limit] for s, rows in splits.items()}
    if args.use_explanation:
        llm = read_llm_file(args.llm_file)
        for s, rows in splits.items():
            missing = [r["idx"] for r in rows if (s, r["idx"]) not in llm]
            if missing:
                raise SystemExit(f"LLM file has no output for {len(missing)} {s} pairs")
            for r in rows:
                r["explanation"] = llm[(s, r["idx"])]["explanation"]
    if args.use_llm_label:
        labels = read_llm_file(args.llm_label_file)
        for s, rows in splits.items():
            missing = [r["idx"] for r in rows if (s, r["idx"]) not in labels]
            if missing:
                raise SystemExit(f"LLM label file has no label for {len(missing)} {s} pairs")
            for r in rows:
                r["llm_label"] = labels[(s, r["idx"])]["pred_label"]

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    def encode(rows):
        enc = tok([make_text(r, args) for r in rows], truncation=True, max_length=args.max_len)
        return Dataset.from_dict({**enc, "labels": [r["label"] for r in rows]})

    ds = {s: encode(rows) for s, rows in splits.items()}

    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=len(label_names), quantization_config=quant,
                                                               dtype=torch.float16, device_map={"": 0})
    model.config.pad_token_id = tok.pad_token_id
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(task_type="SEQ_CLS", r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    def metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"weighted_f1": f1_score(labels, preds, average="weighted"),
                "macro_f1": f1_score(labels, preds, average="macro"), "accuracy": float((preds == labels).mean())}

    # Settings are passed only if this transformers version knows them (names change between versions).
    import inspect
    steps = math.ceil(len(ds["train"]) / (args.batch_size * args.grad_accum)) * args.epochs
    wanted = dict(
        output_dir=os.path.join(out_dir, "ckpt"), num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size, gradient_accumulation_steps=args.grad_accum,
        per_device_eval_batch_size=8, warmup_steps=max(1, int(0.05 * steps)), weight_decay=0.0,
        lr_scheduler_type="linear", fp16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, optim="paged_adamw_8bit", group_by_length=True,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1, load_best_model_at_end=True,
        metric_for_best_model="weighted_f1", greater_is_better=True, logging_steps=25, report_to="none", seed=args.seed)
    known = set(inspect.signature(TrainingArguments.__init__).parameters)
    if "eval_strategy" not in known and "evaluation_strategy" in known:
        wanted["evaluation_strategy"] = wanted.pop("eval_strategy")
    skipped = sorted(k for k in wanted if k not in known)
    if skipped:
        print("TrainingArguments: not supported by this transformers version, skipped:", skipped)
    targs = TrainingArguments(**{k: v for k, v in wanted.items() if k in known})
    trainer = Trainer(model=model, args=targs, train_dataset=ds["train"], eval_dataset=ds["val"],
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics)
    train_out = trainer.train()

    val_metrics = trainer.evaluate(ds["val"], metric_key_prefix="val")
    pred = trainer.predict(ds["test"], metric_key_prefix="test")
    logits = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
    y_pred, y_true = np.argmax(logits, axis=-1), pred.label_ids
    ids = sorted(label_names)
    names = [label_names[i] for i in ids]
    report = classification_report(y_true, y_pred, labels=ids, target_names=names, digits=4, output_dict=True,
                                   zero_division=0)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump({"run_name": name, "system": "lora", "args": vars(args),
                   "train_runtime_sec": train_out.metrics.get("train_runtime"), "val": val_metrics, "test": pred.metrics,
                   "test_report": report, "test_confusion_matrix": confusion_matrix(y_true, y_pred, labels=ids).tolist()},
                  f, indent=2)
    with open(os.path.join(out_dir, "test_predictions.jsonl"), "w", encoding="utf-8") as f:
        for r, yp, lg in zip(splits["test"], y_pred, logits):
            f.write(json.dumps({"idx": r["idx"], "label": r["label"], "pred": int(yp),
                                "logits": [float(x) for x in lg]}) + "\n")
    shutil.rmtree(os.path.join(out_dir, "ckpt"), ignore_errors=True)
    print(f"[{name}] test weighted F1 = {pred.metrics['test_weighted_f1']:.4f}, "
          f"macro F1 = {pred.metrics['test_macro_f1']:.4f} -> {out_dir}")


if __name__ == "__main__":
    main()
