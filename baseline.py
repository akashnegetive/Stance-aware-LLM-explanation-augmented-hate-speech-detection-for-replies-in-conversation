"""Phase 1 baselines for context-aware hate / counter-speech detection on replies.

Reproduces the two baselines from Yu, Blanco & Hong (NAACL 2022):
  * target         -> classifier sees only the reply ("target")
  * context_target -> classifier sees parent comment ("context") + reply as a sentence pair

Data: https://github.com/xinchenyu/counter_context  (data/gold/{train,val,test}.jsonl)
Each line: {"idx": int, "label": "0"|"1"|"2", "context": str, "target": str}

Example:
  python baseline.py --input context_target --model roberta-base --seed 42

Ablation features (need an LLM file from generate_llm.py):
  --use_explanation   append the LLM's explanation of the parent->reply relation to the input
  --stance_weight W   multi-task training: extra head predicting the reply's stance toward the parent
                      (LLM labels), loss = CE(hate) + W * CE(stance). W = 0 is exactly the base model.
  --use_llm_label     hybrid: append the few-shot LLM's own predicted label (llm_classify.py raw.jsonl,
                      given with --llm_label_file) to the input; the encoder learns when to trust it.
  --explanation_variant V
                      control experiments (Phase 7), part of the run name: generic / wrongparent = the --llm_file holds
                      reply-only or wrong-parent explanations (generate_llm.py --mode); shuffled = each pair gets the
                      explanation of another pair from the same split (fixed permutation), i.e. same text style, wrong content.
                      masked (Phase 13) = words that name a class (hateful, insult, counters, ...; label_words.py) are
                      removed from the explanation, to test whether the gain comes from leaked label words.
  --input explanation Phase 13: the classifier sees the explanation only (no reply, no parent); needs --use_explanation.
  --llm_label_name N  which LLM labels these are (e.g. 4shot); empty = the original 2-shot labels. Part of the
                      run name, so hybrids trained on different label files are cached separately.
  --explainer_name N  which LLM wrote the --llm_file (e.g. llama); empty = the original Qwen2.5-7B-Instruct file.
                      Part of the run name, so explanations from different LLMs are cached separately.
  --use_silver        add Yu et al.'s silver pairs (silver/train.jsonl + silver/val.jsonl) to training. With LLM inputs
                      the --llm_file / --llm_label_file must also cover the splits "silver_train" and "silver_val"
                      (generate_llm.py / llm_classify.py --splits silver_train silver_val).
  --stance_pretrain_epochs N
                      Phase 16, stance pre-training: before the hate task, the encoder is first trained for N epochs to
                      predict the reply's stance toward its parent (support / oppose / neutral; the LLM's stance labels
                      from --llm_file) on parent + reply pairs of the training data (with silver pairs if --use_silver).
                      Its classification head is then dropped and the hate task is trained as usual.

Runs are cached: if <output_dir>/<run>/results.json (or the same file under any --prev_results
directory) exists with the same training settings, the run is skipped instead of retrained.
"""

import argparse
import json
import math
import os
import random
import shutil

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)
from transformers.modeling_outputs import SequenceClassifierOutput

import label_words

# Label ids as stored in the dataset. Names follow the paper's three classes;
# verify the id -> name mapping against the paper before reporting per-class numbers.
LABEL_NAMES = {0: "hate", 1: "neutral", 2: "counter"}
# Datasets with other label sets (ids as written by their prepare_*.py).
DATASET_LABELS = {"ichcl": {0: "hate", 1: "not_hate"}}


def label_names_for(dataset):
    return DATASET_LABELS.get(dataset, LABEL_NAMES)
# Stance of the reply toward its parent comment, as produced by generate_llm.py.
STANCE_IDS = {"support": 0, "oppose": 1, "neutral": 2}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for r in rows:
        r["label"] = int(r["label"])
        r["context"] = (r.get("context") or "").strip()
        r["target"] = (r.get("target") or "").strip()
    return rows


def attach_llm_outputs(rows, split, llm):
    """Add the LLM's explanation and stance to each row; every gold pair must have one."""
    missing = [r["idx"] for r in rows if (split, r["idx"]) not in llm]
    if missing:
        raise SystemExit(f"LLM file has no output for {len(missing)} {split} pairs (e.g. idx {missing[:5]}); "
                         "finish generate_llm.py first")
    for r in rows:
        out = llm[(split, r["idx"])]
        r["explanation"] = out["explanation"]
        r["stance"] = STANCE_IDS[out["stance"]]


def shuffle_explanations(rows, seed=0):
    """Control: give every row the explanation of another row (fixed derangement, independent of the training seed)."""
    rng = random.Random(seed)
    order = list(range(len(rows)))
    rng.shuffle(order)
    expl = [r["explanation"] for r in rows]
    for i in range(len(order)):
        rows[order[i]]["explanation"] = expl[order[(i + 1) % len(order)]] if len(rows) > 1 else expl[order[i]]


def attach_llm_labels(rows, split, labels):
    """Add the few-shot LLM's predicted label to each row; every gold pair must have one."""
    missing = [r["idx"] for r in rows if (split, r["idx"]) not in labels]
    if missing:
        raise SystemExit(f"LLM label file has no label for {len(missing)} {split} pairs (e.g. idx {missing[:5]}); "
                         "run llm_classify.py with --splits train val test first")
    for r in rows:
        r["llm_label"] = labels[(split, r["idx"])]["pred_label"]


def read_llm_file(path):
    llm = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                o = json.loads(line)
                llm[(o.get("split", "test"), o["idx"])] = o  # early llm_classify files had test only
    return llm


class PairDataset(Dataset):
    def __init__(self, rows, tokenizer, input_mode, max_len, use_explanation=False, with_stance=False,
                 use_llm_label=False):
        second = [r["target"] for r in rows]
        if use_explanation:
            # The explanation goes after the reply; truncation removes text from the longer segment first.
            second = [f"{t} {tokenizer.sep_token} {r['explanation']}" for t, r in zip(second, rows)]
        if use_llm_label:
            second = [f"{t} {tokenizer.sep_token} LLM label: {r['llm_label']}" for t, r in zip(second, rows)]
        if input_mode == "explanation":
            # Phase 13 control: the explanation alone, without the reply or the parent.
            self.enc = tokenizer([r["explanation"] for r in rows], truncation=True, max_length=max_len)
        elif input_mode == "target":
            self.enc = tokenizer(second, truncation=True, max_length=max_len)
        else:
            # Parent comment first, reply second. Long parents are truncated before the reply.
            self.enc = tokenizer(
                [r["context"] for r in rows],
                second,
                truncation="longest_first",
                max_length=max_len,
            )
        self.labels = [r["label"] for r in rows]
        self.stance = [r["stance"] for r in rows] if with_stance else None

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.labels[i]
        if self.stance is not None:
            item["stance_labels"] = self.stance[i]
        return item


class StanceMultiTaskModel(nn.Module):
    """The unchanged sequence classifier plus a stance head on the first-token representation.

    Hate predictions come from the original classification head, so with stance_weight = 0
    this is exactly the base model; the stance head only adds a training signal.
    """

    def __init__(self, base, num_stance, stance_weight, class_weight=None):
        super().__init__()
        self.base = base
        hidden = base.config.hidden_size
        self.stance_head = nn.Sequential(
            nn.Dropout(0.1), nn.Linear(hidden, hidden), nn.Tanh(), nn.Dropout(0.1), nn.Linear(hidden, num_stance))
        self.stance_weight = stance_weight
        self.register_buffer("class_weight", class_weight, persistent=False)

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, labels=None, stance_labels=None):
        extra = {"token_type_ids": token_type_ids} if token_type_ids is not None else {}
        out = self.base(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, **extra)
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(out.logits, labels, weight=self.class_weight)
            if stance_labels is not None:
                stance_logits = self.stance_head(out.hidden_states[-1][:, 0])
                loss = loss + self.stance_weight * nn.functional.cross_entropy(stance_logits, stance_labels)
        return SequenceClassifierOutput(loss=loss, logits=out.logits)


# Arguments that only control where files go; they do not change the trained model.
NON_TRAINING_ARGS = {"data_dir", "output_dir", "prev_results", "keep_checkpoint", "force", "llm_file",
                     "llm_label_file"}


# Settings that get a tag in the run name when changed from their default,
# so tuning and ablation runs never overwrite the default-setting runs.
TUNABLE_ARGS = {"dataset": "ds-", "use_explanation": "expl", "stance_weight": "stance", "use_llm_label": "lab",
                "stance_pretrain_epochs": "spt",
                "llm_label_name": "src-", "explanation_variant": "ex-", "explainer_name": "xm-",
                "lr": "lr", "batch_size": "bs", "epochs": "ep", "max_len": "len",
                "warmup_ratio": "wu", "weight_decay": "wd", "patience": "pat", "select_metric": "sel",
                "class_weights": "cw-", "limit": "lim"}


def training_config(args):
    return {k: v for k, v in vars(args).items() if k not in NON_TRAINING_ARGS}


def make_run_name(args, defaults):
    def tag(k, name):
        v = getattr(args, k)
        if isinstance(v, bool):
            return f"_{name}"
        return f"_{name}{v:g}" if isinstance(v, float) else f"_{name}{v}"

    tags = "".join(tag(k, name) for k, name in TUNABLE_ARGS.items() if getattr(args, k) != defaults[k])
    silver = "_silver" if args.use_silver else ""
    return f"{args.model.replace('/', '_')}_{args.input}{silver}{tags}_s{args.seed}"


def find_cached_run(run_name, args, defaults):
    """Return the run directory of a finished run with identical training settings, if any."""
    for base in [args.output_dir] + list(args.prev_results):
        path = os.path.join(base, run_name, "results.json")
        if not os.path.isfile(path):
            continue
        with open(path) as f:
            saved = json.load(f)
        # Options added after a run was saved are treated as having their default value.
        saved_config = {k: v for k, v in {**defaults, **saved["args"]}.items() if k not in NON_TRAINING_ARGS}
        if saved_config == training_config(args):
            return os.path.dirname(path)
        print(f"[{run_name}] found {path} but its settings differ; ignoring it")
    return None


class WeightedLossTrainer(Trainer):
    """Trainer whose classification loss weights each class (for rare classes such as CAD counter-speech)."""

    def __init__(self, *args, class_weight=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weight = class_weight

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(**{k: v for k, v in inputs.items() if k != "labels"})
        loss = nn.functional.cross_entropy(outputs.logits.float(), inputs["labels"],
                                           weight=self.class_weight.to(outputs.logits.device))
        return (loss, outputs) if return_outputs else loss


def class_weights(labels, mode, num_labels=len(LABEL_NAMES)):
    """Per-class loss weights from training-label counts: 'balanced' = N / (K * n_c); 'sqrt' = its square root."""
    counts = np.bincount(labels, minlength=num_labels).astype(float)
    w = counts.sum() / (len(counts) * np.maximum(counts, 1))
    return torch.tensor(np.sqrt(w) if mode == "sqrt" else w, dtype=torch.float)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "macro_f1": f1_score(labels, preds, average="macro"),
        "weighted_f1": f1_score(labels, preds, average="weighted"),
        "accuracy": float((preds == labels).mean()),
    }


def stance_pretrain(model, tokenizer, train, val, args, out_dir):
    """Phase 16: train the encoder of `model` on the reply's stance toward its parent (LLM labels), in place.

    A separate 3-class model shares nothing with `model` but its encoder weights: it is trained on parent + reply pairs
    for a fixed number of epochs, and its encoder is then copied into `model` (whose hate head stays newly initialised).
    """
    def stance_rows(rows):
        return [{**r, "label": r["stance"]} for r in rows]

    smodel = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=len(STANCE_IDS)).float()
    ds_tr = PairDataset(stance_rows(train), tokenizer, "context_target", args.max_len)
    ds_va = PairDataset(stance_rows(val), tokenizer, "context_target", args.max_len)
    steps = math.ceil(len(ds_tr) / args.batch_size) * args.stance_pretrain_epochs
    targs = TrainingArguments(
        output_dir=os.path.join(out_dir, "stance_ckpt"), num_train_epochs=args.stance_pretrain_epochs,
        learning_rate=args.lr, per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=64,
        warmup_steps=int(args.warmup_ratio * steps), weight_decay=args.weight_decay, eval_strategy="no",
        save_strategy="no", fp16=torch.cuda.is_available(), seed=args.seed, logging_steps=50, report_to="none")
    trainer = Trainer(model=smodel, args=targs, train_dataset=ds_tr, data_collator=DataCollatorWithPadding(tokenizer))
    trainer.train()
    pred = trainer.predict(ds_va)
    acc = float((np.argmax(pred.predictions, axis=-1) == np.array(ds_va.labels)).mean())
    counts = np.bincount(ds_tr.labels, minlength=len(STANCE_IDS)).tolist()
    print(f"stance pre-training: {len(ds_tr)} pairs (support/oppose/neutral {counts}), "
          f"{args.stance_pretrain_epochs} epochs, validation stance accuracy {100 * acc:.1f}%")
    missing = model.base_model.load_state_dict(smodel.base_model.state_dict(), strict=False)
    assert not missing.missing_keys, f"encoder weights not copied: {missing.missing_keys[:5]}"
    shutil.rmtree(os.path.join(out_dir, "stance_ckpt"), ignore_errors=True)
    del smodel, trainer
    torch.cuda.empty_cache()
    return acc


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data/counter_context/data")
    p.add_argument("--dataset", default="yu2022",
                   help="dataset name (e.g. cad); part of the run name when not the default, so runs on different "
                        "datasets never share a cache entry")
    p.add_argument("--input", choices=["target", "context_target", "explanation"], default="context_target",
                   help="explanation = the LLM explanation alone (Phase 13 control; needs --use_explanation)")
    p.add_argument("--model", default="roberta-base")
    p.add_argument("--use_silver", action="store_true", help="add silver train/val data to gold train/val")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--select_metric", choices=["macro_f1", "weighted_f1"], default="macro_f1",
                   help="validation metric used to pick the best epoch (the paper reports weighted F1)")
    p.add_argument("--llm_file", default=None, help="explanations + stance labels from generate_llm.py")
    p.add_argument("--use_explanation", action="store_true", help="append the LLM explanation to the input")
    p.add_argument("--stance_weight", type=float, default=0.0, help="weight of the auxiliary stance loss (0 = off)")
    p.add_argument("--stance_pretrain_epochs", type=int, default=0,
                   help="stance pre-training epochs before the hate task (0 = off; needs --llm_file for stance labels)")
    p.add_argument("--class_weights", choices=["none", "balanced", "sqrt"], default="none",
                   help="weight the classification loss by inverse class frequency (balanced) or its square root")
    p.add_argument("--llm_label_file", default=None, help="raw.jsonl from llm_classify.py --splits train val test")
    p.add_argument("--use_llm_label", action="store_true", help="append the few-shot LLM's predicted label to the input")
    p.add_argument("--explanation_variant", default="", choices=["", "generic", "wrongparent", "shuffled", "masked"],
                   help="control experiments: which kind of explanation is used (empty = the relational explanation; "
                        "masked = label-naming words removed)")
    p.add_argument("--explainer_name", default="",
                   help="name of the LLM that wrote --llm_file (e.g. llama); empty = Qwen2.5-7B-Instruct; kept in run names")
    p.add_argument("--llm_label_name", default="",
                   help="name of the label source (e.g. 4shot); empty = the original 2-shot labels")
    p.add_argument("--limit", type=int, default=0, help="use only the first N pairs of each split (smoke tests)")
    p.add_argument("--output_dir", default="outputs")
    p.add_argument("--keep_checkpoint", action="store_true")
    p.add_argument("--prev_results", nargs="*", default=[],
                   help="read-only dirs with earlier outputs (e.g. a Kaggle input); finished runs found there are reused")
    p.add_argument("--force", action="store_true", help="retrain even if a cached result exists")
    return p


def main():
    p = build_parser()
    args = p.parse_args()
    defaults = vars(p.parse_args([]))
    uses_llm = args.use_explanation or args.stance_weight > 0 or args.stance_pretrain_epochs > 0
    if uses_llm and not args.llm_file:
        p.error("--use_explanation / --stance_weight / --stance_pretrain_epochs need --llm_file")
    if args.use_llm_label and not args.llm_label_file:
        p.error("--use_llm_label needs --llm_label_file")
    if args.input == "explanation" and not args.use_explanation:
        p.error("--input explanation needs --use_explanation and --llm_file")
    if args.explanation_variant and not args.use_explanation:
        p.error("--explanation_variant only applies with --use_explanation")
    if args.explainer_name and not uses_llm:
        p.error("--explainer_name only applies with --use_explanation / --stance_weight / --stance_pretrain_epochs")
    if args.llm_label_name and not args.use_llm_label:
        p.error("--llm_label_name only applies with --use_llm_label")

    set_seed(args.seed)
    run_name = make_run_name(args, defaults)
    out_dir = os.path.join(args.output_dir, run_name)

    cached = None if args.force else find_cached_run(run_name, args, defaults)
    if cached:
        if os.path.abspath(cached) != os.path.abspath(out_dir):
            shutil.copytree(cached, out_dir, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("ckpt"))
        print(f"[{run_name}] cached result found in {cached}; skipping training")
        return
    os.makedirs(out_dir, exist_ok=True)

    train = read_jsonl(os.path.join(args.data_dir, "gold", "train.jsonl"))
    val = read_jsonl(os.path.join(args.data_dir, "gold", "val.jsonl"))
    test = read_jsonl(os.path.join(args.data_dir, "gold", "test.jsonl"))
    # Silver data is only ever added to training; model selection and testing stay on gold. Silver idx values restart
    # at 0, so LLM outputs for silver pairs are looked up under their own split names before the lists are joined.
    silver = []
    if args.use_silver:
        silver = [("silver_train", read_jsonl(os.path.join(args.data_dir, "silver", "train.jsonl"))),
                  ("silver_val", read_jsonl(os.path.join(args.data_dir, "silver", "val.jsonl")))]
    if args.limit:
        train, val, test = train[:args.limit], val[:args.limit], test[:args.limit]
        silver = [(s, rows[:args.limit]) for s, rows in silver]
    groups = [("train", train), ("val", val), ("test", test)] + silver
    if uses_llm:
        llm = read_llm_file(args.llm_file)
        for split, rows in groups:
            attach_llm_outputs(rows, split, llm)
            if args.explanation_variant == "shuffled":
                shuffle_explanations(rows)
            elif args.explanation_variant == "masked":
                for r in rows:
                    r["explanation"] = label_words.mask(r["explanation"])
    if args.use_llm_label:
        labels = read_llm_file(args.llm_label_file)
        for split, rows in groups:
            attach_llm_labels(rows, split, labels)
    for _, rows in silver:
        train += rows
    print(f"[{run_name}] train={len(train)} val={len(val)} test={len(test)}")

    label_names = label_names_for(args.dataset)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=len(label_names),
        id2label=label_names,
        label2id={v: k for k, v in label_names.items()},
    )
    # transformers v5 loads weights in the dtype they were saved in (fp16 for DeBERTa-v3); mixed-precision
    # training needs fp32 master weights, otherwise it fails with "Attempting to unscale FP16 gradients".
    model = model.float()
    cw = (class_weights([r["label"] for r in train], args.class_weights, len(label_names))
          if args.class_weights != "none" else None)
    if cw is not None:
        print(f"[{run_name}] class weights ({args.class_weights}): "
              + ", ".join(f"{label_names[i]} {w:.2f}" for i, w in enumerate(cw.tolist())))
    if args.stance_pretrain_epochs:
        stance_pretrain(model, tokenizer, train, val, args, out_dir)
    with_stance = args.stance_weight > 0
    if with_stance:
        model = StanceMultiTaskModel(model, len(STANCE_IDS), args.stance_weight, cw)

    def make_ds(rows):
        return PairDataset(rows, tokenizer, args.input, args.max_len, args.use_explanation, with_stance,
                           args.use_llm_label)

    ds_train, ds_val, ds_test = make_ds(train), make_ds(val), make_ds(test)
    truncated = sum(len(ids) >= args.max_len for ids in ds_train.enc["input_ids"])
    print(f"[{run_name}] {truncated} of {len(ds_train)} training inputs reach max_len={args.max_len} (truncated)")

    # transformers v5 removed `warmup_ratio`; an integer step count works in both v4 and v5.
    total_steps = math.ceil(len(ds_train) / args.batch_size) * args.epochs
    warmup_steps = int(args.warmup_ratio * total_steps)

    training_args = TrainingArguments(
        output_dir=os.path.join(out_dir, "ckpt"),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=64,
        warmup_steps=warmup_steps,
        weight_decay=args.weight_decay,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model=args.select_metric,
        greater_is_better=True,
        fp16=torch.cuda.is_available(),
        seed=args.seed,
        # Only the hate labels are evaluation targets; stance_labels is an extra training input.
        label_names=["labels"],
        logging_steps=50,
        report_to="none",
    )

    # Without a stance head, class weights need a Trainer that computes the weighted loss itself.
    extra = {"class_weight": cw} if cw is not None and not with_stance else {}
    trainer = (WeightedLossTrainer if extra else Trainer)(**extra,
        model=model,
        args=training_args,
        train_dataset=ds_train,
        eval_dataset=ds_val,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)],
    )
    train_output = trainer.train()

    val_metrics = trainer.evaluate(ds_val, metric_key_prefix="val")
    pred = trainer.predict(ds_test, metric_key_prefix="test")
    y_pred = np.argmax(pred.predictions, axis=-1)
    y_true = pred.label_ids
    ids = sorted(label_names)
    names = [label_names[i] for i in ids]
    report = classification_report(y_true, y_pred, labels=ids, target_names=names, digits=4, output_dict=True,
                                   zero_division=0)
    print(classification_report(y_true, y_pred, labels=ids, target_names=names, digits=4, zero_division=0))

    results = {
        "run_name": run_name,
        "args": vars(args),
        "train_runtime_sec": train_output.metrics.get("train_runtime"),
        "val": val_metrics,
        "test": pred.metrics,
        "test_report": report,
        "test_confusion_matrix": confusion_matrix(y_true, y_pred, labels=ids).tolist(),
    }
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Per-example predictions, needed later for significance tests and error analysis.
    with open(os.path.join(out_dir, "test_predictions.jsonl"), "w", encoding="utf-8") as f:
        for r, yp, logit in zip(test, y_pred, pred.predictions):
            f.write(json.dumps({"idx": r["idx"], "label": r["label"], "pred": int(yp),
                                "logits": [float(x) for x in logit]}) + "\n")

    if not args.keep_checkpoint:
        shutil.rmtree(os.path.join(out_dir, "ckpt"), ignore_errors=True)
    print(f"[{run_name}] test macro-F1 = {pred.metrics['test_macro_f1']:.4f}  -> {out_dir}/results.json")


if __name__ == "__main__":
    main()
