# Stance-aware, LLM-explanation-augmented hate speech detection for replies in conversation

MTech dissertation code. The task is to classify a Reddit **reply** as *hate*, *neutral* or *counter-speech*,
using its **parent comment** as context.

| File | Purpose |
|---|---|
| `baseline.py` | Trains and evaluates one run (any encoder; optional LLM explanation input and stance multi-task head) |
| `run_baselines.sh` | Phase 1/2: reply-only vs parent+reply, 5 seeds |
| `tune.py` | Phase 1b: learning-rate search, selected on validation |
| `generate_llm.py` | Phase 3a: LLM explanations + stance labels for every gold pair (resumable) |
| `ablation.py` | Phase 3–4: base / +LLM / +stance / +LLM+stance for each encoder; Phase 4c hybrid variants +label / +LLM+label |
| `llm_classify.py` | Phase 4b/4c: LLM-only baseline, zero-/few-shot over several example sets; labels train/val/test for the hybrid (resumable) |
| `prepare_cad.py` | Phase 5: CAD → parent/reply pairs in the same format (`--data_dir … --dataset cad` everywhere) |
| `significance.py` | Phase 4b: paired t-tests (Holm), paired bootstrap, error analysis with examples |
| `--class_weights` (baseline/ablation) | balanced / sqrt inverse-frequency loss weights for rare classes (Phase 5b) |
| `--llm_label_name` (baseline/ablation) | names the LLM label file (e.g. `4shot`) so hybrids trained on different labels are cached separately (Phase 6) |
| `generate_llm.py --mode generic / wrong_parent`, `--explanation_variant` | Phase 7 controls: reply-only, wrong-parent and shuffled explanations |
| `relation_tests.py`, `kaggle/phase8_relation.ipynb` | Phase 8: relational vs generic with 10 seeds, reply-only comparison, CAD interaction test and pooled test |
| `--explainer_name`, `kaggle/phase9_second_llm.ipynb` | Phase 9: explanations from two more LLMs (OLMo-2-7B, Phi-3.5-mini) |
| `lora_classify.py`, `compare_runs.py`, `kaggle/phase10_lora.ipynb` | Phase 10: fine-tuned LLM baseline (Qwen2.5-7B, QLoRA) and generic system comparison |
| `prepare_ichcl.py`, `kaggle/phase12a_ichcl_check.ipynb` | Phase 12a: HASOC password check; ICHCL 2021 (Hinglish) as parent → reply pairs (data never committed) |
| `--domain twitter_hinglish`, `--dataset ichcl`, `kaggle/phase12_ichcl.ipynb` | Phase 12: ICHCL with Hinglish prompts, binary labels, MuRIL; `compare_runs.py --subset_field level` |
| `judge_llm.py`, `explain_check.py`, `label_words.py`, `kaggle/phase13_explanations.ipynb` | Phase 13: LLM judge of the explanations; label-leakage controls (`--input explanation`, `--explanation_variant masked`); human check sheet and its scoring |
| `seed_table.py` | Per-seed table (seed, epochs trained, best epoch, validation and test F1) of any group of runs |
| `kaggle/phase14_final_checks.ipynb` | Phase 14: judge sanity check (shuffled, known-wrong explanations: `judge_llm.py` kind `rel_shuf`) and Yu et al. reply only with 10 seeds |
| `kaggle/phase15_hybrid.ipynb` | Phase 15: MuRIL tuning on ICHCL (validation only, `ablation.py --epochs`) and the hybrid (explanation + LLM label, `--variants reply_llm_label`) vs the LLM alone on ICHCL and Yu et al. |
| `kaggle/phase16_future_work.ipynb` | Phase 16: Yu et al.'s silver data + stance pre-training added to our system (`baseline.py --use_silver --stance_pretrain_epochs`); ICHCL hybrid vs 10 LLM example sets |
| `kaggle/phase16b_lora.ipynb` | Phase 16b: fine-tuned Qwen 7B (QLoRA) with reply + explanation + LLM label (`lora_classify.py --use_llm_label`) and on ICHCL |
| `summarize_shots.py` | Phase 6: LLM alone (0/2/4-shot) vs fine-tuned variants in one table per dataset |
| `aggregate.py` | mean ± std table over all finished runs |
| `kaggle/*.ipynb` | One Kaggle notebook per phase; see [KAGGLE_GUIDE.md](KAGGLE_GUIDE.md) |

## Phase 1 — baselines (reproducing Yu, Blanco & Hong, NAACL 2022)

| Setting | Model input |
|---|---|
| `target` | reply only |
| `context_target` | `<s> parent </s></s> reply </s>` (sentence pair) |

Dataset: [xinchenyu/counter_context](https://github.com/xinchenyu/counter_context). Gold split: 3,325 / 713 / 713
(train / val / test); there are also 2,094 silver training pairs. `run_baselines.sh` clones it into `data/` automatically.

### Run (Colab / Kaggle GPU)

```bash
pip install -r requirements.txt
bash run_baselines.sh roberta-base             # 2 settings x 5 seeds, prints the mean ± std table
bash run_baselines.sh microsoft/deberta-v3-base   # Phase 2 stronger-encoder baseline
```

To run a single experiment:

```bash
python baseline.py --input context_target --model roberta-base --seed 42
python baseline.py --input context_target --model roberta-base --seed 42 --use_silver
```

Each run writes `outputs/<run>/results.json`, which holds the metrics, per-class report and confusion matrix. It also writes `test_predictions.jsonl`, the per-example predictions used for significance tests and error analysis.
`python aggregate.py` summarises all runs.

### Running on Kaggle

Step-by-step instructions and time estimates for every phase are in [KAGGLE_GUIDE.md](KAGGLE_GUIDE.md). In short:

1. On Kaggle, create a notebook: *File → Import Notebook* → upload `kaggle/phase1_baselines.ipynb`.
2. Under *Settings*, set **Accelerator: GPU T4 x2** and turn **Internet on**. Turning Internet on needs a phone-verified Kaggle account.
3. Click **Save Version → Save & Run All (Commit)**. This runs in the background, so you can close the browser.
   When it finishes, everything in `/kaggle/working/outputs` is saved as that version's output.
4. **Later phases:** in the new notebook, use *Add Input → Your Work →* this notebook. The baseline results then appear under
   `/kaggle/input/<name>/outputs`. Pass that folder via `--prev_results` (the notebook does it automatically) and finished runs
   are copied over instead of retrained.

### Caching (no retraining)
- A run is skipped if `results.json` for the same run name **and the same training settings** already exists in
  `--output_dir` or any `--prev_results` folder. If you change a setting such as `--lr`, the run trains again.
- A run that was interrupted has no `results.json`, so rerunning the script only trains the missing runs.
- Use `--force` to retrain anyway. For hyperparameter sweeps, use a separate `--output_dir`, because a retrained run
  overwrites the folder of the same name.

### Notes
- Model selection uses gold validation macro-F1 with early stopping (patience 3). Results are reported on gold test.
- Silver data is only ever added to *training*.
- The label ids are mapped as `0=hate, 1=neutral, 2=counter`. This mapping was inferred from the class frequencies and examples, so confirm it against the paper before reporting per-class scores.
- Roughly 10–15 minutes per run on a T4 for roberta-base.
