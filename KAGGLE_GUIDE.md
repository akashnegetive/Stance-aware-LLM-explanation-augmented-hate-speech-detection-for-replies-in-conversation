# Running every phase on Kaggle

There is one Kaggle notebook per phase. Each notebook attaches the outputs of the earlier ones, so nothing is trained twice.
This guide is updated each time a new phase is committed.

> **Times are estimates** for one Tesla T4. Phase 1 records real training time (`train_min` in `summary.md`);
> use it to rescale the later estimates.

## Weekly GPU budget

Kaggle gives about **30 GPU hours per week**, with at most **12 hours per session**. Planned use:

| Phase | What runs | Status | Estimated GPU time |
|---|---|---|---|
| 1 | RoBERTa: reply only vs parent+reply, 5 seeds each | ✅ done, [results](results/phase1_roberta.md) | **41 min (measured)** |
| 1b | Learning-rate tuning (selected on validation weighted F1) | ✅ done, [results](results/phase1b_tuning_roberta.md): RoBERTa lr 1e-5 | **~70 min (measured)** |
| 2 | DeBERTa-v3-base, same 10 runs | ✅ done, [results](results/phase2_deberta.md): not better than RoBERTa | **~70 min (measured)** |
| 3a | LLM explanations + stance labels for every parent→reply pair | ✅ done, [results](results/phase3a_llm.md): 99.9% parsed | **40 min (measured)** |
| 3–4 | Ablation: base / +LLM / +stance / +LLM+stance × RoBERTa + DeBERTa, 5 seeds | ✅ done, [results](results/phase3_ablation.md): +LLM = +3.1 F1 (RoBERTa) | **~5 h** |
| 4b | LLM-only baselines (zero/few-shot) + significance tests + error analysis | ✅ done, [results](results/phase4b_significance.md) | **~30 min** |
| 4c | Few-shot robustness + hybrid (encoder + few-shot LLM label) | ✅ done, [results](results/phase4c_hybrid.md): hybrid 62.66 (+3.81) | **~2.5–3 h** |
| 5 | Generalisation to CAD (second Reddit dataset): LLM outputs, LLM baselines, hybrid ablation | ✅ done, [results](results/phase5_cad.md): +LLM +1.9, hybrid +2.2 | **~2.5–3 h** |
| 5b | CAD: class-weighted loss for counter-speech + context-dependent analysis | ✅ done, [results](results/phase5_cad.md): explanation +4.3 on context-dependent pairs | **~1 h** |
| | **Total** | | **≈ 17–27 h**, about 2–3 weeks of quota |

Check how much quota you have left by clicking your profile picture → **Settings → Quotas**.

---

## Checklist for every phase (2 min)

1. **Get the notebook:** download `kaggle/phaseN_*.ipynb` from GitHub. Then on Kaggle, go to **Create → New Notebook → File → Import Notebook**.
2. **Rename it** to `phaseN-...` (for example `phase2-deberta`).
3. **Session options:** set Accelerator to **GPU T4 x2** and switch **Internet on**.
4. **Attach earlier phases:** **+ Add Input → Your Work → Notebooks**, then add every earlier phase notebook.
   Their results are found automatically under `/kaggle/input/*/outputs` and are not retrained.
5. **Quick test (≈ 2 min):** run the cells up to and including "Reusing results from:" with Shift+Enter.
   Check that the GPU shows `Tesla T4` and that the list shows your earlier notebooks.
6. **Start the real run:** **Save Version → Save & Run All (Commit) → Save**. You can then close the browser.
7. **Monitor:** go to Profile → Code → the notebook → the running version → **Logs**.
8. **Results:** once the version shows **Complete**, open the **Output** tab and look at `outputs/summary.md`.

If a session stops (12 h limit or an error), simply run **Save & Run All** again. Only runs without a `results.json` train again.

---

## Phase 1: reproduce the baselines (⏱ 41 min measured: about 2.2 min per reply-only run and 5.2 min per parent+reply run)

**Notebook:** `kaggle/phase1_baselines.ipynb`. **Attach:** nothing.

| Step | Time |
|---|---|
| Checklist steps 1–5 | ~5 min |
| Clone dataset + load model | ~1–2 min |
| 5 × reply-only RoBERTa runs | ~15–30 min |
| 5 × parent+reply RoBERTa runs | ~20–35 min (longer inputs) |
| Summary table | seconds |

**What to check in `summary.md`:**
- `roberta-base_context_target` macro-F1 should be close to the paper's RoBERTa-with-context score (±1–2 points).
- `roberta-base_target` should be **lower**. That shows context helps.
- Compare per-class F1 (`f1_hate`, `f1_neutral`, `f1_counter`) with the paper to confirm the label order.
- Note down `train_min` so the remaining estimates can be rescaled.

➡ Send the `summary.md` table before starting Phase 2.

## Phase 1b: learning-rate tuning (⏱ about 1–1.25 h)

This gives the parent+reply baseline a fair chance to reach the paper's 0.61 weighted F1. Choices are made on the
**validation** set only, and the test set is just reported.

**Notebook:** import `kaggle/phase1_baselines.ipynb` again as a new notebook named `phase1b-tuning`. **Attach:** nothing. **Keep this notebook**; the ablation reuses its runs as the tuned base model.

1. Do checklist steps 1–5.
2. In the cell `# Phase 1: RoBERTa…`, put `#` in front of `!bash run_baselines.sh roberta-base`. The default-setting runs
   aren't needed again; their numbers are saved in `results/phase1_roberta.md`.
3. In the cell `# Phase 1b (optional)`, remove the `# ` in front of the two lines starting with `!test` and `!python tune.py`.
   The `!test` line downloads the dataset.
4. Save & Run All.

| Step | Time (based on Phase 1 timings) |
|---|---|
| Search, reply only: 3 learning rates × 2 seeds × 2.2 min | ~13 min |
| Search, parent+reply: 3 × 2 × 5.2 min | ~31 min |
| Final: best learning rate, 3 more seeds for each setting | ~22 min |

**Result:** `outputs/tuning_roberta-base_weighted_f1.md` shows the validation score of each learning rate and the final test
scores. The new runs have their own folders (for example `..._lr3e-05_selweighted_f1_s13`), so the Phase 1 results are kept.

For DeBERTa later, use the same command with `--model microsoft/deberta-v3-base` (about 2–2.5 h).

## Phase 2: stronger encoder, DeBERTa-v3 (⏱ 1–2 h)

**Notebook:** import `kaggle/phase1_baselines.ipynb` again as a new notebook named `phase2-deberta`. **Attach:** nothing.

1. Do checklist steps 1–5. Put `#` in front of `!bash run_baselines.sh roberta-base` so RoBERTa is not
   retrained here (its results live in `phase1b-tuning`).
2. In the cell `# Phase 2 (optional)`, remove the `#` in front of `!bash run_baselines.sh microsoft/deberta-v3-base`.
3. Save & Run All.

| Step | Time |
|---|---|
| RoBERTa runs (copied from Phase 1, not retrained) | < 1 min |
| 10 × DeBERTa-v3-base runs | ~1–2 h |

**Check:** DeBERTa parent+reply should beat RoBERTa parent+reply. This becomes the **strong baseline** that Phase 3 must beat.
If you see `nan` loss with DeBERTa, tell me. The fix is to turn off fp16 for that model.

## Phase 3a: LLM explanations and stance labels (⏱ about 2–4 h, run once)

**Notebook:** `kaggle/phase3a_llm.ipynb`, named `phase3a-llm`. **Attach:** nothing. This notebook uses **both** T4 GPUs.

Qwen2.5-7B-Instruct reads each of the 4,751 gold parent→reply pairs. For each pair it writes the reply's **stance** toward the
parent (support / oppose / neutral) and a 1–2 sentence **explanation** of how the reply relates to the parent.
It never sees the hate/counter/neutral label and is told not to judge hatefulness, so its outputs can be used on the test set.

1. Do checklist steps 1–3.
2. **Smoke test:** run cells 1–4 interactively (~5–10 min, mostly downloading the 15 GB model). In the 3 printed lines, most should
   have `"parse_ok": true` with a sensible stance and explanation.
3. Save & Run All. The log prints `… pairs/s | ~N min left`, which gives the real time after the first batches.
4. **If the session stops:** open the notebook again, use *Add Input → Your Work* to attach its own last version, and Save & Run All.
   It continues from the saved file.
5. Check the last cell. The parse rate should be high (> 90%), and `counter` replies should lean toward `oppose`.

| Step | Time |
|---|---|
| Model download + loading | ~5–10 min |
| 4,751 pairs (greedy decoding, ≤ 120 new tokens) | ~1.5–3.5 h (estimate; the log shows the real speed) |

If it is too slow, add `--model Qwen/Qwen2.5-3B-Instruct` to the generate command (roughly 2× faster, slightly weaker explanations).

## Phase 3–4: ablation, base / +LLM / +stance / +LLM+stance (⏱ about 2 h per RoBERTa, about 4 h per DeBERTa)

**Notebook:** `kaggle/phase3_ablation.ipynb`, named `phase3-ablation`.
**Attach:** `phase3a-llm` (required), plus `phase1b-tuning` and `phase2-deberta` so finished runs are reused.

| Variant | Model input | Training loss |
|---|---|---|
| base | parent + reply | hate/neutral/counter |
| llm | parent + reply + LLM explanation | hate/neutral/counter |
| stance | parent + reply | hate/neutral/counter + 0.5 × stance (extra head) |
| llm_stance | parent + reply + LLM explanation | both |

With stance weight 0 the stance model is exactly the base model, so any difference comes from the stance signal.

1. Do checklist steps 1–5. The cell must print `LLM file: … 4751 lines`.
2. **Smoke test:** run the smoke-test cell (~3–5 min). It trains all four variants on 64 pairs for 1 epoch and prints a small table.
   The numbers mean nothing; it only has to finish without errors.
3. In the last cell, check `MODELS`: RoBERTa uses `roberta-base=1e-5` (chosen in Phase 1b); set DeBERTa's learning rate after Phase 2.
4. Save & Run All. Seeds run in the outer loop, so if the session stops after 12 h every variant still has some seeds,
   and a rerun with this notebook's last version attached finishes the rest.

| Model | Per seed (4 variants) | 5 seeds |
|---|---|---|
| RoBERTa-base | ~25 min (base may be cached from Phase 1b) | ~1.7–2 h |
| DeBERTa-v3-base | ~50 min | ~3.5–4 h |

**Result:** `outputs/ablation_weighted_f1.md` gives weighted/macro F1 (mean ± std over seeds), the change against base, and
per-class F1 for each model × variant.
If DeBERTa shows `nan` loss, tell me; the fix is to turn off fp16 for that model.
To try other stance weights later, add `--stance_weight 0.3` or `1.0`. Each weight gets its own run folders.

## Phase 4b: LLM-only baselines, significance tests, error analysis (⏱ about 30 min)

**Notebook:** `kaggle/phase4b_eval.ipynb`, named `phase4b-eval`. **Attach:** `phase3-ablation` (required) and `phase3a-llm`.
Uses **both** T4 GPUs (the LLM); the significance tests run on the CPU.

1. Do checklist steps 1–5. The cell must print `Ablation results from: [...]` with the phase3-ablation outputs.
2. **Smoke test:** run the smoke-test cell (~5–10 min, mostly the model download). Most of the 5 printed lines should have
   `"parse_ok": true` and a label.
3. Save & Run All.

| Step | Time |
|---|---|
| Model download + loading (twice, once per baseline) | ~10 min |
| Zero-shot on 713 test pairs | ~3–5 min |
| Few-shot (2 examples per class) on 713 test pairs | ~5–10 min |
| Significance tests + error analysis (CPU) | ~1–2 min |

**Result:** `outputs/significance_weighted_f1.md` contains:
- per model × variant: Δ vs base, seeds better, paired t-test p (+ Holm-corrected) and a paired bootstrap 95% CI and p;
- the LLM-only baselines (weighted/macro F1) compared with each encoder's +LLM model;
- error analysis: per gold class, how many replies the explanation fixes or breaks, confusion before/after, and examples.

## Phase 4c: few-shot robustness + hybrid model (⏱ about 2.5–3 h)

**Notebook:** `kaggle/phase4c_hybrid.ipynb`, named `phase4c-hybrid`.
**Attach:** `phase3-ablation`, `phase3a-llm` and `phase4b-eval` (all three). Uses **both** GPUs for the LLM, one for training.

Two questions from Phase 4b: is the 2-shot LLM's 61.27 typical, or a lucky draw? And does combining the fine-tuned encoder
with the few-shot LLM beat both? The hybrid adds the LLM's own predicted label to the input
(`parent </s></s> reply </s> explanation </s> LLM label: hate`), and the encoder learns when to trust it.

1. Do checklist steps 1–5. The cell must list the attached outputs, the LLM file, and the 2-shot test labels to reuse.
2. **Smoke test:** run the smoke-test cell (~5–10 min). The 3 printed lines should have `"parse_ok": true`.
3. Save & Run All.

| Step | Time (estimate) |
|---|---|
| Few-shot robustness: 2-shot × 3 more example sets, 4-shot × 3 example sets (713 test pairs each) | ~45–60 min |
| 2-shot labels for 4,038 train/val pairs (test reused) | ~30–45 min |
| Hybrid ablation, RoBERTa: +label and +LLM+label × 5 seeds (base and +LLM reused) | ~1 h |
| Significance report (CPU) | ~2 min |

**Result:** `outputs/significance_weighted_f1.md` now also has:
- the LLM-only baselines as mean ± std over example sets, with every draw listed;
- the hybrid variants (`label`, `llm_label`) against base;
- every fine-tuned variant against the LLM-only baselines (paired bootstrap, LLM score averaged over example sets).
- **ensembles**: each variant's 5 seeds combined (mean softmax) against a majority vote of the LLM's example sets.

## Phase 5: generalisation to CAD (⏱ about 4–7 h, may need two sessions)

**Notebook:** `kaggle/phase5_cad.ipynb`, named `phase5-cad`. **Attach:** nothing the first time.

CAD (Contextual Abuse Dataset, Vidgen et al., NAACL 2021, CC-BY 4.0) is a second Reddit dataset annotated in context.
`prepare_cad.py` downloads it from Zenodo and builds parent→reply pairs with CAD's own train/dev/test split:
identity/affiliation/person-directed abuse → **hate**, CounterSpeech → **counter**, Neutral and non-derogatory Slur
→ **neutral** (abuse wins when an entry has several labels). All hate and counter pairs are kept, and neutral pairs are
sampled to the same number (`--neutral_ratio 1`). Each pair records whether CAD says its label needs the previous content.

1. Do checklist steps 1–3 (attach nothing).
2. Run the setup cells, then **cell 1 (CAD pairs)** on its own. It prints a table of pairs per split and label.
   **Check it before the long run**, or paste it to me. Above ~15,000 pairs in total, lower `--neutral_ratio` or ask for a cap.
3. Save & Run All.
4. **If the session stops (12 h):** attach this notebook's last version and run again. The pairs, LLM outputs, labels and
   training runs are all reused.

Time scales with the number of pairs (N, all splits) and training pairs (N_train):

| Step | Time |
|---|---|
| Download + pairs | ~5 min |
| LLM explanations (2.2 pairs/s measured in Phase 3a) | N / 2.2 s, e.g. 10,000 pairs ≈ 75 min |
| LLM zero-shot (test) + 2-shot labels (all splits) | ~N / 1.5 s, e.g. 10,000 pairs ≈ 2 h |
| RoBERTa: 4 variants × 3 seeds | 12 × ~5 min × N_train / 3,325 |
| Significance (CPU) | ~2 min |

**Result:** `outputs/significance_weighted_f1.md` has the same tables as Phase 4c, for CAD (models marked `[cad]`).

## Phase 5b: CAD with class-weighted loss + context-dependent analysis (⏱ about 1 h)

**Notebook:** `kaggle/phase5b_cad_extra.ipynb`, named `phase5b-cad`. **Attach:** `phase5-cad`.

On CAD no model predicts counter-speech (74 of 2,934 training pairs). `--class_weights balanced` weights the loss by inverse
class frequency (hate 0.70, neutral 0.67, counter 13.2 on CAD; `sqrt` is a milder 0.84 / 0.82 / 3.64). This notebook trains
base, +LLM and +LLM+label with these weights (3 seeds; no LLM work is repeated) and reruns the significance report, which now
also compares every variant with base on the **context-dependent** test pairs (CAD's annotation: the label needs the parent) and on the rest.

1. Do checklist steps 1–5; the inputs cell must find the CAD pairs, the LLM file and the labels.
2. Save & Run All.
3. Paste `outputs/ablation_weighted_f1.md` (per-class F1, especially counter) and `outputs/significance_weighted_f1.md`.

| Step | Time |
|---|---|
| 9 class-weighted training runs (3 variants × 3 seeds) | ~45–60 min |
| Significance report (CPU) | ~2 min |

## Phase 6: 4-shot prompting + hybrid with 4-shot labels (⏱ about 6–7 h; may need two sessions)

**Notebook:** `kaggle/phase6_4shot.ipynb`, named `phase6-4shot`.
**Attach:** `phase3-ablation`, `phase3a-llm`, `phase4b-eval`, `phase4c-hybrid`, `phase5-cad` and `phase5b-cad` (all six).

Question: with more examples in the prompt, does the LLM alone beat the fine-tuned model? 4-shot = 4 examples per class
(12 in the prompt; the 2-shot prompt's 6 examples plus 6 more). The notebook runs 4-shot with 3 example sets on both
datasets (and 2 more 2-shot sets on CAD, which had only one), labels train/val with 4-shot example set 0, and retrains
the hybrid with those labels (`--llm_label_name 4shot`, so the 2-shot hybrid runs stay cached separately).
Base and +explanation runs are reused; on CAD the hybrid is class-weighted, as in Phase 5b.

1. Do checklist steps 1–5. The inputs cell must print Yu and CAD run folders and both LLM files.
2. **Smoke test** (~5–10 min): the 3 printed lines should have `"parse_ok": true`.
3. Save & Run All. If it stops at the 12 h limit, attach this notebook's last version as a 7th input and run again.
4. Paste the output of the last cell (the summary tables), plus `outputs/significance_weighted_f1.md` and
   `outputs_cad/significance_weighted_f1.md`.

| Step | Time |
|---|---|
| Yu: 4-shot × 3 example sets (test) + 4-shot labels for train/val | ~1.5–2 h |
| Yu: hybrid with 4-shot labels (+label, +explanation+label, 5 seeds) | ~1 h |
| CAD: 4-shot × 3 + 2-shot × 2 example sets (test) + 4-shot labels for train/val | ~2.5 h |
| CAD: class-weighted hybrid with 4-shot labels (3 seeds) | ~45 min |
| Significance reports + summary (CPU) | ~5 min |

Parts A (Yu) and B (CAD) are independent: to save GPU quota, run Part A first and look at the result.

## Phase 7: control experiments, relational vs generic explanation (⏱ about 4.5–5 h)

**Notebook:** `kaggle/phase7_controls.ipynb`, named `phase7-controls`.
**Attach:** `phase3-ablation`, `phase3a-llm` and `phase5-cad`.

Proves that the gain comes from explaining the **relation** to the parent, not from extra LLM text:
- **Experiment 1, generic explanation:** the same LLM explains the reply alone, without seeing the parent
  (`generate_llm.py --mode generic`), like earlier LLM-rationale work (HARE, SHIELD, TARGE).
- **Experiment 2, controls:** shuffled explanations (another pair's explanation; `--explanation_variant shuffled`),
  wrong-parent explanations (the reply explained against another pair's parent; `--mode wrong_parent`), and
  reply + explanation without the parent text (`reply_llm` variant).
Base and + explanation runs are reused. Expected if the claim holds: relational > generic ≈ shuffled ≈ wrong parent ≈ base, with the
relational advantage largest on CAD's context-dependent pairs.

1. Do checklist steps 1–5. The inputs cell must print the Yu and CAD run folders and both LLM files.
2. **Smoke test** (~5–10 min): the printed lines should show sensible explanations with `"parse_ok": true`.
3. Save & Run All. Part A (Yu) runs first; if the session stops, attach this notebook's last version and run again.
4. Paste the summary (last cell) and `outputs/significance_weighted_f1.md` and `outputs_cad/significance_weighted_f1.md`.

| Step | Time |
|---|---|
| Yu: generic + wrong-parent explanations (2 × 4,751 pairs) | ~1–1.25 h |
| Yu: 4 controls × 5 seeds | ~2 h |
| CAD: generic explanations (4,950 pairs) + 3 controls × 3 seeds | ~1.5 h |
| Significance reports + summary (CPU) | ~5 min |

## Phase 7b: relational vs controls, direct comparison (⏱ about 5 min, CPU only)

**Notebook:** `kaggle/phase7b_compare.ipynb`, named `phase7b-compare`. **Attach:** `phase7-controls` only.
**Accelerator: None** (no GPU quota used), Internet on.

Re-reads the saved Phase 7 predictions and tests the relational explanation directly against each control
(generic, wrong parent, shuffled, reply + explanation) on the same seeds, overall and on CAD's context-dependent pairs.
Save & Run All, then paste the two printed tables ("Relational explanation vs controls").

## Phase 8: relational vs generic, more seeds + reply-only + better tests (⏱ about 4–4.5 h)

**Notebook:** `kaggle/phase8_relation.ipynb`, named `phase8-relation`. **Accelerator:** GPU T4 x2, Internet on.
**Attach:** `phase3-ablation`, `phase3a-llm`, `phase5-cad`, `phase7-controls`.

Phase 7b showed relational > generic everywhere, but not significantly. This phase tries to settle it:
1. **10 seeds** on both datasets for base / + relational / + generic (Yu had 5, CAD 3).
2. **reply + generic explanation, no parent text** (new variant `reply_llm_generic`), compared with reply + relational:
   without the parent text, the context reaches RoBERTa only through the relational explanation.
3. `relation_tests.py` (CPU): per-dataset tests (bootstrap + t-test over 10 seeds), a CAD **interaction** test
   (is relational − generic larger on context-dependent pairs?) and one test **pooled** over Yu and CAD.

No new LLM generation. Yu trains on GPU 0 and CAD on GPU 1 in parallel; the training cell prints progress every 5 min.

1. Do checklist steps 1–5. The inputs cell must print four LLM files (Yu, CAD, Yu generic, CAD generic).
2. **Smoke test** (~3 min) must finish without errors.
3. Save & Run All. If the session stops, attach this notebook's last version and run again (finished runs are reused).
4. Paste the output of `relation_tests.py` and of the two summary tables.

| Step | Time |
|---|---|
| Yu (GPU 0): 30 runs | ~3 h |
| CAD (GPU 1, parallel): 38 runs | ~4 h |
| Tests + summary (CPU) | ~10 min |

## Phase 9: other LLMs write the explanations (⏱ about 5 h per LLM, two runs)

**Notebook:** `kaggle/phase9_second_llm.ipynb`, named `phase9-second-llm`. **Accelerator:** GPU T4 x2, Internet on.
**Attach:** `phase5-cad`, `phase8-relation` (run 2 also: this notebook's last version).

Two more LLMs from other organisations write relational and generic explanations for Yu and CAD:
OLMo-2-7B-Instruct (Allen Institute for AI) and Phi-3.5-mini-instruct (Microsoft). Both are open without a licence click
or token. RoBERTa is trained on reply + explanation (10 seeds, both variants). `relation_tests.py --explainer <llm>` and
`compare_runs.py` then test each LLM vs RoBERTa only, vs Qwen, and relational vs generic; the last cell puts all LLMs
side by side. (Llama / Mistral also work with an approved licence and an `HF_TOKEN` secret.)

1. Run 1: `WHICH = "olmo"` in the inputs cell; Save & Run All. The smoke test should print sensible explanations and
   "parsed OK: 3 of 3" (or close).
2. Run 2: set `WHICH = "phi"`, attach this notebook's last version, Save & Run All.
3. If a session stops, attach this notebook's last version and run again (finished work is reused).
4. After each run, paste the outputs of the last two cells.

## Phase 10: fine-tuned LLM baseline, Qwen2.5-7B with QLoRA (⏱ about 5–6 h)

**Notebook:** `kaggle/phase10_lora.ipynb`, named `phase10-lora`. **Accelerator:** GPU T4 x2, Internet on.
**Attach:** `phase3a-llm`, `phase5-cad`, `phase6-4shot`, `phase8-relation`.

`lora_classify.py` trains Qwen2.5-7B-Instruct itself as a 3-class classifier (4-bit, LoRA r = 16, 2 epochs, 3 seeds) on
parent + reply, and on reply + Qwen explanation. `compare_runs.py` compares it with RoBERTa only, our main model and the
prompted LLM (2-shot / 4-shot), with training time per run.

1. Do checklist steps 1–5. The pip cell installs `peft` and `bitsandbytes`.
2. **Smoke test** (~10 min, mostly the model download) must end with a "test weighted F1" line.
3. Save & Run All. Parent + reply runs come first, so a stopped session still has the main baseline; attach this
   notebook's last version and run again to finish.
4. Paste the outputs of the last cell.

## Phase 12a: HASOC password check and ICHCL (Hinglish) pairs (⏱ about 1 min, CPU)

**Notebook:** `kaggle/phase12a_ichcl_check.ipynb`, named `phase12a-ichcl`. **Accelerator:** None, Internet on.
**Secret:** `HASOC_PASSWORD` = the HASOC 2021 ICHCL password (never in the notebook, chat or GitHub).

`prepare_ichcl.py --download` fetches the official encrypted ICHCL 2021 training zip, opens it with the password and
writes parent → reply pairs (comment → post, reply → post + comment; HOF → hate, NONE → neutral), split by conversation
into train / val / test (about 70 / 15 / 15; the official test labels are not public). Look for `PASSWORD OK`.


## Phase 12: Hinglish conversations, ICHCL (⏱ about 3–3.5 h)

**Notebook:** `kaggle/phase12_ichcl.ipynb`, named `phase12-ichcl`. **Accelerator:** GPU T4 x2, Internet on.
**Attach:** `phase12a-ichcl` (the prepared pairs; no password needed here). Without it, run the notebook interactively: a hidden box asks for the HASOC password and the pairs are prepared in the notebook itself.

Qwen2.5-7B writes relational and generic explanations in English (`generate_llm.py --domain twitter_hinglish`) and labels
the test pairs alone (`llm_classify.py --dataset ichcl`, 0-shot and 2-shot × 3 sets). MuRIL (`google/muril-base-cased`,
lr 2e-5) is trained on 5 inputs × 10 seeds: parent + reply, reply only, reply + explanation, reply + generic explanation,
parent + reply + explanation. `compare_runs.py --subset_field level` tests all pairs and comment / reply levels.

1. The smoke test (~10 min) prints 3 Hinglish explanations and "parsed OK"; check they read sensibly.
2. Save & Run All. If the session stops, attach this notebook's last version and run again.
3. Paste the output of the last cell.

## Phase 13: explanation quality and label leakage (⏱ about 3.5–4 h, then 1–2 h of your own rating)

**Notebook:** `kaggle/phase13_explanations.ipynb`, named `phase13-explanations`. **Accelerator:** GPU T4 x2, Internet on.
**Attach:** `phase3a-llm`, `phase5-cad`, `phase7-controls`, `phase8-relation`, `phase12-ichcl` (a dataset whose inputs are
missing is skipped; the third cell says which).

1. **LLM judge** (`judge_llm.py`): OLMo-2-7B rates every test explanation by Qwen (relational and generic, all three
   datasets): accurate yes / partly / no, and whether it describes the reply's relation to the parent.
2. **Leakage controls** (10 seeds each, `ablation.py`): `expl_only` (the classifier sees the explanation alone,
   `baseline.py --input explanation`) and reply + masked explanation (`--explanation_variant masked`: words naming a
   class, `label_words.py`, removed).
3. **Analysis** (`explain_check.py`, CPU): label words per gold class and a words-only rule, parent words, the judge's
   ratings, the classifier's accuracy by rating; writes `human_check.csv` (60 explanations, 20 per dataset, blind).
4. Save & Run All; paste the output of the two Step 3 cells.
5. Later: download `human_check.csv`, rate it (you, and ideally a friend), save as `rater1.csv` / `rater2.csv`, upload as a
   Kaggle dataset, attach it and run the last cell (CPU): agreement with the judge and between raters (Cohen's kappa).

## Phase 14: final checks (⏱ about 1–1.5 h); the last experiment

**Notebook:** `kaggle/phase14_final_checks.ipynb`, named `phase14-final-checks`. **Accelerator:** GPU T4 x2, Internet on.
**Attach:** `phase3a-llm`, `phase5-cad`, `phase7-controls`, `phase8-relation`, `phase12-ichcl`, `phase13-explanations`.

1. **Judge sanity check** (`judge_llm.py`, kind `rel_shuf`): every test pair is shown the relational explanation of
   another pair (fixed derangement, `--shuffle_seed 0`); OLMo rates them with the Phase 13 prompt. Compared with its
   Phase 13 ratings of the real explanations: a useful judge rejects most shuffled ones.
2. **Yu et al. reply only, 10 seeds** in the main setting (RoBERTa-base, lr 1e-5, weighted F1 selection,
   `ablation.py --variants reply`), compared with parent + reply and reply + explanation (paired bootstrap).
3. Save & Run All; paste the output of the two Step 3 cells.

## Phase 15: tuned MuRIL and the hybrid vs the LLM alone, ICHCL and Yu et al. (⏱ about 6 h)

**Notebook:** `kaggle/phase15_hybrid.ipynb`, named `phase15-hybrid`. **Accelerator:** GPU T4 x2, Internet on.
**Attach:** `phase3a-llm`, `phase4c-hybrid`, `phase6-4shot`, `phase8-relation`, `phase12-ichcl`; optional: the Phase 9 OLMo run (if its explanations are not found, the OLMo hybrid is skipped).

Hybrid = the small model gets the reply, the LLM explanation and the LLM's own 2-shot label (`--use_llm_label`), so it
can follow the LLM where it is right and correct it where it is wrong.

1. Qwen 2-shot labels for ICHCL train + val (`llm_classify.py --splits train val test`, example set 0).
2. MuRIL learning-rate search on ICHCL (1e-5, 2e-5, 3e-5, 5e-5; 2 seeds; up to 20 epochs, `ablation.py --epochs 20`) for
   parent + reply, reply + relational and reply + generic explanation; Yu hybrids (10 seeds) in the same queue:
   parent + reply + expl. + label (`llm_label`), reply + expl. + label (`reply_llm_label`), reply + OLMo expl. + label.
3. The learning rate per input is chosen on mean validation weighted F1 (test not used).
4. Tuned MuRIL, 10 seeds per input; tuned ICHCL hybrids (reply + relational / generic expl. + label), 10 seeds.
5. Results: paired bootstrap (tuned vs untuned, vs the LLM alone), a 10-run ensemble vs the LLM, the per-seed table.
   Paste the Step 3 table and the output of the four Step 5 cells.

## Phase 16: future work 1 — Yu et al.'s extra data + our explanation; 10 LLM example sets on ICHCL (⏱ about 4.5–5 h)

✅ done, [results](results/phase16_future_work.md): hybrid + silver 65.94 (ensemble 67.52); ICHCL level with the LLM.

**Notebook:** `kaggle/phase16_future_work.ipynb`, named `phase16-future-work`. **Accelerator:** GPU T4 x2, Internet on.
**Attach:** `phase3a-llm`, `phase4c-hybrid`, `phase8-relation`, `phase12-ichcl`, `phase15-hybrid`; optional:
`phase9-second-llm-olmo` (without it the hybrid uses Qwen's explanation).

1. LLM pass over Yu et al.'s 2,094 silver pairs: Qwen explanation + stance, Qwen 2-shot label, OLMo explanation
   (`--splits silver_train silver_val`; gold pairs are copied from the attached files).
2. ICHCL: Qwen 2-shot labels on the test pairs with 7 more example sets (3–9), so 10 in total.
3. Yu et al., RoBERTa, 10 seeds each, gold + silver training data (`baseline.py --use_silver`): parent + reply, with and
   without stance pre-training (`--stance_pretrain_epochs 2`, the LLM's stance labels); reply + explanation, with and
   without it; the hybrid with both.
4. Results: paired bootstrap, per-seed table, ensembles; ICHCL hybrid vs all 10 LLM sets and their majority vote.
   Paste the output of the Step 4 cells.

## Phase 16b: future work 2 — fine-tuned LLM with all three inputs, and on ICHCL (⏱ about 8 h)

**Notebook:** `kaggle/phase16b_lora.ipynb`, named `phase16b-lora`. **Accelerator:** GPU T4 x2, Internet on.
**Attach:** `phase3a-llm`, `phase4c-hybrid`, `phase5-cad`, `phase5b-cad`, `phase12-ichcl`, (optional) `phase10-lora`,
`phase15-hybrid`.

QLoRA Qwen2.5-7B as in Phase 10 (3 seeds, 2 epochs). GPU 0: Yu et al. then CAD with reply + explanation + LLM label
(`lora_classify.py --use_llm_label`). GPU 1: ICHCL parent + reply, then reply + generic explanation + label
(`--dataset ichcl`). Paste the output of the two test cells.

**Human rating of the explanations** needs no GPU: use the blind sheet from `phase13-explanations` (Step 4 there).
