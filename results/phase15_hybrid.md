# Phase 15 results: hybrid vs the LLM alone, and tuned MuRIL (Yu et al. and ICHCL)

Hybrid = the small model gets the reply, an LLM explanation and the LLM's own 2-shot label (`--use_llm_label`).
10 seeds per system (13, 42, 87, 123, 2024, 7, 99, 256, 512, 777). Weighted F1 on the test set.
"Bootstrap" = paired bootstrap over test pairs (ensembles, from the notebook). "t-test" = paired over the same seeds,
or Welch against the LLM's example sets (computed from the per-seed values below).

## Step 3: MuRIL learning rate on ICHCL (validation only)

Mean validation weighted F1 over seeds 13 and 42 (up to 20 epochs):

| input | lr 1e-05 | lr 2e-05 | lr 3e-05 | lr 5e-05 | chosen |
|---|---|---|---|---|---|
| parent + reply | 71.96 | 71.70 | 70.53 | 68.70 | **1e-05** |
| reply + relational expl. | 70.56 | 71.87 | 71.31 | 70.47 | **2e-05** |
| reply + generic expl. | 71.50 | 70.90 | 71.01 | 68.21 | **1e-05** |

## Yu et al. (713 test pairs)

| system | runs | weighted F1 | macro F1 | ensemble of 10 (weighted / macro) | ensemble vs LLM 2-shot (bootstrap) |
|---|---|---|---|---|---|
| Qwen alone, 2-shot | 4 | 61.29 ± 0.63 | 56.73 | – | – |
| Qwen alone, 4-shot | 3 | 60.72 ± 0.63 | 55.82 | – | – |
| reply + explanation (main) | 10 | 61.85 ± 1.24 | 58.43 | 62.19 / 58.51 | +0.92, p 0.65 |
| reply + OLMo explanation | 10 | 63.36 ± 0.85 | 59.99 | 63.81 / 60.24 | +2.55, p 0.22 |
| hybrid: parent + reply + expl. + label | 10 | 62.45 ± 0.91 | 58.88 | 63.12 / 59.66 | +1.86, p 0.29 |
| hybrid: reply + expl. + label | 10 | 62.78 ± 1.41 | 59.31 | 64.44 / 61.23 | +3.18, p 0.044 |
| **hybrid: reply + OLMo expl. + label** | 10 | **64.52 ± 0.89** | **61.35** | **65.97 / 62.91** | **+4.71, p 0.0052** |

Seed-level tests:
- hybrid reply + OLMo expl. + label vs Qwen 2-shot: +3.23, all 10 runs above the LLM mean, Welch p 0.0001
  (vs 4-shot +3.80, p 0.0005).
- hybrid reply + OLMo expl. + label vs main: +2.67, better in 9/10 seeds, paired t-test p 0.0008.
- hybrid reply + expl. + label (Qwen) vs Qwen 2-shot: +1.49, Welch p 0.022; vs main +0.93, 7/10 seeds, p 0.092.

## ICHCL, Hinglish (766 test pairs)

| system | runs | weighted F1 | ensemble of 10 | ensemble vs LLM 2-shot set 0 (70.22, bootstrap) |
|---|---|---|---|---|
| Qwen alone, 2-shot (3 example sets) | 3 | 70.19 ± 1.52 | – | – |
| untuned: parent + reply (lr 2e-5, 10 epochs) | 10 | 67.15 ± 1.17 | – | – |
| untuned: reply + relational expl. | 10 | 68.71 ± 0.83 | – | – |
| untuned: reply + generic expl. (9 runs, 1 collapsed) | 9 | 70.10 ± 1.08 | – | – |
| tuned: parent + reply (1e-5, 20 epochs) | 10 | 66.62 ± 2.42 | 67.63 | −2.59, p 0.20 |
| tuned: reply + relational expl. (2e-5) | 10 | 68.82 ± 0.91 | 70.04 | −0.18, p 0.92 |
| tuned: reply + generic expl. (1e-5) | 10 | 69.10 ± 1.07 | 71.52 | +1.30, p 0.52 |
| hybrid: reply + relational expl. + label | 10 | 70.75 ± 1.93 | 71.36 | +1.14, p 0.37 |
| **hybrid: reply + generic expl. + label** | 10 | **71.13 ± 0.99** | **72.38** | **+2.16, p 0.067** |

Macro F1 equals weighted F1 within 0.05 on ICHCL (the classes are balanced).

Seed-level tests:
- Tuning: relational tuned vs untuned +0.11 (5/10 seeds, p 0.81); parent + reply −0.52 (4/10, p 0.56).
- hybrid generic vs tuned generic: +2.03, 9/10 seeds, p 0.0016. hybrid relational vs tuned relational: +1.93, 8/10, p 0.035.
- hybrid generic vs untuned main (relational): +2.42, 9/10 seeds, p 0.0005.
- hybrid generic vs Qwen 2-shot: +0.94, 9 of 10 runs above the LLM mean, Welch p 0.40 (only 3 LLM example sets).

## Per-seed values (test weighted F1, best epoch in brackets)

| seed | Yu hybrid p+r+e+label | Yu hybrid r+e+label | Yu hybrid r+OLMo e+label | ICHCL tuned p+r | ICHCL tuned r+rel | ICHCL tuned r+gen | ICHCL hybrid rel | ICHCL hybrid gen |
|---|---|---|---|---|---|---|---|---|
| 7 | 62.24 (6) | 60.37 (6) | 64.60 (3) | 67.23 (4) | 69.19 (6) | 68.56 (8) | 72.37 (1) | 72.03 (2) |
| 13 | 62.39 (7–10) | 62.01 (3) | 62.47 (2) | 68.71 (8) | 69.19 (3) | 70.17 (7) | 71.52 (4) | 71.80 (3) |
| 42 | 63.66 (7–10) | 62.41 (4) | 64.45 (4) | 67.79 (13) | 70.75 (9) | 70.51 (5) | 70.50 (1) | 71.28 (3) |
| 87 | 63.70 (5) | 60.67 (6) | 65.91 (5) | 63.31 (7) | 67.82 (7) | 68.49 (9) | 70.80 (1) | 70.50 (1) |
| 99 | 61.77 (3) | 62.59 (3) | 63.97 (4) | 71.90 (9) | 68.01 (8) | 69.19 (7) | 69.77 (4) | 71.80 (2) |
| 123 | 63.01 (3) | 64.16 (3) | 64.11 (6) | 66.62 (6) | 68.00 (6) | 69.04 (10) | 70.80 (1) | 70.50 (3) |
| 256 | 62.06 (5) | 62.87 (5) | 64.94 (3) | 63.40 (4) | 69.69 (3) | 69.40 (3) | 65.51 (3) | 68.88 (3) |
| 512 | 63.18 (7–10) | 64.68 (4) | 65.32 (4) | 65.19 (7) | 68.24 (3) | 66.84 (6) | 72.15 (1) | 70.55 (1) |
| 777 | 61.94 (5) | 64.17 (4) | 64.32 (4) | 66.59 (8) | 68.01 (6) | 70.48 (17–20) | 71.81 (1) | 71.59 (2) |
| 2024 | 60.56 (3) | 63.90 (3) | 65.13 (3) | 65.47 (9) | 69.32 (4) | 68.36 (6) | 72.31 (1) | 72.41 (4) |
| mean ± sd | 62.45 ± 0.91 | 62.78 ± 1.41 | 64.52 ± 0.89 | 66.62 ± 2.42 | 68.82 ± 0.91 | 69.10 ± 1.07 | 70.75 ± 1.93 | 71.13 ± 0.99 |
| validation mean | 61.42 | 62.45 | 61.42 | 70.55 | 71.33 | 71.43 | 72.44 | 72.65 |

## Findings

1. **On Yu et al. our best system is now clearly better than the LLM alone.** Reply + OLMo explanation + Qwen label
   reaches 64.52 ± 0.89 (all 10 runs above the LLM; +3.23, p 0.0001); its 10-run ensemble reaches 65.97 (+4.71 over the
   LLM on the same test pairs, bootstrap p 0.0052). This is above the paper's best (63 ± 1, which adds silver data and
   stance pre-training) and above our fine-tuned Qwen 7B (QLoRA, 64.92) with a 125M classifier.
   Why: the explanation gives the meaning, the LLM label gives a second opinion, and training learns the dataset's
   label boundaries that the prompted LLM does not know. OLMo writes the most useful explanations (Phase 9); a likely
   reason it gains most here is that an explanation from one LLM and a label from another are less likely to share
   the same mistake (not measured).
2. **The parent text adds nothing to the hybrid either** (62.45 with the parent vs 62.78 without), as in Phases 3 and 14.
3. **Tuning MuRIL did not help.** Learning rates differ by at most 1.5 points on validation, and the tuned models are
   no better on test (relational +0.11, generic 69.10 vs 70.10 untuned, parent + reply −0.52). Only 1 of 30 tuned runs
   used all 20 epochs, so "still improving at epoch 10" was seed noise in validation, not under-training. The
   untuned ICHCL results stand.
4. **On ICHCL the hybrid moves our system ahead of the LLM alone, but not significantly.** Reply + generic explanation +
   label: 71.13 ± 0.99 vs 70.19 (9 of 10 runs above the LLM mean, p 0.40); ensemble 72.38 vs 70.22 (+2.16, p 0.067).
   The label adds +2.03 over the same model without it (9/10 seeds, p 0.0016).
   Why only a small lead: ICHCL is binary with 3,985 training pairs, so the LLM is already strong; the hybrid's best
   epoch is 1 to 4 (mostly 1–3), which suggests it learns quickly to lean on the LLM label and then adds a small
   correction. Only 3 LLM example sets exist, so the seed-level test has little power.
5. **Generic is still at least as good as relational on Hinglish** (hybrid 71.13 vs 70.75; tuned 69.10 vs 68.82).
