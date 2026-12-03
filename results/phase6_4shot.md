# Phase 6 results: 4-shot prompting and the hybrid with 4-shot labels

Kaggle `phase6-4shot` (2 × T4, about 10 h). Question: with more examples in the prompt, does the LLM alone (Qwen2.5-7B-Instruct,
frozen) beat the fine-tuned model? 4-shot = 4 examples per class (12 in the prompt: the 2-shot prompt's 6 plus 6 more), 3 example
sets per dataset. The hybrid was retrained with 4-shot labels (`--llm_label_name 4shot`, example set 0). Base and + explanation runs
are reused. On CAD the 4-shot hybrid is class-weighted (as in Phase 5b), and 2-shot now has 3 example sets (previously 1).

## LLM alone: more examples do not help much

| dataset | 0-shot | 2-shot (mean ± std over sets) | 4-shot (mean ± std over 3 sets) | 4-shot per set |
|---|---|---|---|---|
| Yu et al., weighted / macro F1 | 57.23 / 53.90 | 61.29 ± 0.63 / 56.73 ± 0.78 (4 sets) | 60.72 ± 0.63 / 55.82 ± 0.95 | 61.1, 61.2, 59.8 |
| CAD, weighted / macro F1 | 57.46 / 43.47 | 64.56 ± 1.77 / 49.94 ± 1.28 (3 sets) | 65.13 ± 0.91 / 50.27 ± 1.01 | 64.9, 64.2, 66.3 |

On Yu et al., 4-shot is slightly **worse** than 2-shot (−0.6 weighted F1); on CAD it is slightly better (+0.6), within the spread
across example sets. Majority vote over example sets: Yu 2-shot 62.03, 4-shot 61.20; CAD 2-shot 64.79, 4-shot 65.76.

**Correction to earlier CAD numbers:** Phase 5 used one 2-shot example set (62.20), which turns out to be the weakest of three.
All comparisons with 2-shot on CAD below use the mean over the 3 sets.

## Fine-tuned + LLM vs the LLM alone (paired bootstrap; LLM score = mean over example sets)

| dataset | fine-tuned system | vs 2-shot: Δ weighted (p) / Δ macro (p) | vs 4-shot: Δ weighted (p) / Δ macro (p) |
|---|---|---|---|
| Yu | hybrid (2-shot labels), 62.66 | +1.37 (0.29) / +2.45 (0.093) | +1.94 (0.18) / **+3.36 (0.028)** |
| Yu | hybrid (4-shot labels), 62.12 | +0.82 (0.53) / +1.36 (0.36) | +1.39 (0.24) / +2.27 (0.076) |
| Yu | + explanation, 61.97 | +0.68 (0.69) / +1.72 (0.35) | +1.25 (0.48) / +2.63 (0.15) |
| CAD | + explanation (no class weights), 71.29 ens. | **+5.85 (0.0002)** / −1.13 (0.53) | **+5.28 (0.0002)** / −1.46 (0.38) |
| CAD | class-weighted hybrid (2-shot labels), 70.91 | **+6.36 (0.0002)** / **+3.11 (0.031)** | **+5.78 (0.0002)** / +2.78 (0.064) |
| CAD | class-weighted hybrid (4-shot labels), 71.53 | **+6.97 (0.0002)** / +2.50 (0.15) | **+6.40 (0.0002)** / +2.17 (0.18) |

Ensembles (mean softmax over seeds) vs majority vote of the LLM's example sets:

| dataset | fine-tuned ensemble | weighted / macro F1 | vs 4-shot vote: Δ weighted (p) / Δ macro (p) |
|---|---|---|---|
| Yu | hybrid (2-shot labels) | 63.96 / 60.53 | +2.76 (0.13) / **+4.15 (0.037)** |
| Yu | + LLM label (2-shot) | 64.16 / 60.40 | +2.96 (0.078) / **+4.02 (0.037)** |
| Yu | hybrid (4-shot labels) | 62.87 / 58.88 | +1.67 (0.25) / +2.50 (0.13) |
| CAD | class-weighted hybrid (2-shot labels) | 72.64 / 54.62 | **+6.89 (0.0002)** / +4.19 (0.053) |
| CAD | class-weighted hybrid (4-shot labels) | 71.80 / 54.28 | **+6.04 (0.0002)** / +3.84 (0.077) |

## Hybrid with 4-shot labels vs base (single runs, mean over seeds)

| dataset | variant | Δ weighted F1 vs base (bootstrap p) | Δ macro F1 (p) |
|---|---|---|---|
| Yu (5 seeds) | + label, 2-shot / 4-shot | +2.79 (0.040) / +2.82 (0.013) | +2.44 (0.10) / +2.84 (0.025) |
| Yu (5 seeds) | hybrid, 2-shot / 4-shot labels | +3.81 (0.004) / +3.26 (0.026) | +4.04 (0.006) / +2.96 (0.074) |
| CAD, class-weighted (3 seeds) | + label, 4-shot | +2.19 (0.006) | +0.74 (0.43) |
| CAD, class-weighted (3 seeds) | hybrid, 2-shot / 4-shot labels | +3.36 (0.0002) / **+3.98 (0.0002)** | +2.38 (0.067) / +1.77 (0.23) |

4-shot labels make little difference to the hybrid: slightly lower on Yu, slightly higher on CAD (single runs), lower as ensembles on both.

## Context-dependent CAD pairs (weighted F1)

| system | context-dependent (227) | other (855) |
|---|---|---|
| LLM 2-shot, 3 sets (mean; per set) | 54.40 (50.1, 53.5, 59.6) | 72.85 |
| LLM 4-shot, 3 sets (mean; per set) | 56.44 (55.0, 53.3, 61.0) | 73.01 |
| RoBERTa base → + explanation (no class weights) | 54.06 → **58.35** (+4.28, p 0.002) | 76.86 → 77.75 (+0.89, p 0.27) |
| class-weighted base → hybrid (4-shot labels) | 56.15 → **60.55** (+4.40, p 0.078) | 75.24 → 78.92 (+3.68, p 0.0008) |

Fine-tuned + explanation models stay above the LLM's average on context-dependent pairs, but the LLM varies a lot between example
sets there (50–61), and its best set is close to the fine-tuned models. **Correction:** the earlier "LLM 2-shot 50.05" was its
weakest set; use the 3-set mean (54.4).

## Conclusion
- **4-shot prompting does not make the LLM beat the fine-tuned model.** On Yu et al. it is no better than 2-shot (60.7 vs 61.3); on
  CAD it gains only 0.6. More examples give diminishing returns for a 7B model.
- **Yu:** the hybrid stays above every LLM-alone setting; against 4-shot the macro-F1 lead is significant (+3.4, p = 0.028; ensemble
  +4.2, p = 0.037); the weighted-F1 lead (+1.9) is not.
- **CAD:** every fine-tuned + LLM model beats 2-shot and 4-shot prompting by 5–7 weighted F1 (p ≤ 0.0004).
- Using 4-shot labels inside the hybrid changes little, so the 2-shot hybrid remains the main system on Yu; on CAD the class-weighted
  hybrid with 4-shot labels is the best single-run model (71.53 weighted F1, +3.98 over base).
