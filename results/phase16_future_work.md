# Phase 16 results: Yu et al.'s extra data with our explanation; ICHCL against 10 LLM example sets

Run on Kaggle (2 × Tesla T4). RoBERTa-base, lr 1e-5, best epoch on validation weighted F1, 10 seeds (13, 42, 87, 123,
2024, 7, 99, 256, 512, 777). Test = Yu et al. gold test set (713 pairs). p = paired bootstrap over test pairs (5,000
samples). Silver = Yu et al.'s 2,094 silver pairs, added to training only (validation and test stay gold).
Stance pre-training = 2 epochs predicting the reply's stance toward its parent (LLM stance labels, gold + silver training
pairs) before the hate task; our version of the paper's step (their stance corpus is not used).

## Yu et al.

| System | Silver | Stance pre-training | Weighted F1 (10 runs) | Macro F1 | Ensemble weighted F1 | Train min/run |
|---|---|---|---|---|---|---|
| Qwen alone, 2-shot (4 example sets) | – | – | 61.29 ± 0.63 | 56.73 | – | – |
| parent + reply | no | no | 58.60 ± 0.96 | 55.07 | 60.13 | 5.0 |
| parent + reply | yes | no | 61.62 ± 1.17 | 58.48 | 63.08 | 8.5 |
| parent + reply | yes | yes | 61.00 ± 0.69 | 57.87 | 63.30 | 8.0 |
| reply + explanation (main) | no | no | 61.85 ± 1.24 | 58.43 | 62.19 | 2.2 |
| reply + explanation | yes | no | 63.03 ± 1.09 | 60.22 | 65.76 | 3.8 |
| reply + explanation | yes | yes | 62.96 ± 1.22 | 59.77 | 65.40 | 3.5 |
| hybrid: reply + OLMo expl. + Qwen label (Phase 15) | no | no | 64.52 ± 0.89 | 61.35 | 65.97 | 2.5 |
| **hybrid: reply + OLMo expl. + Qwen label** | **yes** | **yes** | **65.94 ± 1.65** | **62.46** | **67.52** | 3.3 |
| Yu et al. best (paper: parent + reply + silver + their stance pre-training) | yes | yes (other corpus) | 63 ± 1 | – | – | – |

Paired bootstrap (Δ weighted F1, A − B):

| A | B | Δ [95% CI], p |
|---|---|---|
| parent + reply + silver | parent + reply | **+3.02** [+1.42, +4.67], p 0.0002 |
| + stance pre-training | parent + reply + silver | −0.62, p 0.26 |
| reply + expl. + silver | parent + reply + silver | +1.41 [−0.85, +3.66], p 0.21 |
| reply + expl. + silver + stance pre-tr. | parent + reply + silver + stance pre-tr. | +1.97 [−0.11, +3.97], p 0.067 |
| reply + expl. + silver | reply + expl. (main) | +1.18, p 0.11 (macro +1.79, p 0.022) |
| + stance pre-training | reply + expl. + silver | −0.07, p 0.91 |
| hybrid + silver + stance pre-tr. | hybrid (Phase 15) | **+1.42** [+0.20, +2.67], p 0.024 |
| hybrid + silver + stance pre-tr. | Qwen alone, 2-shot | **+4.65** [+1.85, +7.36], p 0.0012 |
| ensemble of the hybrid + silver + stance pre-tr. | Qwen alone, 2-shot (set 0) | **+6.26**, p < 0.0001 |

Per seed, hybrid + silver + stance pre-training: 66.48, 66.82, 64.67, 65.82, 67.72, 67.18, 66.44, 66.01, 61.56 (seed 777,
best epoch 1), 66.68. Best epochs 1–4 (the label is learned quickly, as in Phase 15).

## ICHCL: the Phase 15 hybrid against 10 LLM example sets

| System | Weighted F1 |
|---|---|
| Qwen alone, 2-shot, 10 example sets | 70.10 ± 1.60 (67.79 to 72.51) |
| Qwen alone, majority vote of the 10 sets | 71.53 |
| hybrid: reply + generic expl. + label (MuRIL, 10 runs) | 71.13 ± 0.99 |
| hybrid ensemble | 72.38 |

- Hybrid runs vs the 10 LLM sets: +1.04, Welch p 0.12 (with 3 sets in Phase 15: p 0.40); 9 of 10 runs above the LLM mean.
- Ensemble vs each LLM set: above in 9 of 10, significantly (p < 0.05) in 4.
- Ensemble vs the LLM's majority vote: +0.85, p 0.54.

## Findings

1. **Silver data helps the plain baseline a lot** (+3.02, p 0.0002): parent + reply reaches 61.62, close to the paper's 63 ±
   1 with silver + stance pre-training. Extra labelled pairs teach RoBERTa the label rules that the gold set alone teaches
   poorly.
2. **Our explanation still helps with silver data, but less** (+1.41, p 0.21; +1.97, p 0.067 with stance pre-training;
   was +3.25 without silver). Both supply part of the same thing: more examples make the raw parent text less
   misleading, so the explanation has less to fix. Reply + explanation + silver (63.03) equals the paper's best (63).
3. **Stance pre-training with LLM stance labels adds nothing** (−0.62 and −0.07), as the stance task in Phase 3 did:
   hate and counter replies both mostly oppose the parent, so stance does not separate them.
4. **New best result on Yu et al.: 65.94 (10-run mean), 67.52 (ensemble)**, our hybrid with the paper's extra data.
   That is +2.9 over the paper's best with the same kind of extra data, +1.42 over our Phase 15 hybrid (p 0.024) and
   +4.65 over the LLM alone (p 0.0012; ensemble +6.26, p < 0.0001). Since stance pre-training adds nothing elsewhere,
   the gain comes from the silver data (not tested separately for the hybrid).
5. **ICHCL: our system is level with or slightly above the LLM, not significantly.** With 10 example sets the LLM's
   spread is clear (67.79 to 72.51); the hybrid is above its mean in 9 of 10 runs (+1.04, p 0.12) and the ensemble
   beats 9 of 10 sets (4 significantly), but not the LLM's majority vote (+0.85, p 0.54). On a binary task with a small
   training set the LLM is already strong; the claim for ICHCL stays "matches the LLM, at 1/56 of the size".
