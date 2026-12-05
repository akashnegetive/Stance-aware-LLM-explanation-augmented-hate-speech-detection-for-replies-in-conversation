# Phase 7 results: control experiments (is it the relation that helps?)

Kaggle `phase7-controls`. RoBERTa-base (lr 1e-5), best epoch by validation weighted F1; Yu et al. 5 seeds, CAD 3 seeds
(no class weights, as in Phase 5). Same frozen LLM (Qwen2.5-7B-Instruct) for every explanation. Δ = variant − base (mean over seeds),
p = paired bootstrap over test pairs (5,000 samples).

| explanation given to RoBERTa | what it controls for |
|---|---|
| **relational** (main method) | LLM explains how the reply relates to its parent |
| generic | LLM sees only the reply and explains it (as in HARE / SHIELD / TARGE) |
| wrong parent | LLM explains the reply against another pair's parent |
| shuffled | each pair gets another pair's relational explanation (same style, wrong content) |
| reply + relational explanation, no parent text | does the explanation carry the parent's information by itself? |

## Yu et al. (713 test pairs)

| variant | weighted F1 | Δ vs base (p) | seeds better | macro F1 | Δ macro (p) |
|---|---|---|---|---|---|
| base (parent + reply) | 58.86 | – | – | 55.14 | – |
| + shuffled explanation | 59.41 | +0.55 (0.50) | 3/5 | 55.84 | +0.70 (0.43) |
| + wrong-parent explanation | 60.96 | +2.10 (0.089) | 5/5 | 57.21 | +2.07 (0.14) |
| + generic explanation | 61.19 | +2.33 (0.055) | 5/5 | 57.17 | +2.03 (0.13) |
| **+ relational explanation** | **61.98** | **+3.12 (0.005)** | 5/5 | **58.45** | **+3.31 (0.007)** |
| **reply + relational explanation (no parent text)** | **62.19** | **+3.33 (0.018)** | 5/5 | **58.95** | **+3.81 (0.017)** |

## CAD (1,082 test pairs, 227 context-dependent)

| variant | Δ weighted F1 vs base (p) | Δ macro (p) | context-dependent Δ (p) | other Δ (p) |
|---|---|---|---|---|
| + shuffled explanation | +0.26 (0.69) | +0.21 (0.65) | +1.72 (0.19) | −0.15 (0.84) |
| + generic explanation | +1.55 (0.048) | +1.54 (0.018) | +2.54 (0.078) | +1.26 (0.14) |
| **+ relational explanation** | **+1.91 (0.011)** | **+1.37 (0.006)** | **+4.28 (0.0008)** | +0.89 (0.28) |
| **reply + relational explanation (no parent text)** | **+2.55 (0.004)** | **+2.91 (0.0002)** | +2.64 (0.11) | **+2.32 (0.020)** |

CAD base weighted F1: 54.06 on context-dependent pairs, 76.86 on the rest.

## What the controls show
1. **The content matters, not extra text.** Shuffled explanations (same style and length, wrong pair) give almost nothing
   (+0.55 Yu, +0.26 CAD, not significant).
2. **The relational explanation is the only variant (with parent text) that is significant on both datasets**, and it is above the
   generic (reply-only) explanation everywhere: +0.79 weighted F1 on Yu, +0.36 on CAD, and **+1.74 on CAD's context-dependent
   pairs** (+4.28 vs +2.54), while on the other CAD pairs generic is slightly higher (+1.26 vs +0.89). The relation adds most
   exactly where the label depends on the parent.
3. **The correct conversation matters:** explaining the reply against a wrong parent drops to the generic level (60.96 vs 61.19 on
   Yu; relational 61.98).
4. **Most of the gain still comes from the LLM's reading of the reply itself:** generic explanations recover about 75% (Yu) to 80%
   (CAD) of the relational gain. The claim must be stated with this nuance: *LLM explanations help, and making them relational adds
   on top, mainly on context-dependent replies*.
5. **New finding: the relational explanation can replace the parent text.** Reply + relational explanation without the parent
   matches or beats parent + reply + explanation (Yu 62.19 vs 61.98; CAD +2.55 vs +1.91, macro +2.91 vs +1.37). The explanation is a
   compact, useful summary of the context, consistent with Phase 1 (raw parent text does not help RoBERTa). It also shortens the input.

## Direct comparison: relational vs each control (Kaggle `phase7b-compare`)

Δ = relational − control (mean over shared seeds), paired bootstrap over test pairs, 95% CI. Positive = relational better.

| dataset | control | subset (pairs) | Δ weighted F1 [95% CI], p | Δ macro F1 [95% CI], p |
|---|---|---|---|---|
| Yu | generic | all (713) | +0.79 [−1.67, +3.27], 0.55 | +1.28 [−1.45, +4.09], 0.38 |
| Yu | wrong parent | all (713) | +1.02 [−1.44, +3.48], 0.42 | +1.24 [−1.45, +3.95], 0.38 |
| Yu | **shuffled** | all (713) | **+2.57 [+0.24, +4.97], 0.033** | **+2.61 [+0.04, +5.27], 0.046** |
| Yu | reply + explanation | all (713) | −0.22 [−2.10, +1.67], 0.79 | −0.50 [−2.61, +1.63], 0.62 |
| CAD | generic | all (1,082) | +0.36 [−1.10, +1.83], 0.63 | −0.17 [−1.60, +1.11], 0.83 |
| CAD | generic | context-dependent (227) | +1.74 [−1.21, +4.71], 0.25 | +0.33 [−1.22, +1.76], 0.65 |
| CAD | generic | other (855) | −0.37 [−1.93, +1.21], 0.64 | −0.13 [−1.21, +0.95], 0.82 |
| CAD | **shuffled** | all (1,082) | **+1.65 [+0.13, +3.23], 0.035** | **+1.17 [+0.11, +2.26], 0.032** |
| CAD | shuffled | context-dependent (227) | +2.56 [−0.39, +5.56], 0.087 | +1.05 [−0.16, +2.26], 0.087 |
| CAD | shuffled | other (855) | +1.04 [−0.69, +2.75], 0.23 | +0.89 [−0.29, +2.06], 0.14 |
| CAD | reply + explanation | all (1,082) | −0.64 [−2.10, +0.82], 0.38 | **−1.54 [−3.09, −0.11], 0.036** |
| CAD | reply + explanation | context-dependent (227) | +1.65 [−0.99, +4.31], 0.22 | −0.70 [−2.53, +1.12], 0.51 |
| CAD | reply + explanation | other (855) | −1.43 [−2.94, +0.14], 0.076 | −0.88 [−1.94, +0.20], 0.12 |

(CAD relational weighted F1 here is the seed mean, 70.41; 71.29 elsewhere is the seed ensemble.)

### What the direct tests show
1. **Pair-specific content is significantly better than same-style wrong content** on both datasets (vs shuffled: Yu +2.57,
   p = 0.033; CAD +1.65, p = 0.035; macro also significant on both). This is the one control the method beats significantly.
2. **Relational vs generic is not significant** (Yu +0.79, p = 0.55; CAD +0.36, p = 0.63). The direction is consistent, and on
   CAD the gap is concentrated on context-dependent pairs (+1.74) with none on other pairs (−0.37), but the CI includes zero.
   The claim "relational is better than generic" can only be stated as a consistent trend, not as a significant result.
3. **Relational vs wrong parent is not significant** on Yu (+1.02, p = 0.42).
4. **Reply + relational explanation (no parent text) is at least as good as parent + reply + explanation**: Yu −0.22 (p = 0.79);
   CAD −0.64 weighted (p = 0.38) and significantly better in macro F1 (−1.54, p = 0.036). Only on CAD's context-dependent pairs is
   keeping the parent text slightly better (+1.65, n.s.).

### How to state the contribution (honest version)
- Supported: *LLM explanations improve a fine-tuned classifier significantly on both datasets (+3.1 Yu, +1.9 CAD), and the gain
  depends on the explanation describing the right pair (shuffled control, significant).*
- Supported: *A relational explanation can replace the parent text; reply + explanation is the most accurate fine-tuned
  input on both datasets (Yu 62.19, CAD +2.55, macro +2.91).*
- Trend only: *relational > generic, mainly on context-dependent replies* (CAD +1.74 there, −0.37 elsewhere; not significant).

## Still needed to make "relational > generic" significant
- More seeds (e.g. 10 on both datasets) for the llm / llm_generic / reply_llm variants; seed variance is part of the CI.
- A pooled test across Yu and CAD (and a third dataset) instead of two separate small tests.
- An interaction test on CAD: is (relational − generic) larger on context-dependent than on other pairs (+1.74 vs −0.37)?
- Possibly reply + generic explanation as a further control for finding 4.
