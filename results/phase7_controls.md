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

## Still needed
- **Direct relational-vs-control tests** (paired bootstrap on the same seeds, overall and on context-dependent pairs): the tables
  above compare each variant with base only. `kaggle/phase7b_compare.ipynb` (CPU, ~5 min) adds them from the saved predictions.
- The relational-vs-generic gap (+0.4 to +0.8 overall) is small relative to the test-set noise (±3.5 points 95% CI on Yu), so it
  may not reach significance overall; the context-dependent subset (+1.7) is the stronger test. More seeds or a larger test set
  would tighten it.
