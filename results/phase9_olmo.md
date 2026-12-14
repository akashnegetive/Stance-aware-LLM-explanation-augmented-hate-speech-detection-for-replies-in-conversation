# Phase 9 results (run 1): OLMo-2-7B-Instruct writes the explanations

Kaggle `phase9-olmo`. OLMo-2-1124-7B-Instruct (Allen Institute for AI) wrote relational and generic explanations for
both datasets (22 very long CAD pairs ran out of GPU memory once and were retried with shortened text). RoBERTa-base on
reply + explanation, 10 seeds; Qwen and RoBERTa-only rows are the Phase 8 runs (same seeds).
p = paired bootstrap over test pairs (5,000 samples); t-test = paired over seeds.

## Yu et al. (713 test pairs)

| system | runs | weighted F1 | macro F1 |
|---|---|---|---|
| RoBERTa only | 10 | 58.60 ± 0.96 | 55.07 ± 0.84 |
| Qwen generic | 10 | 60.11 ± 1.60 | 56.47 ± 1.70 |
| OLMo generic | 10 | 59.70 ± 1.07 | 56.00 ± 1.06 |
| Qwen relational | 10 | 61.85 ± 1.24 | 58.43 ± 1.59 |
| **OLMo relational** | 10 | **63.36 ± 0.85** | **59.99 ± 1.16** |

- OLMo relational vs RoBERTa only: +4.76 weighted (p 0.0008), +4.92 macro (p 0.0012).
- OLMo relational vs OLMo generic: +3.67 (p 0.0036), better in 10/10 seeds, t-test p < 0.0001.
- OLMo relational vs Qwen relational: +1.52 (p 0.19, n.s.).

## CAD (1,082 test pairs, 227 context-dependent)

| system | runs | weighted F1 | macro F1 |
|---|---|---|---|
| RoBERTa only | 10 | 67.99 ± 0.90 | 47.09 ± 0.64 |
| Qwen generic | 10 | 69.77 ± 0.73 | 48.72 ± 0.88 |
| OLMo relational | 10 | 70.39 ± 0.74 | 48.77 ± 0.52 |
| Qwen relational | 10 | 70.91 ± 1.13 | 49.80 ± 1.12 |
| OLMo generic | 10 | 71.11 ± 0.64 | 49.69 ± 1.12 |

- OLMo relational vs RoBERTa only: +2.40 (p 0.0016); context-dependent +1.43 (n.s.), other +2.62 (p 0.0016).
- OLMo relational vs OLMo generic: −0.72 (p 0.38, n.s.); relational better in only 2/10 seeds (t-test p 0.026 in
  favour of generic); context-dependent −2.10 (p 0.18).
- OLMo relational vs Qwen relational: −0.52 (p 0.49, n.s.).

## Pooled relational vs generic (OLMo, reply + explanation)
Yu +3.67, CAD −0.72 → pooled +1.47 weighted (p 0.047), +1.54 macro (p 0.036).

## What it means
1. **The method does not depend on one LLM.** Explanations from OLMo (a different organisation, fully open) improve
   RoBERTa on both datasets, as Qwen's do (Yu +4.76, CAD +2.40, both p < 0.002). OLMo and Qwen are not significantly
   different.
2. **OLMo gives the best Yu result so far** with a 125M classifier: 63.36 weighted / 59.99 macro, above Yu et al.'s
   best (63, with extra data) and SCBM (58.1 macro).
3. **Relational > generic holds clearly on Yu for both LLMs** (OLMo +3.67, 10/10 seeds).
4. **On CAD it does not hold for OLMo** (generic is slightly better, n.s.); for Qwen it was small (+1.14, n.s. by
   bootstrap, significant only by t-test). So on CAD the gain comes from having an LLM explanation at all, not from the
   relational wording. Likely reason: in our CAD version most labels can be read from the reply itself (abuse is in
   the reply), while Yu's hate/counter labels depend on the parent.
5. Pooled over both datasets, relational still beats generic for OLMo (p 0.047), as for Qwen.
