# Phase 9 results: three LLMs write the explanations (Qwen, OLMo, Phi)

Explanations by Qwen2.5-7B-Instruct (Alibaba, Phase 8), OLMo-2-1124-7B-Instruct (Allen Institute for AI) and
Phi-3.5-mini-instruct (Microsoft, 3.8B). RoBERTa-base on reply + explanation, 10 seeds each, same seeds.
p = paired bootstrap over test pairs (5,000 samples). Details for OLMo: `phase9_olmo.md`.

## Weighted F1 (macro F1)

| explanation by | Yu: relational | Yu: generic | CAD: relational | CAD: generic |
|---|---|---|---|---|
| none (RoBERTa only) | 58.60 (55.07) | | 67.99 (47.09) | |
| Qwen 7B | 61.85 (58.43) | 60.11 (56.47) | **70.91** (**49.80**) | 69.77 (48.72) |
| OLMo 7B | **63.36** (**59.99**) | 59.70 (56.00) | 70.39 (48.77) | 71.11 (49.69) |
| Phi 3.8B | 61.45 (57.34) | 60.70 (56.63) | 69.42 (48.35) | 69.73 (48.44) |

## 1. Relational explanation vs RoBERTa only

| LLM | Yu: Δ weighted, p | CAD: Δ weighted, p | CAD: Δ macro, p |
|---|---|---|---|
| Qwen | +3.25, p 0.018 | +2.92, p 0.0002 | +2.71, p 0.0002 |
| OLMo | +4.76, p 0.0008 | +2.40, p 0.0016 | +1.67, p 0.0016 |
| Phi | +2.85, p 0.019 | +1.43, p 0.055 | +1.26, p 0.023 |

All 6 gains are positive; 5 of 6 are significant on weighted F1 (Phi on CAD: p 0.055, significant on macro F1).

## 2. Relational vs generic explanation (same LLM)

| LLM | Yu: Δ, p (seeds better) | CAD: Δ, p (seeds better) | pooled Δ, p |
|---|---|---|---|
| Qwen | +1.74, bootstrap p 0.18, t-test p 0.021 | +1.14, p 0.14, t-test p 0.015 | +1.52 macro, p 0.045 |
| OLMo | +3.67, p 0.004 (10/10) | −0.72, p 0.38 (2/10) | +1.47, p 0.047 |
| Phi | +0.75, p 0.54 (6/10) | −0.31, p 0.67 (4/10) | +0.22, p 0.77 |

## 3. LLMs compared (relational)
- Yu: OLMo vs Qwen +1.52 (p 0.19); Phi vs Qwen −0.39 (p 0.71); Phi vs OLMo −1.91 (p 0.078; macro −2.65, p 0.026).
- CAD: OLMo vs Qwen −0.52 (p 0.49); Phi vs Qwen −1.49 (p 0.032); Phi vs OLMo −0.97 (p 0.16).

## What it means
1. **Main claim holds for all three LLMs:** an LLM explanation makes the small model better on both datasets, whichever
   LLM writes it (all 6 gains positive, 5 of 6 significant). It is not a property of one LLM.
2. **The two 7B LLMs are equally good; the smaller Phi (3.8B) is a little weaker** (significantly below Qwen on CAD).
   Better explainers give bigger gains.
3. **Relational vs generic is not consistent across LLMs.** It is clear for OLMo on Yu (+3.67, 10/10 seeds) and
   supported for Qwen (by seeds), but not for Phi, and not on CAD for OLMo or Phi. So the thesis should present
   "relational > generic" as a secondary, conditional finding: it appears with strong 7B explainers on Yu, where the
   label depends on the parent, and not where the label is mostly in the reply (CAD).
4. Generic explanations from every LLM also help (Yu 59.7–60.7, CAD 69.7–71.1 vs 58.6 / 68.0 without).
