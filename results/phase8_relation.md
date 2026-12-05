# Phase 8 results: relational vs generic explanation with 10 seeds

Kaggle `phase8-relation`. RoBERTa-base (lr 1e-5), selected on validation weighted F1, **10 seeds on both datasets**, no class
weights. Generic = the same LLM explains the reply alone (no parent shown). Two input settings:
parent + reply + explanation, and reply + explanation without the parent text (new: reply + generic explanation).

Two kinds of test:
- **t-test over seeds**: is the difference reproducible across training runs (same test set)?
- **paired bootstrap over test pairs**: would it hold on a new sample of test pairs? This one is stricter.

## 1. Relational − generic, per dataset

| dataset | input | relational W | generic W | Δ weighted (bootstrap 95% CI, p) | seeds better | t-test p (W / macro) |
|---|---|---|---|---|---|---|
| Yu | parent + reply + expl. | 62.21 | 61.39 | +0.82 [−1.52, +3.26], 0.47 | 8/10 | **0.039 / 0.020** |
| Yu | reply + expl. | 61.85 | 60.11 | +1.74 [−0.79, +4.20], 0.18 | 9/10 | **0.021 / 0.025** |
| CAD | parent + reply + expl. | 70.63 | 69.32 | **+1.32 [+0.10, +2.58], 0.030** | **10/10** | **0.0015 / 0.022** |
| CAD | reply + expl. | 70.91 | 69.77 | +1.14 [−0.34, +2.63], 0.12 (macro 0.076) | 8/10 | **0.015 / 0.0024** |

Holm correction over the four weighted-F1 t-tests: all four stay below 0.05 (largest adjusted p = 0.046).

## 2. Each explanation vs base (10 seeds, bootstrap p)

| dataset | variant | Δ weighted F1 vs base (p) | Δ macro (p) |
|---|---|---|---|
| Yu | + relational | **+3.61 (0.0004)** | **+3.73 (0.0012)** |
| Yu | + generic | +2.79 (0.015) | +2.38 (0.060) |
| Yu | reply + relational | **+3.25 (0.011)** | **+3.36 (0.020)** |
| Yu | reply + generic | +1.51 (0.28, n.s.) | +1.40 (0.35, n.s.) |
| CAD | + relational | **+2.64 (0.0002)** | **+1.86 (0.0002)** |
| CAD | + generic | +1.33 (0.031) | +1.06 (0.016) |
| CAD | reply + relational | **+2.92 (0.0002)** | **+2.71 (0.0002)** |
| CAD | reply + generic | +1.78 (0.038) | +1.63 (0.012) |

With 10 seeds the generic explanation gives about half (CAD) to three quarters (Yu) of the relational gain. Without the parent text,
the generic explanation is not significant on Yu at all, while the relational one is.

## 3. CAD: context-dependent (227) vs other (855) pairs

| variant | Δ vs base, context-dependent (p) | Δ vs base, other (p) |
|---|---|---|
| + relational | **+2.87 (0.016)** | **+2.34 (0.0008)** |
| + generic | +0.40 (0.77) | +1.50 (0.028) |
| reply + relational | +1.91 (0.15) | **+3.00 (0.0002)** |
| reply + generic | +0.49 (0.78) | +1.93 (0.029) |

Relational − generic on context-dependent pairs: +2.47 (p 0.043–0.059 depending on bootstrap draw); on other pairs +0.83 (p 0.23).
Interaction test (is the gap larger on context-dependent pairs?): +1.63 [−1.28, +4.50], p 0.26, **not significant**.

## 4. Pooled over Yu and CAD (mean of the two Δs)

| input | Δ Yu | Δ CAD | pooled Δ weighted (p) | pooled Δ macro (p) |
|---|---|---|---|---|
| parent + reply + expl. | +0.82 | +1.32 | +1.07 [−0.23, +2.48], 0.12 | +1.07, 0.12 |
| reply + expl. | +1.74 | +1.14 | +1.44 [−0.05, +2.94], 0.056 | **+1.52 [+0.04, +3.02], 0.045** |

## What this shows
1. **Relational beats generic reproducibly:** better in 35 of 40 seed-level comparisons; significant by t-test over seeds in all
   four settings (also after Holm correction for weighted F1).
2. **On CAD it is significant by the stricter bootstrap too** (+1.32, p 0.030, 10/10 seeds), and pooled over both datasets the
   reply-only comparison is significant in macro F1 (+1.52, p 0.045). On Yu alone the bootstrap is not significant (the test set
   of 713 pairs is too small for a ~1-point gap).
3. **Generic explanations do not help on context-dependent pairs** (+0.40 vs base, p 0.77), relational ones do (+2.87, p 0.016).
   The formal interaction test is not significant, so this is reported as a pattern, not as a proven interaction.
4. Relational explanations remain the strongest single addition: +3.6 (Yu) and +2.6 (CAD) weighted F1 over base, p ≤ 0.0004.

## How to state it
> With 10 training seeds, relational explanations outperform generic (reply-only) explanations on both datasets (significant by
> paired t-test over seeds in all settings; by paired bootstrap on CAD, p = 0.030, and pooled across datasets for the reply-only
> input, macro F1 p = 0.045). The generic explanation gives no gain on CAD's context-dependent replies (+0.4), whereas the
> relational one does (+2.9, p = 0.016).

Note: the CAD LLM-baseline rows in this run's significance report (2-shot 62.20, context-dependent 50.05) are the old single
example set; use the 3-set means from Phase 6 (64.56 and 54.4).
