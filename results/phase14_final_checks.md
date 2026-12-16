# Phase 14: final checks (judge sanity check; Yu et al. reply only with 10 seeds)

The last experiments of the thesis. Notebook `kaggle/phase14_final_checks.ipynb`.

## 1. Does the LLM judge reject wrong explanations?

OLMo-2-1124-7B-Instruct judged, with the Phase 13 prompt, the relational explanations by Qwen2.5-7B-Instruct of every
test pair twice: the real explanation (Phase 13) and the explanation of another pair (fixed derangement, seed 0, so
every shown explanation is known to be wrong for that pair).

| dataset | explanation | judged | accurate: yes | partly | no | describes the relation |
|---|---|---|---|---|---|---|
| Yu et al. | real | 713 | 93.7% | 4.1% | 2.2% | 97.8% |
| Yu et al. | shuffled (known wrong) | 713 | 54.1% | 16.1% | 29.7% | 71.0% |
| CAD | real | 1,082 | 92.5% | 4.4% | 3.0% | 96.8% |
| CAD | shuffled (known wrong) | 1,082 | 40.3% | 11.6% | 48.1% | 53.1% |
| ICHCL | real | 766 | 93.3% | 2.5% | 4.2% | 95.8% |
| ICHCL | shuffled (known wrong) | 766 | 45.0% | 6.8% | 48.2% | 54.0% |

Examples the judge accepted although the explanation was of another pair: "The reply is a terse expression of
disagreement" (CAD), "The reply mocks the parent's negativity" (Yu), "Agrees with the sentiment of the earlier tweet
about India needing vaccines" (ICHCL).

### What it means
1. **The judge separates real from wrong explanations, but is far too lenient to measure accuracy.** It calls a
   known-wrong explanation correct 40–54% of the time (real: 92–94%), and fully rejects only 30–48% of them (real: 2–4%).
2. Part of this is real: short, vague explanations ("expresses disagreement") fit many pairs, and with topic-sharing
   threads a borrowed explanation can be partly right. Most of it is the 7B judge agreeing too easily (sycophancy).
3. **Consequence for Phase 13:** the 92–99% "correct" is not a measure of explanation accuracy. The usable findings are
   the *relative* ones (relational judged wrong 3–6× as often as generic; classifier worse when the judge says wrong),
   and even those rest on a judge that misses about half of wrong explanations. The "describes the relation" answer is
   not reliable (54–71% for explanations of a different conversation).
4. Leniency is highest on Yu (54% accepted, only 30% rejected), whose replies are short and generic.

## 2. Yu et al.: reply only, 10 seeds, main setting

RoBERTa-base, lr 1e-5, best epoch by weighted F1; same 10 seeds as every main run.

| system | runs | weighted F1 | macro F1 |
|---|---|---|---|
| reply only | 10 | 59.71 ± 0.64 | 56.13 ± 0.75 |
| parent + reply | 10 | 58.60 ± 0.96 | 55.07 ± 0.84 |
| reply + explanation (main) | 10 | 61.85 ± 1.24 | 58.43 ± 1.59 |
| parent + reply + explanation | 10 | 62.21 ± 0.95 | 58.80 ± 1.05 |

| comparison (weighted F1) | Δ | paired bootstrap (713 test pairs) | t-test over seeds (Welch, from mean ± sd) |
|---|---|---|---|
| parent + reply − reply only | −1.11 | [−3.49, +1.19], p 0.36 | p 0.011 |
| reply + explanation − reply only | +2.14 | [−0.47, +4.66], p 0.10 | p 0.0005 |
| reply + explanation − parent + reply | +3.25 | [+0.66, +5.83], p 0.015 | (Phase 7/8) |
| parent + reply + explanation − reply only | +2.50 | [+0.02, +5.16], p 0.048 | p < 0.0001 |

### What it means
1. **Raw parent text does not help RoBERTa on Yu et al.** Parent + reply is 1.11 points *below* reply only (consistent
   over seeds, p 0.011; not significant over test pairs). Concatenating the parent adds noise.
2. **The explanation is the way the context helps.** Reply + explanation beats reply only by +2.14 and parent + reply by
   +3.25. Against reply only the gain is stable over seeds (p 0.0005) but not significant over test pairs (p 0.10):
   on 713 pairs a 2-point gain is near the detection limit. Parent + reply + explanation reaches p 0.048 on both.
3. Report both tests: the seed-level test says the gain is not training noise; the test-pair bootstrap says how far it
   would generalise to new pairs, and there it is borderline on Yu.
4. This replaces the Phase 1 reply-only number (59.01, 5 seeds, lr 2e-5) in the main comparison.

## Overall (end of experiments)
- Judge: a weak, lenient instrument; use only its relative results, state its 40–54% acceptance of wrong explanations.
- Yu reply only (59.71) > parent + reply (58.60); explanations add +2.1 to +3.3 points over both.
