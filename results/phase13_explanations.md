# Phase 13 results: explanation quality and label leakage

Kaggle `phase13-explanations`. Explanations by Qwen2.5-7B-Instruct (relational and generic), test pairs of all three
datasets. Judge: OLMo-2-1124-7B-Instruct (different LLM). Classifiers as in the main runs: RoBERTa-base (Yu, CAD,
lr 1e-5) and MuRIL (ICHCL, lr 2e-5), 10 seeds, selected on validation weighted F1. p = paired bootstrap over test
pairs (5,000 samples). No human rating was done (decided against); the judge's rates are an upper bound.

## 1. Do the explanations leak the label?

### Masked explanation and explanation only (weighted F1)

| system | Yu et al. | CAD | ICHCL |
|---|---|---|---|
| parent + reply (baseline) | 58.60 | 67.99 | 67.15 |
| reply + explanation (main) | 61.85 | 70.91 | 68.71 |
| reply + masked explanation (label words removed) | 61.69 | 70.98 | 67.41 |
| explanation only (no reply, no parent) | 58.21 | 67.54 | 65.06 |

| comparison | Yu et al. | CAD | ICHCL |
|---|---|---|---|
| masked vs main | −0.16, p 0.68 | +0.07, p 0.84 | **−1.31, p 0.016** |
| masked vs parent + reply | **+3.09, p 0.019** | **+2.99, p 0.0002** | +0.26, p 0.81 |
| explanation only vs main | **−3.63, p 0.0012** | **−3.37, p 0.0002** | **−3.66, p 0.0012** |
| explanation only vs parent + reply | −0.39, p 0.81 | −0.45, p 0.69 | −2.09, p 0.18 |

(CAD masked vs main, "other" pairs: macro F1 +4.94 while weighted F1 −0.14; macro F1 on that subset depends on the few
counter-speech pairs and is not a reliable signal.)

### Label words

Explanations naming a hate-like word: relational 13–14%, generic 10–11% (more often for hate pairs: Yu 29% of hate vs
7.5% of neutral, relational). Counter words almost never occur (≤ 0.5%). The most frequent are descriptive:
derogatory (144), mocking (140), neutral (58), insulting (49), offensive (49). A rule reading only these words gets
weighted F1 44.5 (Yu), 51.9 (CAD), 51.6 (ICHCL): above always predicting the largest class (34.0 / 33.3 / 34.1), far
below the classifiers (58–71).

### What it means
1. **On English Reddit the gain is not leaked label words.** Removing them changes nothing (Yu −0.16, CAD +0.07), and
   reply + masked explanation still beats the baseline by about 3 points (p ≤ 0.019).
2. **The explanation alone is not enough.** Explanation only is 3.4–3.7 points below reply + explanation on every
   dataset (p ≤ 0.0012) and no better than the parent + reply baseline. The gain comes from the reply and the explanation
   together, not from the explanation acting as a hidden label.
3. **On ICHCL part of the gain comes from such words** (masked −1.31, p 0.016; masked no longer beats parent + reply).
   There these words mostly describe abusive Hinglish words in English ("vulgar", "profanity", "derogatory"): the LLM
   works partly as a translator of abuse that MuRIL reads less well. Masked still exceeds reply only (64.21 in Phase 12,
   not tested here).

## 2. Are the explanations correct? (LLM judge)

| dataset | explanation | judged correct | partly | wrong | describes the relation |
|---|---|---|---|---|---|
| Yu et al. | relational | 93.7% | 4.1% | 2.2% | 97.8% |
| Yu et al. | generic | 97.1% | 2.2% | 0.7% | 99.3% |
| CAD | relational | 92.5% | 4.4% | 3.0% | 96.8% |
| CAD | generic | 95.0% | 4.3% | 0.6% | 99.1% |
| ICHCL | relational | 93.3% | 2.5% | 4.2% | 95.8% |
| ICHCL | generic | 98.6% | 0.8% | 0.7% | 99.2% |

Subsets: CAD context-dependent relational wrong 4.8% (other 2.6%); ICHCL comments 4.3%, replies 4.0% (no difference).

Classifier accuracy (majority vote over 10 seeds) by the judge's rating of the relational explanation:
Yu correct 63.0% (668 pairs), wrong 87.5% (16); CAD correct 73.6% (1,001), wrong 60.6% (33);
ICHCL correct 69.5% (715), wrong 62.5% (32). Generic: wrong ratings too few (5–7 pairs) to compare.

### What it means
1. The judge rates 92–99% of explanations correct. A 7B judge is likely lenient, and it says "describes the relation"
   even for 99% of generic explanations, which by design do not see the parent: its relation answer is not reliable.
   Report these numbers as an upper bound on explanation accuracy, not as measured accuracy. Phase 14 confirms this:
   the judge also calls 40–54% of known-wrong (shuffled) explanations correct (`phase14_final_checks.md`).
2. **Relational explanations are judged wrong 3–6 times as often as generic ones** on every dataset (most on ICHCL:
   4.2% vs 0.7%). A relational explanation makes more claims (about the parent and the link), so it has more to get wrong.
3. On CAD and ICHCL the classifier is less often right when the relational explanation was judged wrong (−13 and −7
   points), not on Yu (16 pairs only). Small groups (16–33 pairs): a pattern, not a test.

## 3. How much do the explanations talk about the parent?

Share of an explanation's content words found only in the parent / in the reply:

| dataset | relational: parent-only, reply | generic: parent-only, reply |
|---|---|---|
| Yu et al. | 4.9%, 9.4% | 1.3%, 12.0% |
| CAD | 5.0%, 12.6% | 1.1%, 17.2% |
| ICHCL | 9.2%, 12.3% | 1.3%, 20.2% |

Relational explanations spend more words on the parent and fewer on the reply; the shift is largest on ICHCL (reply words
12.3% vs 20.2%). ICHCL comments and deeper replies look alike (parent-only 9.7% vs 8.6%), so this measure does not show
why generic wins most on deeper replies.

## Overall
- The explanation gain on English is not label leakage (masked control) and needs the reply (explanation-only control).
- Relational explanations talk less about the reply and are judged wrong more often than generic ones, most on Hinglish.
  This fits generic ≥ relational on ICHCL: there, understanding the code-mixed reply matters more than the relation.
- Not done: a human rating of the explanations. The cheaper check of the judge (Phase 14, known-wrong shuffled
  explanations) shows it is lenient: it accepts 40–54% of them, so only its relative results are usable.
