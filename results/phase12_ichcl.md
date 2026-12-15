# Phase 12 results: ICHCL (HASOC 2021, Hinglish Twitter conversations)

Kaggle `phase12-ichcl`. 5,658 parent → reply pairs from `phase12a-ichcl` (split by conversation; test = 766 pairs:
378 hate, 388 not hate; 442 comments on a tweet, 324 replies to a comment). Binary labels (HOF → hate, NONE → not hate).
Qwen2.5-7B-Instruct (frozen) wrote English explanations: relational (reply vs the earlier tweets) and generic (reply only).
Classifier: MuRIL (`google/muril-base-cased`, lr 2e-5, no tuning), selected on validation weighted F1, 10 seeds.

**One collapsed run.** Reply + generic explanation, seed 512, predicted "hate" for every test pair (32.61 weighted F1,
confusion [[378, 0], [388, 0]]): a failed training run, not a property of the input. It made the generic system look
much worse in the original table (66.35 ± 11.29). Below, seed 512 is left out of every comparison (9 shared seeds);
the 10-seed numbers are shown for reference. No other run collapsed (reply only varies a lot, 56.9–68.9, but every run
predicts both classes).

## Scores (weighted F1; macro F1 is within 0.1 of it everywhere, the classes are balanced)

| system | 10 seeds (as run) | 9 seeds (without s512) | per seed |
|---|---|---|---|
| Qwen alone, 0-shot | 68.50 | | 1 run |
| Qwen alone, 2-shot (3 example sets) | **70.19 ± 1.52** | | |
| MuRIL, reply only | 64.46 ± 4.18 | 64.21 ± 4.34 | 56.9–68.9 |
| MuRIL, parent + reply | 67.15 ± 1.17 | 67.01 ± 1.16 | 65.1–69.1 |
| MuRIL, reply + generic explanation | 66.35 ± 11.29 | **70.10 ± 1.08** | 68.4–71.9 (s512: 32.6) |
| MuRIL, reply + relational explanation | 68.71 ± 0.83 | 68.63 ± 0.84 | 67.1–70.2 |
| MuRIL, parent + reply + relational explanation | 68.76 ± 1.89 | 68.79 ± 1.99 | 64.1–71.0 |

## Comparisons, 9 shared seeds (paired t-test over seeds)

| A vs B | Δ weighted F1 | seeds A better | t-test p |
|---|---|---|---|
| reply + relational vs reply only | +4.25 (10 seeds) | 9/10 | 0.021 |
| reply + generic vs reply only | +5.89 | 9/9 | 0.004 |
| **reply + relational vs reply + generic** | **−1.47** | **1/9** | **0.018 (generic better)** |
| reply + relational vs parent + reply | +1.57 (10 seeds) | 9/10 | 0.010 |

Paired bootstrap over test pairs (from the notebook, all 10 seeds; not affected by s512 unless generic is involved):
reply + relational vs reply only +4.25, p 0.0002 (comments +7.17, p 0.0002; replies +0.41, n.s.);
vs parent + reply +1.57, p 0.14; parent + reply + explanation vs parent + reply +1.61, p 0.088;
parent + reply + explanation vs reply + explanation +0.04, p 0.98; parent + reply vs reply only +2.69, p 0.010;
reply + relational vs Qwen alone 2-shot −1.48, p 0.33 (comments −3.94, p 0.046; replies +2.02, n.s.).
The notebook's relational vs generic bootstrap (+2.36, p 0.0096) included the collapsed run and is **not valid**.

### Paired bootstrap without seed 512 (9 seeds per system, 5,000 samples)

| A vs B | all (766) | comments (442) | replies (324) |
|---|---|---|---|
| relational vs generic | −1.47 [−3.31, +0.42], p 0.12 | −0.02, p 0.99 | **−3.45 [−6.28, −0.53], p 0.019** |
| generic vs reply only | **+5.89, p 0.0002** | +7.52, p 0.0002 | +3.83, p 0.010 |
| relational vs reply only | **+4.42, p 0.0002** | +7.50, p 0.0002 | +0.38, p 0.80 |
| generic vs parent + reply | **+3.09, p 0.0012** | +1.51, p 0.26 | +5.27, p 0.0004 |

Macro F1 gives the same picture (within 0.1).

## What it means
1. **LLM explanations help on Hinglish too.** Reply + explanation beats reply only by 4–6 points (both explanation
   types, bootstrap p 0.0002). The generic explanation also beats parent + reply (+3.09, p 0.0012), so the best
   fine-tuned ICHCL system is MuRIL on reply + generic explanation (70.10).
2. **The explanation again replaces the parent text:** reply + explanation is at least as good as parent + reply
   (+1.57, better in 9/10 seeds, t-test p 0.010, bootstrap p 0.14), and adding the parent to it changes nothing (+0.04).
3. **Relational does not beat generic on ICHCL.** Overall generic is 1.47 higher (better in 8 of 9 seeds, t-test
   p 0.018; bootstrap p 0.12, n.s.). On comments to the tweet they are equal (−0.02); on deeper replies generic is
   significantly better (−3.45, p 0.019), where the relational explanation gives no gain over reply only (+0.38).
   A possible reason (not tested): for deeper replies the parent is tweet + comment, long and code-mixed, and the
   relational explanation describes that context instead of what the reply itself says. Together with Phase 9,
   "relational > generic" holds only for the 7B LLMs on Yu et al.; it is not a general finding.
4. **The prompted LLM alone is as good as the fine-tuned model here** (2-shot 70.19 vs 68.71 relational / 70.10
   generic, n.s.), unlike on Yu et al. and CAD. Likely reasons: small training set (3,985 pairs), code-mixed text, and
   MuRIL being trained without tuning. On comments to the tweet the LLM alone is significantly better (p 0.046).
5. Unlike RoBERTa on Yu et al., MuRIL does use the raw parent text (parent + reply vs reply only +2.69, p 0.010).

## Still open
- MuRIL learning rate was not tuned; one collapsed run suggests training is unstable on this data.
- Why relational explanations do not help on deeper replies: inspect a sample of them (part of the planned human check).
