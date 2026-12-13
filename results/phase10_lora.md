# Phase 10 results: fine-tuned LLM baseline (Qwen2.5-7B-Instruct, QLoRA)

Kaggle `phase10-lora`. Qwen2.5-7B-Instruct trained as a 3-class classifier (4-bit weights, LoRA r = 16 on all linear
layers, 2 epochs, best epoch on validation weighted F1), 3 seeds, one T4 per run. RoBERTa rows: 10 seeds (Phase 8).
p = paired bootstrap over test pairs (5,000 samples). Train time = minutes per run on one T4.

## Yu et al. (713 test pairs)

| system | runs | weighted F1 | macro F1 | train time (min) |
|---|---|---|---|---|
| RoBERTa only (parent + reply) | 10 | 58.60 ± 0.96 | 55.07 ± 0.84 | 5.0 |
| LLM prompted, 4-shot | 3 sets | 60.72 ± 0.63 | 55.82 ± 0.95 | – |
| **Ours: RoBERTa, reply + explanation** | 10 | 61.85 ± 1.24 | 58.43 ± 1.59 | 2.2 |
| Fine-tuned LLM, reply + explanation | 3 | 62.97 ± 1.17 | 59.19 ± 1.34 | 34.7 |
| **Fine-tuned LLM, parent + reply** | 3 | **64.92 ± 1.13** | **61.48 ± 1.45** | 61.7 |

- Fine-tuned LLM (parent + reply) vs ours: +3.07 weighted (p 0.037), +3.06 macro (p 0.063).
- Fine-tuned LLM vs 4-shot prompting: +4.19 weighted (p 0.0096), +5.67 macro (p 0.002).
- Explanation inside the fine-tuned LLM (reply + explanation vs parent + reply): −1.95 (p 0.14, n.s.).

## CAD (1,082 test pairs, 227 context-dependent)

| system | runs | weighted F1 | macro F1 | train time (min) |
|---|---|---|---|---|
| RoBERTa only (parent + reply) | 10 | 67.99 ± 0.90 | 47.09 ± 0.64 | 4.8 |
| LLM prompted, 2-shot / 4-shot | 3 sets | 64.56 / 65.13 | 49.94 / 50.27 | – |
| Fine-tuned LLM, parent + reply | 3 | 69.99 ± 1.65 | 51.19 ± 1.54 | 69.8 |
| **Ours: RoBERTa, reply + explanation** | 10 | 70.91 ± 1.13 | 49.80 ± 1.12 | 3.9 |
| **Fine-tuned LLM, reply + explanation** | 3 | **72.53 ± 1.44** | 50.67 ± 1.46 | 56.1 |

- Ours vs fine-tuned LLM (parent + reply): +0.92 weighted (p 0.35), −1.39 macro (p 0.41): no significant difference.
- The explanation helps the fine-tuned LLM: reply + explanation vs parent + reply +2.54 (p 0.007); on other pairs +4.09
  (p 0.0002), on context-dependent pairs −2.51 (p 0.17; macro −3.24, p 0.026).
- Fine-tuned LLM + explanation vs ours: +1.61 (p 0.040).
- Fine-tuned LLM vs 4-shot prompting: +4.86 (p 0.0002).

## What it means
1. **Fine-tuning the 7B LLM is the strongest system on Yu** (64.92), 3.1 points above our RoBERTa model (p 0.037).
   On CAD it is not better than ours (69.99 vs 70.91, n.s.).
2. **Our model is 56 times smaller (125M vs 7B parameters) and trains 14–28 times faster** (2–4 min vs 35–70 min per run),
   and gets within 3 points (Yu) or matches (CAD) the fine-tuned LLM.
3. **The explanation also helps a fine-tuned LLM on CAD** (+2.54, p 0.007; best CAD system 72.53), but not on Yu
   (−1.95, n.s.). Without the parent text, the fine-tuned LLM loses on CAD's context-dependent pairs (macro −3.24, p 0.026):
   a 7B model can use the parent text itself, a 125M model cannot.
4. Honest cost note: at prediction time our pipeline still runs the 7B LLM once per reply to write the explanation
   (generation), which costs more than one forward pass of the fine-tuned LLM. The saving is in training and in not having
   to fine-tune or store a 7B model per dataset.
5. Fine-tuning beats prompting the same LLM by 4–5 weighted F1 on both datasets (p ≤ 0.01).

## Still open
- Fine-tuned LLM on parent + reply + explanation (all three inputs), to test whether the explanation adds to a fine-tuned
  LLM that also sees the parent.
- Only 3 seeds for the fine-tuned LLM.
