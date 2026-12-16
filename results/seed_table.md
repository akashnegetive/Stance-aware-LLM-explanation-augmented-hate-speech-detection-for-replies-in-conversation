# Per-seed results of the main systems (`seed_table.py`)

Test weighted F1 per seed; best epoch in brackets ("7–10" = the run used all 10 epochs, best among the last four).
Best epoch = epochs trained − 3 (early stopping, patience 3).

| seed | Yu reply only | Yu parent + reply | Yu main | CAD parent + reply | CAD main | ICHCL parent + reply | ICHCL main |
|---|---|---|---|---|---|---|---|
| 7 | 60.56 (4) | 58.27 (6) | 61.47 (4) | 68.94 (4) | 71.30 (2) | 66.88 (5) | 68.76 (7–10) |
| 13 | 59.58 (5) | 56.92 (5) | 60.57 (5) | 66.93 (3) | 68.84 (7–10) | 68.52 (7–10) | 70.18 (7–10) |
| 42 | 59.00 (5) | 59.83 (5) | 63.88 (4) | 68.80 (6) | 72.65 (3) | 66.59 (7–10) | 68.41 (7–10) |
| 87 | 58.86 (5) | 58.82 (6) | 60.47 (5) | 69.77 (3) | 71.66 (4) | 65.14 (3) | 68.62 (7–10) |
| 99 | 59.03 (5) | 58.41 (5) | 61.63 (3) | 67.70 (5) | 71.75 (2) | 66.08 (7–10) | 68.96 (2) |
| 123 | 60.84 (4) | 58.92 (5) | 64.26 (4) | 67.71 (3) | 71.05 (3) | 67.03 (5) | 67.67 (3) |
| 256 | 60.29 (6) | 59.43 (5) | 61.04 (3) | 67.48 (2) | 69.26 (6) | 66.19 (7–10) | 69.05 (3) |
| 512 | 59.43 (4) | 57.00 (6) | 61.02 (4) | 68.26 (6) | 70.38 (3) | 68.37 (4) | 69.45 (1) |
| 777 | 59.83 (4) | 58.61 (7–10) | 62.37 (6) | 67.64 (3) | 70.48 (7–10) | 67.60 (6) | 69.00 (7–10) |
| 2024 | 59.72 (3) | 59.80 (5) | 61.77 (3) | 66.70 (7–10) | 71.75 (4) | 69.05 (5) | 67.05 (7–10) |
| mean ± sd | 59.71 ± 0.64 | 58.60 ± 0.96 | 61.85 ± 1.24 | 67.99 ± 0.90 | 70.91 ± 1.13 | 67.15 ± 1.17 | 68.71 ± 0.83 |
| validation mean | 58.67 | 59.60 | 61.05 | 72.41 | 74.31 | 70.63 | 72.05 |

- Reply + explanation (main) beats both plain inputs in 10/10 seeds on Yu, 10/10 on CAD, 9/10 on ICHCL (not seed 2024).
- Best epochs are early on English (mostly 3–5); 6 of 10 ICHCL main runs used all 10 epochs.
- On Yu, parent + reply is better than reply only on validation (59.60 vs 58.67) but worse on test.
