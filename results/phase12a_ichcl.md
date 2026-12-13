# Phase 12a: ICHCL (HASOC 2021, Hinglish) prepared

Kaggle `phase12a-ichcl`: the HASOC password works (`PASSWORD OK`, 82 conversations). `prepare_ichcl.py` made
parent → reply pairs (comment → post; reply → post + comment), HOF → hate, NONE → neutral, split by conversation
(seed 0). The official test labels are not public, so the test split comes from the official training data.
The data stays in the private Kaggle output (research use only, never committed).

| split | conversations | pairs | hate (HOF) | neutral (NONE) | comments | replies |
|---|---|---|---|---|---|---|
| train | 52 | 3,985 | 2,045 | 1,940 | 2,609 | 1,376 |
| val | 14 | 907 | 369 | 538 | 727 | 180 |
| test | 16 | 766 | 378 | 388 | 442 | 324 |
| total | 82 | 5,658 | 2,792 | 2,866 | 3,778 | 1,880 |

Topics (conversations): Covid Crisis 19, indian politics 17, religious controversies 12, casteism 10, Israel 8,
bantwitter 7, wuhan virus 5, charlie hebdo 4.
