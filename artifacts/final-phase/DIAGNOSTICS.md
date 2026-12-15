# CPU diagnostics

## OOF classification

| Cohort | Rows | Errors | Weighted F1 |
| --- | --- | --- | --- |
| V1 clean, folds 0/2/3 | 1974 | 430 | 0.78060 |
| H1, same V1 rows | 1974 | 440 | 0.77651 |
| H1, all folds | 4328 | 864 | 0.79849 |

The matched H1 cohort uses the exact V1 holdout IDs and original labels. F1 by class is shown with its support.

| Class | V1 clean, folds 0/2/3 | H1, same V1 rows | H1, all folds |
| --- | --- | --- | --- |
| 0 | 0.4455 (122) | 0.3605 (122) | 0.3562 (213) |
| 1 | 0.8329 (212) | 0.8103 (212) | 0.7959 (345) |
| 2 | 0.8576 (288) | 0.8661 (288) | 0.8920 (744) |
| 3 | 0.8330 (230) | 0.8553 (230) | 0.8991 (685) |
| 4 | 0.5106 (42) | 0.6517 (42) | 0.6347 (83) |
| 5 | 0.8121 (233) | 0.7867 (233) | 0.7933 (584) |
| 6 | 0.7424 (197) | 0.7588 (197) | 0.7798 (565) |
| 7 | 0.7184 (278) | 0.6941 (278) | 0.7039 (477) |
| 8 | 0.8242 (165) | 0.8365 (165) | 0.8244 (276) |
| 9 | 0.8635 (207) | 0.8685 (207) | 0.8596 (356) |

### V1 clean, folds 0/2/3

Rows are true labels and columns are predicted labels.

| True \ predicted | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 49 | 9 | 6 | 11 | 3 | 9 | 2 | 24 | 6 | 3 |
| 1 | 5 | 177 | 9 | 6 | 3 | 4 | 1 | 4 | 2 | 1 |
| 2 | 4 | 4 | 253 | 6 | 3 | 3 | 9 | 4 | 1 | 1 |
| 3 | 8 | 4 | 5 | 197 | 5 | 1 | 2 | 3 | 2 | 3 |
| 4 | 3 | 1 | 2 | 4 | 24 | 1 | 1 | 2 | 2 | 2 |
| 5 | 9 | 6 | 5 | 3 | 3 | 188 | 9 | 8 | 1 | 1 |
| 6 | 1 | 1 | 12 | 3 | 3 | 4 | 147 | 20 | 2 | 4 |
| 7 | 14 | 5 | 4 | 6 | 2 | 13 | 26 | 199 | 8 | 1 |
| 8 | 3 | 2 | 4 | 2 | 2 | 3 | 1 | 6 | 136 | 6 |
| 9 | 2 | 4 | 2 | 5 | 4 | 4 | 1 | 6 | 5 | 174 |

| Pair | First → second | Second → first | Errors | Share |
| --- | --- | --- | --- | --- |
| 6 ↔ 7 | 20 | 26 | 46 | 10.7% |
| 0 ↔ 7 | 24 | 14 | 38 | 8.8% |
| 5 ↔ 7 | 8 | 13 | 21 | 4.9% |
| 2 ↔ 6 | 9 | 12 | 21 | 4.9% |
| 0 ↔ 3 | 11 | 8 | 19 | 4.4% |
| 0 ↔ 5 | 9 | 9 | 18 | 4.2% |

2↔3 and 5↔6 together account for **24/430 errors (5.6%)**.

### H1, same V1 rows

Rows are true labels and columns are predicted labels.

| True \ predicted | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 42 | 7 | 9 | 13 | 3 | 8 | 3 | 29 | 2 | 6 |
| 1 | 9 | 173 | 8 | 5 | 3 | 2 | 1 | 7 | 4 | 0 |
| 2 | 10 | 7 | 249 | 0 | 1 | 4 | 6 | 6 | 3 | 2 |
| 3 | 8 | 4 | 0 | 198 | 3 | 7 | 3 | 3 | 2 | 2 |
| 4 | 2 | 2 | 1 | 1 | 29 | 2 | 1 | 1 | 1 | 2 |
| 5 | 6 | 3 | 4 | 4 | 2 | 190 | 10 | 11 | 0 | 3 |
| 6 | 1 | 2 | 8 | 2 | 2 | 7 | 151 | 21 | 1 | 2 |
| 7 | 19 | 8 | 3 | 4 | 4 | 18 | 24 | 194 | 4 | 0 |
| 8 | 9 | 6 | 3 | 1 | 0 | 4 | 2 | 3 | 133 | 4 |
| 9 | 5 | 3 | 2 | 5 | 0 | 8 | 0 | 6 | 3 | 175 |

| Pair | First → second | Second → first | Errors | Share |
| --- | --- | --- | --- | --- |
| 0 ↔ 7 | 29 | 19 | 48 | 10.9% |
| 6 ↔ 7 | 21 | 24 | 45 | 10.2% |
| 5 ↔ 7 | 11 | 18 | 29 | 6.6% |
| 0 ↔ 3 | 13 | 8 | 21 | 4.8% |
| 0 ↔ 2 | 9 | 10 | 19 | 4.3% |
| 5 ↔ 6 | 10 | 7 | 17 | 3.9% |

2↔3 and 5↔6 together account for **17/440 errors (3.9%)**.

### H1, all folds

Rows are true labels and columns are predicted labels.

| True \ predicted | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 70 | 13 | 17 | 23 | 8 | 14 | 4 | 51 | 3 | 10 |
| 1 | 14 | 275 | 10 | 12 | 3 | 6 | 2 | 15 | 5 | 3 |
| 2 | 15 | 13 | 669 | 4 | 1 | 13 | 14 | 8 | 3 | 4 |
| 3 | 10 | 8 | 4 | 624 | 5 | 16 | 5 | 4 | 3 | 6 |
| 4 | 4 | 3 | 1 | 5 | 53 | 3 | 3 | 3 | 5 | 3 |
| 5 | 9 | 4 | 11 | 11 | 2 | 472 | 46 | 19 | 2 | 8 |
| 6 | 3 | 3 | 25 | 9 | 4 | 42 | 432 | 37 | 5 | 5 |
| 7 | 37 | 15 | 8 | 5 | 5 | 23 | 33 | 340 | 9 | 2 |
| 8 | 11 | 8 | 5 | 3 | 2 | 6 | 3 | 6 | 223 | 9 |
| 9 | 7 | 4 | 6 | 7 | 1 | 11 | 1 | 6 | 7 | 306 |

| Pair | First → second | Second → first | Errors | Share |
| --- | --- | --- | --- | --- |
| 5 ↔ 6 | 46 | 42 | 88 | 10.2% |
| 0 ↔ 7 | 51 | 37 | 88 | 10.2% |
| 6 ↔ 7 | 37 | 33 | 70 | 8.1% |
| 5 ↔ 7 | 19 | 23 | 42 | 4.9% |
| 2 ↔ 6 | 14 | 25 | 39 | 4.5% |
| 0 ↔ 3 | 23 | 10 | 33 | 3.8% |

2↔3 and 5↔6 together account for **96/864 errors (11.1%)**.

## Full-resolution duplicates

Aligned MAE is the minimum mean absolute difference over all eight dihedral transforms of the decoded 256 × 256 RGB pixels, scaled to [0,1]. Exact copies have MAE 0. A nonzero MAE can reflect compression, brightness changes, or noise, so near matches are reported separately.

### Clean train ↔ clean train

| Among 6,297 cosine candidates | Pairs | Conflicting labels |
| --- | --- | --- |
| Exact RGB dihedral copies | 0 | 0 |
| Non-exact, MAE ≤ 0.01 | 0 | 0 |
| Non-exact, MAE ≤ 0.03 | 3 | 3 |

Of the exact pairs, **0** require a rotation or flip to align.

**Exact conflicting pairs** by label pair — none.

**Near conflicting pairs at MAE ≤ 0.03** by label pair — 0↔2 (1), 2↔6 (1), 7↔9 (1).

| Image A | Image B | Labels | Aligned RGB MAE |
| --- | --- | --- | --- |
| train_00284 | train_01821 | 7↔9 | 0.01320 |
| train_00713 | train_00854 | 2↔0 | 0.01313 |
| train_00944 | train_02152 | 2↔6 | 0.01304 |

The illustrated 5↔6 blur pair (`train_00503` / `train_02011`) has raw RGB MAE **0.06991**. The prior blur fit evaluates an additional degradation beyond rotation or reflection. [Example images](../haseeb/clean_conflicting_dups.png)

### Test ↔ clean train

The exact RGB search is exhaustive against all 3,328 clean-sky images. The near-copy search evaluated 49,576 test–train pairs above 0.96 grayscale cosine; blocks that could not reach the full-resolution MAE threshold were skipped.

| Train reference | Exact test images | Exact, needs a rotation/flip | Non-exact test images ≤ 0.01 | Non-exact test images ≤ 0.03 |
| --- | --- | --- | --- | --- |
| All clean-sky train | 0 | 0 | 0 | 2 |
| Retained V1 train | 0 | 0 | 0 | 2 |

Counts are unique test IDs. The rotation/flip column requires that every exact match for that test ID has nonzero identity-view MAE.

## Clean-train labels and BL18 test predictions

| Class | Clean-sky train | Retained V1 train | BL18 test | BL18 minus clean-sky |
| --- | --- | --- | --- | --- |
| 0 | 212 (6.37%) | 212 (6.42%) | 698 (4.74%) | -1.63 pp |
| 1 | 344 (10.34%) | 344 (10.41%) | 1,517 (10.29%) | -0.04 pp |
| 2 | 485 (14.57%) | 478 (14.47%) | 2,292 (15.55%) | +0.98 pp |
| 3 | 382 (11.48%) | 381 (11.53%) | 1,773 (12.03%) | +0.55 pp |
| 4 | 83 (2.49%) | 83 (2.51%) | 325 (2.21%) | -0.29 pp |
| 5 | 381 (11.45%) | 376 (11.38%) | 1,660 (11.26%) | -0.18 pp |
| 6 | 332 (9.98%) | 323 (9.78%) | 1,331 (9.03%) | -0.94 pp |
| 7 | 477 (14.33%) | 474 (14.35%) | 2,409 (16.35%) | +2.01 pp |
| 8 | 276 (8.29%) | 276 (8.36%) | 1,220 (8.28%) | -0.01 pp |
| 9 | 356 (10.70%) | 356 (10.78%) | 1,511 (10.25%) | -0.44 pp |
| Total | 3,328 | 3,303 | 14,736 | — |
