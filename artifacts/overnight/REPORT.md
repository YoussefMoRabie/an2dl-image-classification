# Overnight report

Collection reason: Eight-hour collection deadline reached.
Completed screen winners: H1, H2. Gate failures: none recorded.
New validated candidates: H1_cv, BL1, BL2. E1 remains the best reported public score at 0.8301.

## Suggested first three CSVs

- [submission_BL1.csv](submissions/submission_BL1.csv). Unscored candidate with 0.80759 ± 0.01303 weighted OOF F1.
- [submission_H1_cv.csv](submissions/submission_H1_cv.csv). Unscored candidate with 0.79849 ± 0.02122 weighted OOF F1.
Only 2 distinct unscored overnight candidates are ready.

Already scored references are [E1](submissions/submission_E1.csv) at 0.8301, [D1](submissions/submission_D1.csv) at 0.8281, and [B7](submissions/submission_B7.csv) at 0.8265.

## Screens

| Run | Status | Identity F1 | Dihedral8 F1 | Best epoch | Min/epoch | Peak MiB |
|---|---|---:|---:|---:|---:|---:|
| H1 | won | 0.83323 | 0.83707 | 22 | 1.53 | 4850 |
| H0 | lost | 0.81702 | 0.82575 | 18 | 0.39 | 2281 |
| H3 | lost | 0.82359 | 0.83491 | 19 | 0.77 | 3032 |
| H2 | won | 0.82755 | 0.84456 | 18 | 4.69 | 6807 |
| H4 | lost | 0.82200 | 0.81167 | 24 | 1.07 | 3709 |
| H5 | launched | — | — | — | — | — |

## Five-fold candidates

| Candidate | Weighted OOF F1 ± fold SD |
|---|---:|
| H1_cv | 0.79849 ± 0.02122 |
| BL1 | 0.80759 ± 0.01303 |
| BL2 | 0.79849 ± 0.02122 |

The team retained submission control. [Notebook versions](runs.md) · [Full ledger](results.csv) · [Decisions](PLAN.md).
