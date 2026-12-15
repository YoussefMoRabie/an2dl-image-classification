# Label-noise audit

## Border brightness

| Label | Clean | High sky |
| --- | --- | --- |
| 0 | 212 | 1 |
| 1 | 344 | 1 |
| 2 | 485 | 259 |
| 3 | 382 | 303 |
| 4 | 83 | 0 |
| 5 | 381 | 203 |
| 6 | 332 | 233 |
| 7 | 477 | 0 |
| 8 | 276 | 0 |
| 9 | 356 | 0 |
| Total | 3328 | 1000 |

The border is the outer 12 pixels of the 256 px grayscale image. 608 of 1000 high-sky rows matched a clean source above 0.96 cosine similarity after contrast normalization and eight dihedral views.

The same rule flags **424 of 14736 test images** (2.88%). The maximum test border mean is 0.60198. This measures brightness and cannot establish label corruption in unlabeled test data.

## Confident match counts by source label and observed label

| Source | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Dominant label | Share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — | — |
| 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — | — |
| 2 | 0 | 0 | 0 | 165 | 0 | 2 | 0 | 0 | 0 | 0 | 3 | 98.8% |
| 3 | 0 | 0 | 123 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 2 | 98.4% |
| 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — | — |
| 5 | 0 | 0 | 1 | 2 | 0 | 6 | 138 | 0 | 0 | 0 | 6 | 93.9% |
| 6 | 0 | 0 | 8 | 16 | 0 | 135 | 10 | 0 | 0 | 0 | 5 | 79.9% |
| 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — | — |
| 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — | — |
| 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — | — |

### All nearest matches, including cosine scores at or below 0.96

| Source | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2 | 0 | 0 | 0 | 270 | 0 | 2 | 2 | 0 | 0 | 0 |
| 3 | 0 | 0 | 244 | 1 | 0 | 2 | 0 | 0 | 0 | 0 |
| 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 5 | 1 | 1 | 1 | 5 | 0 | 12 | 213 | 0 | 0 | 0 |
| 6 | 0 | 0 | 14 | 26 | 0 | 187 | 17 | 0 | 0 | 0 |
| 7 | 0 | 0 | 0 | 1 | 0 | 0 | 1 | 0 | 0 | 0 |
| 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Clean-sky duplicates

1799 of 6297 pairs above 0.96 agree on the label. Of 86 corroborated pairs, 37 agree. Corroboration requires raw aligned grayscale MAE ≤0.03 or a blur fit that reduces aligned MAE by at least 25% to ≤0.04. The blur fit checks only pairs with cosine ≥0.975 and at least a 2.5× difference in Laplacian variance. V1 dropped 25 degraded members of corroborated conflicts. For raw matches without a blur fit, the degradation flags require a 1.5× stabilized border-noise ratio or a 1.35× Laplacian-variance ratio. Unresolved conflicts remain in V1.

## Out-of-fold scores on original labels

| Model | Subset | Rows | Weighted F1 |
| --- | --- | --- | --- |
| H1 | clean | 3328 | 0.76913 |
| H1 | high-sky | 1000 | 0.89773 |
| H2 | clean | 1992 | 0.78891 |
| H2 | high-sky | 605 | 0.92553 |
| H2 | fold 0 V1 | 668 | 0.81569 |

H1 covers all five folds. H2 covers completed folds 0, 2, and 4. The fold-0 V1 row uses exactly the Step 3 validation IDs.

## Label tables

| Variant | Rows |
| --- | --- |
| V1 | 3303 |
| V2 | 3911 |

## Conclusion

The brightness rule isolates 1000 rows and finds 608 with strong clean matches. The confident matches do not support a fixed permutation at the required 90% consistency per affected class, so V3 was skipped. The training comparison will score both recipes on the same clean fold-0 rows.

[High-sky examples](../haseeb/high_sky_vs_clean_matches.png) · [Clean conflicting examples](../haseeb/clean_conflicting_dups.png)
