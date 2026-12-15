# Final model report

The overnight launcher reached its deadline and is stopped. H3 and H5 finished earlier. The final plan preserves H2's grouped folds and advances only ConvNeXtV2-Large or the H2 pseudo-label fallback. The submission files will use zero class offsets.

| Step | Weekly GPU hours used | Weekly GPU hours remaining | Status |
|---|---:|---:|---|
| Initial check | 11.33 | 18.67 | H2 fold 0 collected, fold 1 queued, folds 2–4 pending |
| 11-28 11:16 CET H2 fold 2 | 11.39 | 18.61 | [Private T4 commit](https://www.kaggle.com/code/youssefrabie22/an2dl-h2-r4-cv-f2) v1 launched. |
| 11-28 11:16 CET H1_cv | 11.39 | 18.61 | Validated five-fold weighted OOF F1 0.79849 ± 0.02122. |
| 11-28 11:19 CET H2 fold 1 queue check | 11.42 | 18.58 | The original private commit had been queued for over two hours. Kaggle refused a replacement while two slots were occupied. The coordinator will try once a slot opens. |
| 11-28 11:20 CET V2-L preflight | 11.45 | 18.55 | Pinned timm weights and notebook compilation verified. Mean H1/H2 fold-0 probabilities selected 5,250 pseudo-labels at an effective confidence cutoff of 0.95194. A failed promotion skips test inference. The CPU smoke test verified the 25-epoch budget, F1-only gate and the backbone-only reduction to 5e-5 for a loss spike. |
| 11-28 11:55 CET H2 cv fold 1 stopped | 12.03 | 17.97 | CANCEL_ACKNOWLEDGED |
| 11-28 11:55 CET H2 cv fold 1 | 12.03 | 17.97 | [Private T4 commit](https://www.kaggle.com/code/youssefrabie22/an2dl-h2-r4-cv-f1) v2 launched. |
| 11-28 11:58 CET H2 cv fold 1 stopped | 12.09 | 17.91 | CANCEL_ACKNOWLEDGED |
| 11-28 11:58 CET H2 cv fold 3 | 12.09 | 17.91 | [Private T4 commit](https://www.kaggle.com/code/youssefrabie22/an2dl-h2-r4-cv-f3) v1 launched. |
| 11-28 13:47 CET H2 cv fold 3 collected | 16.39 | 13.61 | dihedral8 F1 0.10449, 14 epochs |
| 11-28 13:47 CET H2 cv fold 4 | 16.39 | 13.61 | [Private T4 commit](https://www.kaggle.com/code/youssefrabie22/an2dl-h2-r4-cv-f4) v1 launched. |
| Status audit | 16.52 | 13.48 | H2 fold 3 collapsed to 0.10449 dihedral8 F1 and predicted class 7 for 569 of 866 validation images. Treat the fold as unusable for H2 or teacher construction. Fold 1 has two cancelled commits. Fold 2 reached 0.81233 identity F1 at epoch 26 and remains running. Fold 4 is queued. No H2 or final submission is ready. |
| 11-28 14:13 CET H2 cv fold 2 collected | 16.83 | 13.17 | dihedral8 F1 0.81398, 30 epochs |

The final investment plan supersedes the remaining H2 CV and V2-L stages. See [final investment report](../final-investment/REPORT.md).
