# Overnight Stage H plan

Public reference supplied by the team is E1 at 0.8301. Fixed fold-0 dihedral8 references are B1 0.81915 and D1 0.81993.

| Order | Recipe | Input | Kaggle notebook |
|---:|---|---:|---|
| 1 | H1 ConvNeXt-Base | 288 | [H1 revision 4 rerun](https://www.kaggle.com/code/youssefrabie22/an2dl-h1-r4-screen), staged |
| 2 | H0 TorchVision ConvNeXt-Tiny | 224 | Pending |
| 3 | H3 DINOv2 ViT-B/14 | 224 | Pending |
| 4 | H2 ConvNeXtV2-Base | 384 | Pending |
| 5 | H4 EVA02-Base | 224 | Pending |
| 6 | H5 EfficientNetV2-M | 384 | Pending |

The queue follows the confirmed Stage H order. Screens are fold 0, supervised, and run in order. Each uses the corrected architecture-specific optimizer. Revision 4 stops at epoch 5 only when its best identity weighted F1 through that epoch is below 0.72. Failed screens enter the report and are excluded from promotion. The 336-pixel H3 screen is optional and comes after the required queue.

Every new training commit is private. Before launch, check account GPU jobs and weekly quota. Limit active GPU jobs to two and stop launching once fewer than four hours remain. Existing commits can finish on Kaggle. Recover completed outputs and publish a private report, even if there are no qualified candidates or new submission files.

If the screens finish and quota permits, the top two passing recipes by fold-0 dihedral8 weighted F1 enter grouped five-fold CV. Their equal same-fold probabilities provide up to 5,000 pseudo-labels for the next fit. Stage validated submissions and the equal blend as the needed predictions become available. Fold-0 screens export held-out predictions and metrics. Test probabilities and valid submission CSVs require a completed submission-producing stage.

## Decisions and launch log

- H1 revision 1 was cancelled. H1 revision 2 was already committed when this overnight plan began. [Recover its outputs here](https://www.kaggle.com/code/youssefrabie22/an2dl-h1-r2-screen).
- The complete queue was confirmed in the follow-up message. Promotion requires a passed epoch-5 gate and fold-0 dihedral8 F1 of at least 0.835. A winner can start five-fold CV while later screens run.
- Paused the prior local Stage H and Stage N launchers. Their existing Kaggle commits stay intact and count against the two-job limit while active.
- The revised recipe uses a 5% cosine floor for both model families. Supervised fold 0 can reuse a passing screen with exact provenance. H1 uses a separate full-budget screen policy, so its supervised fold 0 will fit anew if promoted.
- If the screened queue yields zero winners, the H0 fallback uses fold-local D1/B7, confidence 0.90 and class cap 1.5, matching the D1 hard-label selection policy. For a winning-model student, target 5,250 high-confidence selections per fold with class cap 1.5 and record the effective cutoff. Add D1/B7 only if the winners' teacher trails E1 on ordinary OOF and adding them improves the teacher's OOF.
- Fold-0 screens can report held-out metrics and OOF. Every supervised or pseudo-label CV notebook exports its own fold-level test predictions and validated CSV, then verified folds are packaged as a competition candidate.

- 2026-11-28 01:24 UTC Collected [an2dl-h1-r2-screen](https://www.kaggle.com/code/youssefrabie22/an2dl-h1-r2-screen) v1.

- 2026-11-28 01:24 UTC Attempting private commit at [recoverable URL](https://www.kaggle.com/code/youssefrabie22/an2dl-h0-r3-screen).

- 2026-11-28 01:24 UTC Launched [an2dl-h0-r3-screen](https://www.kaggle.com/code/youssefrabie22/an2dl-h0-r3-screen) v1 with 29.50 weekly GPU hours remaining and 0.00 h reserved before launch.

- Revision 4 replaces the loss-based sanity gate. H1 revision 2 reached 0.78949 best identity F1 and 0.79373 best-checkpoint dihedral8 F1. Its epoch-5 loss of 0.77834 triggered the superseded cutoff. The revision-4 H1 rerun has a full 30-epoch budget after passing the F1 gate. H0 revision 3 was already committed and occupies a GPU slot while it finishes. Only revision-4 screens can enter the revised promotion queue.

- 2026-11-28 01:27 UTC Collected [an2dl-h0-r3-screen](https://www.kaggle.com/code/youssefrabie22/an2dl-h0-r3-screen) v1.

- 2026-11-28 01:27 UTC Attempting private commit at [recoverable URL](https://www.kaggle.com/code/youssefrabie22/an2dl-h1-r4-screen).

- 2026-11-28 01:28 UTC Launched [an2dl-h1-r4-screen](https://www.kaggle.com/code/youssefrabie22/an2dl-h1-r4-screen) v1 with 29.44 weekly GPU hours remaining and 0.00 h reserved before launch.

- 2026-11-28 02:16 UTC Collected [an2dl-h1-r4-screen](https://www.kaggle.com/code/youssefrabie22/an2dl-h1-r4-screen) v1.

- 2026-11-28 02:16 UTC Promoted H1 at 0.83707 dihedral8 weighted F1.

- 2026-11-28 02:16 UTC Attempting private commit at [recoverable URL](https://www.kaggle.com/code/youssefrabie22/an2dl-h1-r4-cv-f0).

- 2026-11-28 02:16 UTC Launched [an2dl-h1-r4-cv-f0](https://www.kaggle.com/code/youssefrabie22/an2dl-h1-r4-cv-f0) v1 with 28.65 weekly GPU hours remaining and 0.00 h reserved before launch.

- 2026-11-28 02:51 UTC Attempting private commit at [recoverable URL](https://www.kaggle.com/code/youssefrabie22/an2dl-h0-r4-screen).

- 2026-11-28 02:51 UTC Launched [an2dl-h0-r4-screen](https://www.kaggle.com/code/youssefrabie22/an2dl-h0-r4-screen) v1 with 28.07 weekly GPU hours remaining and 0.00 h reserved before launch.

- 2026-11-28 03:05 UTC Collected [an2dl-h0-r4-screen](https://www.kaggle.com/code/youssefrabie22/an2dl-h0-r4-screen) v1.

- 2026-11-28 03:05 UTC Attempting private commit at [recoverable URL](https://www.kaggle.com/code/youssefrabie22/an2dl-h3-r4-screen).

- 2026-11-28 03:05 UTC Launched [an2dl-h3-r4-screen](https://www.kaggle.com/code/youssefrabie22/an2dl-h3-r4-screen) v1 with 27.62 weekly GPU hours remaining and 0.00 h reserved before launch.

- 2026-11-28 03:17 UTC Collected [an2dl-h1-r4-cv-f0](https://www.kaggle.com/code/youssefrabie22/an2dl-h1-r4-cv-f0) v1.

- 2026-11-28 03:17 UTC Attempting private commit at [recoverable URL](https://www.kaggle.com/code/youssefrabie22/an2dl-h1-r4-cv-f1).

- 2026-11-28 03:17 UTC Launched [an2dl-h1-r4-cv-f1](https://www.kaggle.com/code/youssefrabie22/an2dl-h1-r4-cv-f1) v1 with 27.43 weekly GPU hours remaining and 0.00 h reserved before launch.

- 2026-11-28 03:43 UTC Collected [an2dl-h3-r4-screen](https://www.kaggle.com/code/youssefrabie22/an2dl-h3-r4-screen) v1.

- 2026-11-28 03:43 UTC Attempting private commit at [recoverable URL](https://www.kaggle.com/code/youssefrabie22/an2dl-h2-r4-screen).

- 2026-11-28 03:43 UTC Launched [an2dl-h2-r4-screen](https://www.kaggle.com/code/youssefrabie22/an2dl-h2-r4-screen) v1 with 26.60 weekly GPU hours remaining and 0.00 h reserved before launch.

- 2026-11-28 04:18 UTC Collected [an2dl-h1-r4-cv-f1](https://www.kaggle.com/code/youssefrabie22/an2dl-h1-r4-cv-f1) v1.

- 2026-11-28 04:18 UTC Attempting private commit at [recoverable URL](https://www.kaggle.com/code/youssefrabie22/an2dl-h1-r4-cv-f2).

- 2026-11-28 04:18 UTC Launched [an2dl-h1-r4-cv-f2](https://www.kaggle.com/code/youssefrabie22/an2dl-h1-r4-cv-f2) v1 with 25.66 weekly GPU hours remaining and 0.00 h reserved before launch.

- 2026-11-28 05:19 UTC Collected [an2dl-h1-r4-cv-f2](https://www.kaggle.com/code/youssefrabie22/an2dl-h1-r4-cv-f2) v1.

- 2026-11-28 05:19 UTC Attempting private commit at [recoverable URL](https://www.kaggle.com/code/youssefrabie22/an2dl-h1-r4-cv-f3).

- 2026-11-28 05:19 UTC Launched [an2dl-h1-r4-cv-f3](https://www.kaggle.com/code/youssefrabie22/an2dl-h1-r4-cv-f3) v1 with 23.64 weekly GPU hours remaining and 0.00 h reserved before launch.

- 2026-11-28 06:11 UTC Collected [an2dl-h2-r4-screen](https://www.kaggle.com/code/youssefrabie22/an2dl-h2-r4-screen) v1.

- 2026-11-28 06:11 UTC Promoted H2 at 0.84456 dihedral8 weighted F1.

- 2026-11-28 06:11 UTC Attempting private commit at [recoverable URL](https://www.kaggle.com/code/youssefrabie22/an2dl-h4-r4-screen).

- 2026-11-28 06:11 UTC Launched [an2dl-h4-r4-screen](https://www.kaggle.com/code/youssefrabie22/an2dl-h4-r4-screen) v1 with 21.90 weekly GPU hours remaining and 0.00 h reserved before launch.

- 2026-11-28 06:19 UTC Collected [an2dl-h1-r4-cv-f3](https://www.kaggle.com/code/youssefrabie22/an2dl-h1-r4-cv-f3) v1.

- 2026-11-28 06:19 UTC Attempting private commit at [recoverable URL](https://www.kaggle.com/code/youssefrabie22/an2dl-h1-r4-cv-f4).

- 2026-11-28 06:19 UTC Launched [an2dl-h1-r4-cv-f4](https://www.kaggle.com/code/youssefrabie22/an2dl-h1-r4-cv-f4) v1 with 21.78 weekly GPU hours remaining and 0.00 h reserved before launch.

- 2026-11-28 07:24 UTC Collected [an2dl-h1-r4-cv-f4](https://www.kaggle.com/code/youssefrabie22/an2dl-h1-r4-cv-f4) v1.

- 2026-11-28 07:24 UTC Validated H1_cv across all five folds.

- 2026-11-28 07:24 UTC Attempting private commit at [recoverable URL](https://www.kaggle.com/code/youssefrabie22/an2dl-h2-r4-cv-f0).

- 2026-11-28 07:24 UTC Launched [an2dl-h2-r4-cv-f0](https://www.kaggle.com/code/youssefrabie22/an2dl-h2-r4-cv-f0) v1 with 20.71 weekly GPU hours remaining and 0.00 h reserved before launch.

- 2026-11-28 08:03 UTC Collected [an2dl-h2-r4-cv-f0](https://www.kaggle.com/code/youssefrabie22/an2dl-h2-r4-cv-f0) v1.

- 2026-11-28 08:03 UTC Attempting private commit at [recoverable URL](https://www.kaggle.com/code/youssefrabie22/an2dl-h2-r4-cv-f1).

- 2026-11-28 08:03 UTC Launched [an2dl-h2-r4-cv-f1](https://www.kaggle.com/code/youssefrabie22/an2dl-h2-r4-cv-f1) v1 with 20.08 weekly GPU hours remaining and 0.00 h reserved before launch.

- 2026-11-28 08:48 UTC Collected [an2dl-h4-r4-screen](https://www.kaggle.com/code/youssefrabie22/an2dl-h4-r4-screen) v1.

- 2026-11-28 08:48 UTC Attempting private commit at [recoverable URL](https://www.kaggle.com/code/youssefrabie22/an2dl-h5-r4-screen).

- 2026-11-28 08:48 UTC Launched [an2dl-h5-r4-screen](https://www.kaggle.com/code/youssefrabie22/an2dl-h5-r4-screen) v1 with 19.51 weekly GPU hours remaining and 0.00 h reserved before launch.

- 2026-11-28 09:22 UTC Eight-hour collection deadline reached
