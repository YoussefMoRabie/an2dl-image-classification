# AN2DL final phase

BL11 is the highest scored candidate reported for this phase at **0.8483 public weighted F1**, followed by BL10 at 0.8471 and BL9 at 0.8432. The new CSVs are staged for the team.

## Step 1 · Teammate predictions

| Model | Weighted F1 on 3,297 clean OOF rows | Test agreement with H1 | Public weighted F1 |
|---|---:|---:|---:|
| Haseeb ConvNeXt-S | 0.77028 | 90.04% | 0.8380 |
| Haseeb SwinV2-B | 0.75502 | 87.86% | 0.8175 |

The exact OOF scores match both source summaries. Both test arrays pass shape, finiteness, nonnegativity, and row-sum checks. They are positional arrays without test IDs. Agreement with H1 strongly corroborates the supplied sample order, and the exported CSVs use the full canonical sample ID order. The original prediction files and figures are in [artifacts/haseeb](../haseeb/).

GPU quota at the start of Step 1 was **19.68 hours used and 10.32 hours remaining**, with H2 fold 1 already running. Step 1 used CPU only.

### Initial export order

1. [BL10](submissions/submission_BL10.csv) mixes the two BL9 members with the teammate's score-confirmed ConvNeXt-S model.
2. [BL11](submissions/submission_BL11.csv) adds SwinV2-B for backbone diversity. It is also the specified pseudo-label teacher.
3. [Standalone SwinV2](submissions/submission_HASEEB_SWINV2.csv) measures that model independently.

Each CSV contains 14,736 rows and uses zero class offsets. Scores above came from the user. No leaderboard entries were made by the runner.

## Step 2 · Label-noise audit

The official sample IDs match the canonical export row-for-row. Of 4,328 training images, **3,328 are clean-sky and 1,000 are high-sky**. The cosine audit found 608 high-sky matches above 0.96. The dominant mappings were 2→3 at 98.8%, 3→2 at 98.4%, 5→6 at 93.9%, and 6→5 at 79.9%. V3 failed the 90% requirement for affected classes.

The same brightness threshold flags **424 of 14,736 test images** (2.88%). A high border mean by itself is insufficient evidence of the copy-and-label corruption seen in the training examples.

At 32 px, 6,297 clean pairs cleared the cosine filter, but only 86 had corroborating full-resolution alignment or a blur fit. Among those 86, 37 share a label. V1 removes 25 degraded members of corroborated conflicts. The visibly blurred `train_02011` matches `train_00503` with cosine 0.97988 and its aligned MAE drops from 0.05317 to 0.03522 when the sharper source is smoothed. Unresolved label conflicts remain in V1.

| Variant | Rows | Source |
|---|---:|---|
| [V1](../label_fix/V1.csv) | 3,303 | Clean-sky rows after the degradation audit |
| [V2](../label_fix/V2.csv) | 3,911 | V1 plus the 608 relabeled high-sky matches |
| V3 | — | Mapping did not pass the consistency requirement |

H1's original-label OOF weighted F1 is **0.76913 clean / 0.89773 high-sky** across five folds. H2's is **0.78891 clean / 0.92553 high-sky** across its three completed folds. The original H2 fold-0 model scores **0.81569** on the 668 clean V1 holdout rows for Step 3. The comparison excludes V2 rows whose matched source is on fold 0 to avoid training on a copy of a held-out image.

[Detailed audit](../label_fix/AUDIT.md) · [High-sky match examples](../haseeb/high_sky_vs_clean_matches.png) · [Conflicting clean pairs](../haseeb/clean_conflicting_dups.png)

Audit work ran on CPU. Immediately before Step 3, Kaggle showed **19.99 GPU hours used and 10.01 remaining**, while the earlier H2 fold 1 was still running. The ranked candidates remain BL10, BL11, and standalone SwinV2 until the clean-label models produce validated files.

## Step 3 · Verified startup

The live notebook log confirms V1 on T4 0 with **2,635** training rows and V2 on T4 1 with **3,018**. Both use seed 2627, 22 scheduled epochs, and the same **668** clean holdout IDs. The ranked CSV list above remains current while training runs.

Both workers passed the epoch-2 collapse guard at the original learning rate. V1 logged training loss 1.24575 and accuracy 61.63%. V2 logged training loss 1.20349 and accuracy 62.99%. Selection uses clean holdout F1 after both models finish.

## New teammate runs and updated CLEAN decision

| Run | Weighted F1 recomputed from saved OOF | Summary unbiased OOF | Test agreement with H1 |
|---|---:|---:|---:|
| 04 · ConvNeXt-Base | 0.75161 | 0.75366 | 89.28% |
| 06 · ConvNeXt-S with independent pseudo-labels | 0.77799 | 0.78019 | 89.83% |
| 07 · SwinV2-B with independent pseudo-labels | 0.76188 | 0.76099 | 88.31% |

All three saved OOF scores exactly reproduced the summaries' raw `oof_weighted_f1` entries. The rounded values supplied in the task refer to the separate unbiased scores. Each test array passed the 14,736 × 10 shape, finiteness, nonnegativity, and probability sum checks. The bundles have no test-ID sidecars. Their agreement with H1 supports the expected sample order, and the output CSVs were independently checked against the canonical IDs.

1. [BL12](submissions/submission_BL12.csv) gives 25% each to runs 06 and 07, H1's five-fold mean, and H2's three-fold mean.
2. [BL13](submissions/submission_BL13.csv) adds run 04 and gives all five members 20% each.

Both exports use raw probability arrays and zero class offsets or multipliers. The Kaggle comparison remains on its original version. Only the local result collector changed. At this check the account had **20.96 GPU hours used and 9.04 remaining**. V1 is preferred unless V2 leads it by at least 0.005. I use a 0.005 absolute gain above the rounded H2 reference of 0.8157 as the practical threshold for a clear improvement. CLEAN waits for the outcome and an updated budget report.

## Comparison worker and H2 fold 1 checks

- The comparison uses **22 scheduled epochs** for each worker. Both logged epoch 22. After that, the worker runs dihedral8 inference on the holdout and all 14,736 test images without printing another epoch row. V1's silence is consistent with this inference stage. Kaggle reports the original comparison commit as running.
- Worker stdout and stderr go to `V1/run.log` and `V2/run.log`. The parent writes each exit code to `metrics.json` and prints the tail of failed worker logs when both processes exit. The comparison training path saves epoch history and predictions. It has no model checkpoint to resume. The existing comparison will run through inference without a restart.
- The older [H2 fold 1](https://www.kaggle.com/code/youssefrabie22/an2dl-final-investment-fold1) finished its **22 configured epochs** with exit code 0. Its exported 14,736 × 10 test-probability array, exact test ID order, and CSV were verified. Held-out dihedral8 weighted F1 was **0.78881** and H1 test agreement was **90.21%**. The account showed **23.24 GPU hours used and 6.76 remaining** at this check.

## H2 four-fold update

- [H2_4f](submissions/submission_H2_4f.csv) gives equal weight to H2 folds 0, 1, 2, and 4. Every fold's array, validation IDs, and test order passed rechecks. Fold 1 test probabilities have SHA-256 `c624f38e04d11a72d7e32cf669d22a11896d585c638db41b53296c62498db290`.
- [BL11b](submissions/submission_BL11b.csv) substitutes H2_4f into the original equal-weight BL11 ensemble. It changes 113 of 14,736 labels relative to BL11. Both new CSVs passed validation and use no class offsets.

BL11b is the first unscored comparison against the reported 0.8483 BL11 result, followed by BL12 and BL13. The comparison notebook remains on version 1 in inference. No leaderboard entries were made by the runner.

## Comparison launch

[Private dual-T4 notebook](https://www.kaggle.com/code/youssefrabie22/an2dl-final-phase-comparison) version 1 committed.

Kaggle GPU quota at this check was **20.00 used and 10.00 remaining**.

## Step 3 · Clean-label fold-0 comparison

The existing H2 fold-0 model scored **0.81569** weighted F1 on the same 668 V1 holdout rows.

| Variant | Training rows | Clean fold-0 dihedral8 weighted F1 |
|---|---:|---:|
| [V1](submissions/submission_CLEAN_V1_fold0.csv) | 2635 | 0.80260 |
| [V2](submissions/submission_CLEAN_V2_fold0.csv) | 3018 | 0.80815 |

Neither model reached **0.8207**, the prespecified practical threshold for a clear gain over 0.8157. CLEAN remains stopped.

V2 beat V1 by **0.00555** and trailed the original H2 reference by **0.00754**. Both workers completed all 22 epochs, wrote their test arrays, and exited with code 0. V1's silent interval was followed by successful inference and output. The 6.21 remaining hours would cover about two single-fold H2 runs at the observed 2.3–2.6 hours each. The baseline gate rules out a CLEAN launch in this phase.

### Ranked unscored candidates

1. [BL11b](submissions/submission_BL11b.csv)
2. [BL12](submissions/submission_BL12.csv)
3. [BL13](submissions/submission_BL13.csv)

Kaggle GPU quota at this check was **23.79 used and 6.21 remaining**.

## CPU exports and post-run GPU budget

- [V1 fold 0](submissions/submission_V1_f0.csv) and [V2 fold 0](submissions/submission_V2_f0.csv) were regenerated from the downloaded dihedral8 test arrays. Both match the corresponding Kaggle CSV checksums and the canonical order of all 14,736 test IDs.
- [BL14](submissions/submission_BL14.csv) gives 20% each to H1's five-fold mean, H2_4f, Haseeb ConvNeXt-S, Haseeb SwinV2, and V2 fold 0. It uses zero class offsets and changes 353 labels relative to BL11b.
- H2 fold 4 alone scored 0.8295 on the public leaderboard, as reported by the user. The clean fold-0 comparison used 668 validation rows, and the reference H2 was trained on more rows. The measured gaps do not establish that the cleaning approach is worse. CLEAN remains on hold.

| Completed job | 22-epoch training | Logged wall time including inference and setup |
|---|---:|---:|
| V1 and V2 on two T4s | 1.23 h / 1.48 h | 2.23 h |
| H2 fold 1 | 1.68 h | 2.37 h |
| H2 fold 4 | 1.63 h | 2.28 h |

Kaggle confirms both recent jobs completed. The refreshed meter shows **23.79 hours used, 6.21 hours remaining, and 0.00 hours reserved**. Budget about **2.3–2.4 hours per standard H2 fold** and **2.4–2.6 hours wall time for a two-fold batch** with one fold per T4. The remaining budget should cover two such batches if runtime and metering match the observed jobs. No GPU jobs or leaderboard submissions were started for this update.

## BL15 and V1 fold expansion

The user reported **BL14 0.8493**, **V1 fold 0 0.8327**, **V2 fold 0 0.8248**, and **H2 fold 4 0.8295** on the public leaderboard. The experiment now uses V1 based on that leaderboard evidence.

[BL15](submissions/submission_BL15.csv) replaces V2 fold 0 in BL14 with V1 fold 0. It gives 20% each to H1, H2_4f, Haseeb ConvNeXt-S, Haseeb SwinV2, and V1 fold 0, with zero offsets. All 14,736 test IDs passed validation. BL15 changes 284 predictions versus BL14.

The saved grouped plan has 2,654 V1 training rows for fold 2 and 2,646 for fold 3, the two largest remaining training partitions. Exact-pixel groups are disjoint between training and holdout in both partitions. The new session assigns one fold to each T4 and uses the same 22-epoch recipe, collapse guard, and dihedral8 inference. Starting quota was **6.21 hours remaining**. No leaderboard submissions were made.

## V1-Folds launch

[Private dual-T4 notebook](https://www.kaggle.com/code/youssefrabie22/an2dl-v1-additional-folds) version 1 completed. Kaggle derived its slug from the title. The outputs were downloaded directly from the verified commit.

## V1 three-fold mean and blends

Rebuilding BL11b reproduced every probability and argmax label exactly and matched the validated CSV checksum before any new exports were written. Both extra V1 folds finished all 22 epochs and exited with code 0. Their test arrays matched the checksums in each worker's metrics, and all 14,736 test IDs matched the canonical order.

| Prediction | Clean holdout weighted F1 | Test argmax agreement with H1 | Test argmax agreement with V1 fold 0 |
|---|---:|---:|---:|
| V1 fold 2 | 0.77927 (649 rows) | 89.74% | 89.69% |
| V1 fold 3 | 0.76208 (657 rows) | 90.00% | 89.71% |
| V1_3f | — | 91.27% | 93.59% |

- [V1_3f](submissions/submission_V1_3f.csv) averages V1 folds 0, 2, and 3.
- [BL17](submissions/submission_BL17.csv) gives the four BL11b members and V1_3f one fifth each.
- [BL18](submissions/submission_BL18.csv) adds V2 fold 0 as a sixth equal-weight member.

All exports use zero class offsets. No leaderboard submissions were made. Kaggle showed **25.69 hours used and 4.31 hours remaining** after the run.

## BL18 teacher and clean full-data quota check

[TEACHER_BUNDLE.npz](TEACHER_BUNDLE.npz) contains BL18 as the teacher, the five-fold H1 mean as the test-agreement reference, and the exact 14,736 IDs from the official sample. Both probability arrays have shape 14,736 × 10, are finite and nonnegative, and sum to one per row. H1 was rebuilt from all five checksum-verified folds and BL18 was rebuilt from its six constituent arrays. Both matched their saved arrays exactly. BL18 and H1 agree on 93.89% of test argmax labels.

The class cap of 1.5 yields exactly 5,250 unique pseudo-labels at cutoff **0.929903**, with counts by class 0–9 of **23, 651, 1,139, 643, 49, 653, 321, 265, 658, and 848**. Together with the 3,303 V1 rows, each seed would train on **8,553 rows** without a holdout. The [22-epoch notebook](../../notebooks/an2dl-v1-full-bl18.ipynb) is staged locally with the two requested seeds and the verified bundle.

Kaggle reports **25.69 of 30.00 GPU hours used, 4.31 remaining, and zero reserved**. The full set has 3.23× as many rows as the roughly 2,650-row V1 folds. Their measured median epoch times of 203–205 seconds imply about **11.0 minutes per epoch**. The earlier 9,578-row Colab T4 run suggests about **11.4 minutes per epoch** when scaled to this set. With 40 minutes for dihedral8 inference and a few minutes for setup, 22 epochs would take about **4.7–4.9 hours wall time** with both seeds training in parallel. This fits the session limit and exceeds the available quota. Dropping one seed would still leave one full epoch chain and inference.

At the current quota, **17 epochs across both T4s** is the proposed shorter schedule, estimated at **3.8–4.0 hours** before any collapse retry. The 22-epoch run was not launched. FULL_s2627, FULL_s4817, FULL_2s, and BL19 remain pending trained predictions. No leaderboard submissions were made.

Kaggle GPU quota at this check was **23.79 used and 6.21 remaining**.
