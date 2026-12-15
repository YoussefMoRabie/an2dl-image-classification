# AN2DL next phase

December 4 baseline from the team update is **E13 at 0.8743 public weighted F1**. The public leaderboard evaluation row count was not supplied. The December 4 update reports 14,736 test rows for submission. No new leaderboard entries were made.

## Input and compute checks

| Item | Status |
|---|---|
| December 4 trainer, kernel builder, cleaned metadata, and run outputs | The current workspace contains the earlier AN2DL code and artifacts. The specified `src/train.py`, `src/make_kernel.py`, `meta/train_list.csv`, `out/`, and `subs/` were not found in the workspace or targeted local search. |
| `an2dl-meta` and named E13 notebook outputs | The authenticated main account did not find them in search. Direct lookups under its namespace returned HTTP 403. The private owner or source location is needed. |
| Kaggle GPU quota | **25.69 hours used, 4.31 remaining, zero reserved**. No GPU work started. |

## Phase A · Provisional raw-image shift

Measured the official archive on CPU using all **4,328 raw train images** and **14,736 test images**. These are descriptive pixel statistics. They use no validation predictions, teacher outputs, or test labels. The raw training set includes rows the December 4 procedure later removed or relabeled.

YIQ hue is measured over pixels above `median(Y) + 0.05`. The minimum of 20 selected pixels skipped **1 train image and 2 test images**. Using a circular coordinate centered at the raw train mean angle of −37.23°, the raw train p01–p99 interval is **−156.40° to +63.31°**. **1,344 of 14,734 eligible test images (9.12%)** fall outside it, with 1,105 above and 239 below. The largest populated outside bins are +70° to +80° (202), +60° to +70° (144, counting only the part above the cutoff), and +120° to +140° (265 across two bins). The test distribution has both a broader middle and distinct tails. This threshold counts marginal hue outliers and does not estimate the fraction of test images that underwent a hue rotation. [Hue histograms](hue_angle_train_vs_test_raw_provisional.png)

| Measure | Raw train p10 / p50 / p90 (n=4,328) | Test p10 / p50 / p90 (n=14,736) |
|---|---:|---:|
| Luminance Laplacian variance | 0.00935 / 0.02475 / 0.08513 | 0.00322 / 0.01086 / 0.03452 |
| Outer 12-pixel border median | 0.12628 / 0.13099 / 0.28742 | 0.10069 / 0.12742 / 0.14985 |
| Outer 12-pixel border standard deviation | 0.04223 / 0.06546 / 0.11975 | 0.03206 / 0.05081 / 0.08655 |

Test median Laplacian variance is 56% lower and test median border standard deviation is 22% lower. About nine tenths of test images fall below a border median of 0.150. These test ranges define targets for measuring the exact augmentation's coverage. The current evidence cannot determine new operation probabilities or parameter ranges because the augmentation output distribution has yet to be measured. [Shift distributions](blur_background_noise_raw_provisional.png) · [Quantile data](shift_raw.json)

The requested 3,995-row comparison and 5,000+ draws from the real augmentation pipeline remain blocked on the December 4 files. The raw diagnostics and plots are kept under this report's artifact folder.

## Phase B · Checkpoints and shift benchmark

Checkpoint availability is unverified. Inaccessible outputs do not establish that checkpoints are absent. No trainer was changed. A model can supply a leakage-free benchmark only if neither its training nor any pseudo-label teacher in its ancestry saw the held-out rows or source groups. An E6 checkpoint using the shared r2 teacher does not establish that condition on its own. E13 full-data seeds cannot supply a held-out benchmark.

## Phases C–E · Gates

Phase C has no verified Phase B method or E13 weights. Phase D requires the exact recipe, preserved cleaned folds, and audited fold-local teachers before an honest comparison can start. Phase E has no newly validated ingredients. No candidate CSVs were created. The reported E13 CSV remains the strongest known scored candidate at 0.8743. Its local file and exact sample order have yet to be verified in this workspace.

## December 5 · Shared notebook recovery

Recovered **13 private notebook commits** from Mohab's account, covering E1–E8 and E10–E13. E13 has two notebooks. All code and experiment outputs are under [an2dl-dec4](../../an2dl-dec4/). E1 exposes two decoded image caches, which were omitted from the experiment download because the official image archive already exists locally. Kaggle did not enumerate the owner's private shares. The E9 URL remains unresolved, so this inventory cannot establish the status of E9 or unlisted shares. The shared [an2dl-meta](https://www.kaggle.com/datasets/mohabahmedbahnassy/an2dl-meta) is now downloadable. It has 3,995 rows, 799 per fold and zero source groups crossing folds.

| Run | Notebook KiB | Test arrays / MiB | OOF arrays / MiB | Populated OOF rows | Checkpoints | Output MiB |
|---|---:|---:|---:|---:|---:|---:|
| E1 ConvNeXt-S | 22.0 | 6 / 3.37 | 6 / 0.31 | 3,995 | 0 | 3.98 |
| E2 EfficientNetV2-S | 22.0 | 6 / 3.37 | 6 / 0.31 | 3,995 | 0 | 3.98 |
| E3 ConvNeXt-S pseudo | 22.2 | 6 / 3.37 | 6 / 0.31 | 3,995 | 0 | 3.98 |
| E4 ConvNeXt-B | 22.2 | 6 / 3.37 | 6 / 0.31 | 3,995 | 0 | 3.98 |
| E5 Swin-S | 22.2 | 6 / 3.37 | 6 / 0.31 | 3,995 | 0 | 3.98 |
| E6 ConvNeXt-S 320 | 22.2 | 6 / 3.37 | 6 / 0.31 | 3,995 | 0 | 3.98 |
| E7 Swin-B | 22.2 | 6 / 3.37 | 6 / 0.31 | 3,995 | 0 | 3.98 |
| E8 ConvNeXt-S 384 | 22.1 | 6 / 3.37 | 6 / 0.31 | 3,995 | 0 | 3.98 |
| E10 full seeds 0–1 | 22.8 | 3 / 1.69 | 0 / 0 | 0 | 0 | 1.92 |
| E11 full seeds 2–3 | 22.9 | 3 / 1.69 | 0 / 0 | 0 | 0 | 1.92 |
| E12 full Swin-S | 22.9 | 3 / 1.69 | 0 / 0 | 0 | 0 | 1.92 |
| E13 full seeds 0–1 | 22.9 | 3 / 1.69 | 0 / 0 | 0 | 0 | 1.92 |
| E13 full seeds 2–3 | 22.9 | 3 / 1.69 | 0 / 0 | 0 | 0 | 1.92 |

Test and OOF counts include the merged output alongside the per-fold or per-seed arrays. The five OOF index files per CV run are additional. Verified the test probabilities, pair/fold means, output CSV argmax labels and canonical 14,736-ID order for every recovered run. Verified each available OOF index array against the preserved fold positions. No OOF scores from historical pseudo-label runs are used here. [File inventory](dec4_notebook_inventory.json)

Both E13 notebook trainer cells match their published trainer outputs. [Recovered trainer](../../an2dl-dec4/src/train.py) · [E1 diff](e1-cnxs-vs-e13.diff) · [E6 diff](e6-cnxs320-pl2-vs-e13.diff)

The exact augmentation is `gpu_augment`, `photometric`, `hue_rotate`, and `gauss_blur` in the recovered trainer. All four functions are structurally identical across E1, E6, and E13. E1 used the output folder for its decoded cache. The newer trainer accepts optional model kwargs and layer-wise learning-rate decay, neither enabled in E13. Checkpoint export is already implemented behind `save_weights`, which was disabled in the recovered runs. The staged D1 enables it for both arms.

Rebuilt [b12_full4seeds_r5.csv](../../an2dl-dec4/subs/b12_full4seeds_r5.csv) from the four seed arrays and validated all 14,736 rows against the official sample. SHA-256 `57aa806b2fab92158b9e4ff3922d7e1c59cdab36e9fd25ee64998168a39ea168`. This is the highest-ranked existing candidate based on the reported 0.8743 public score. No submission was sent.

## December 5 · Augmentation measurements and proposal

Sampled the recovered augmentation function on CPU tensors at the original 256 px operation size, before mixup and model resizing. The same 5,120 source draws and RNG seed were used for the E13 and proposed settings. That sample was separate from the smaller draws used to choose settings. These are descriptive pixel statistics without validation labels or prediction scores.

| Metric | Filtered raw train (3,331) | Test (14,736) | Original E13 augment (5,120) | Proposed augment (5,120) |
|---|---|---|---|---|
| Laplacian variance, p10/p50/p90 | .00886 / .01826 / .03603 | .00322 / .01086 / .03452 | .00055 / .00473 / .01245 | .00289 / .01065 / .03316 |
| Border median, p10/p50/p90 | .12595 / .12945 / .13592 | .10069 / .12742 / .14985 | .07352 / .13175 / .18816 | .10510 / .12720 / .14952 |
| Border std, p10/p50/p90 | .04063 / .05696 / .09258 | .03206 / .05081 / .08655 | .02524 / .04658 / .09128 | .03273 / .05242 / .09515 |

The raw training filter is border median < 0.20. The original augmentation lowers the full Laplacian range too far and spreads the border median too widely. The proposed settings put all nine quantiles within 15% of test, with **10.11% maximum relative error**. This compares marginal pixel distributions. It does not measure leaderboard lift or guarantee matching joint distributions.

- Blur uses `blur_p=0.35` and sigmas **0.50, 0.75, and 1.10 px**. The implementation uses three independent draws at p/3, so at least one blur is applied about **31.1%** of the time.
- Gaussian noise standard deviation is **0.011 + 0.064 × U³**, where U is uniform on [0,1].
- The additive pedestal is uniform over **[−0.024, +0.016]**. Set the gain/gamma amplitude `color_aug` to **0.065**. Keep the existing hue, saturation, geometry and mixup settings.

[Before/after distributions](../../eda/d1_augmentation_cpu.png) · [Settings](d1_augmentation_settings.json) · [Numerical audit](dec5_augmentation_audit.json)

## December 5 · Hue tails

In the original circular coordinate, the filtered raw-train modes are near **+22.5°, +7.5°, and −142.5°** over 3,330 usable train images. The +70° to +80° window contains **202 of 14,734 usable test images** and six filtered train images. Its test peak is near +77.5°, about +55° from the main train mode. The +120° to +140° window contains **265 test images** and two filtered train images. Its peak is near +132.5°, about +110° from the main train mode.

A shifted-train mixture fitted on 10,313 unlabeled test angles preferred offsets of −150° and −90°. The two-offset fit scored 3.827 nats per image on the separate 4,421-angle subset, compared with 3.861 for one shift and 3.872 for a uniform broad component. These are density fits on unlabeled angles, independent of validation labels and model predictions. The two-shift fit assigns **0.42%** to the +70° to +80° window versus **1.37%** observed. It assigns **1.52%** to +120° to +140° versus **1.80%** observed. Fixed shifts can explain part of the outer tail, but the pair of windows does not establish a common fixed-offset correction.

On the newly recovered 3,995-row cleaned list, **1,276 of 14,734 usable test images (8.66%)** fall outside the circular train p01–p99 interval. [Cleaned hue histograms](../../eda/hue_angle_train_vs_test.png) · [Tail fit details](dec5_hue_tails.json)

## December 5 · D1 staged, no launch

[D1 notebook](../../an2dl-dec4/notebooks/an2dl-d1-honest-cv.ipynb) · [Private Kaggle metadata](../../an2dl-dec4/staged-d1/kernel-metadata.json)

The notebook preserves E13's model, 320 px input, 30 epochs and optimizer. Both arms use the proposed augmentation. One trains without pseudo-labels and the other takes fold-local r5 pseudo-labels. A fold keeps 3,196 labeled training rows and scores only the flagged evaluation rows, **599 in fold 0 and 600 in fold 1**. One T4 is assigned to each fold and the two arms run sequentially.

The notebook pins the recovered train-list checksum and checks group disjointness. It requires `pseudo_r5_honest_f0.npy`, `pseudo_r5_honest_f1.npy`, `honest_teacher_test_ids.csv`, and `honest_teachers.json` containing the fit IDs for every teacher ancestor. The currently shared `pseudo_r5.npy` is global and cannot authorize honest CV. The exact metadata input is already configured. The notebook stops before training if the separately verified fold-local bundle is absent.

Budget **1.9–2.2 hours of dual-T4 wall time** for both arms, or **3.8–4.4 T4 device-hours**. E6's comparable pseudo-label pair took about 1.16 hours including inference (106–111 seconds per training epoch), while the no-pseudo arm should spend about half as long in training, with the same inference work. The range leaves setup and checkpoint export margin. The current Kaggle meter reports **30.00 hours remaining, zero used and reserved**. No GPU work or leaderboard submission was launched.

## D1 redesign and shared metadata

The current three notebooks come from the E13 recipe. Recovered E-series notebook metadata identifies `mohabahmedbahnassy/my-dataset` and `mohabahmedbahnassy/an2dl-meta`. Each staged notebook attaches both and enables checkpoint saving. The current GPU meter shows **30.00 hours remaining and 0.00 reserved**.

`my-dataset` is an extracted copy of the competition archive by manifest comparison. After removing the wrapper folder `an2dl2627/`, all **19,066 paths and uncompressed sizes** match locally, including 4,328 train PNGs, 14,736 test PNGs and two CSVs. Both manifests total **2,689,410,959 bytes**, with zero mismatches. I used Kaggle's file listing and downloaded no image payloads. Matching manifests do not establish an independent content checksum. [Manifest comparison](my_dataset_inventory_check.json)

| Pseudo file | Rows × classes | Retained at confidence ≥ 0.70 |
|---|---:|---:|
| `pseudo_e1.npy` | 14,736 × 10 | 13,694 |
| `pseudo_b1.npy` | 14,736 × 10 | 13,515 |
| `pseudo_r2.npy` | 14,736 × 10 | 14,055 |
| `pseudo_r3.npy` | 14,736 × 10 | 14,098 |
| `pseudo_r4.npy` | 14,736 × 10 | 14,203 |
| `pseudo_r5.npy` | 14,736 × 10 | 14,369 |
| `pseudo_r6.npy` | 14,736 × 10 | 14,364 |

Every file has finite, nonnegative probabilities that sum to one per row. The additional r6 file is present in the shared dataset. The full-data D1 runs use r5 only.

| Metric, p10/p50/p90 | Raw train, border median < 0.20 (3,331) | Cleaned list (3,995) | Test (14,736) | Original augmentation (5,120) | Proposed augmentation (5,120) |
|---|---|---|---|---|---|
| Laplacian variance | .00886 / .01826 / .03603 | .00919 / .02540 / .09149 | .00322 / .01086 / .03452 | .00055 / .00473 / .01245 | .00289 / .01065 / .03316 |
| Border median | .12595 / .12945 / .13592 | .12620 / .13092 / .28907 | .10069 / .12742 / .14985 | .07352 / .13175 / .18816 | .10510 / .12720 / .14952 |
| Border std | .04063 / .05696 / .09258 | .04170 / .06187 / .12022 | .03206 / .05081 / .08655 | .02524 / .04658 / .09128 | .03273 / .05242 / .09515 |

The 3,995-row list retains relabeled bright images. Its upper tail therefore remains wider than the separate background-filtered raw cohort used to tune the proposed augmentation. These are descriptive pixel statistics that use no held-out labels or model scores.

### Staged jobs and estimated cost

| Job | Configuration | Dual-T4 wall estimate |
|---|---|---:|
| [D1-A versus D1-B](../../an2dl-dec4/notebooks/an2dl-d1-augmentation-cv.ipynb) | Original versus proposed augmentation. No pseudo-labels in either arm. Folds 0–1 with the same seeds 42–43, 320 px and 30 epochs. One fold per T4, with the arms sequential in the same commit. | 1.4–1.6 h |
| [D1 full, seed slots 0–1](../../an2dl-dec4/notebooks/an2dl-d1-full-r5-s01.ipynb) | 3,995 cleaned rows plus global r5 sampling, proposed augmentation, seed 42 on T4 0 and seed 43 on T4 1. | 1.4–1.6 h |
| [D1 full, seed slots 2–3](../../an2dl-dec4/notebooks/an2dl-d1-full-r5-s23.ipynb) | Same full-data recipe with seeds 44–45, one on each T4. | 1.4–1.6 h |

Budget **4.2–4.8 Kaggle session-hours** across the three commits, equivalent to **8.4–9.6 T4 device-hours**. The estimates use the recovered 1.39–1.43-hour E13 seed-pair runs and allow for saving weights. Concurrent commits may reduce elapsed time without reducing aggregate session time.

Leakage check for the redesigned CV. Both arms exclude the held-out source groups and use no pseudo-labels. The notebook verifies the identical fold positions and scores only flagged rows, 599 in fold 0 and 600 in fold 1. It exports weighted F1 per fold and pooled on all 1,199 rows, with per-class support and paired F1 differences. A CPU dry run confirmed the row filtering and scoring logic on synthetic predictions. The full-data runs have no holdout metric. The local collector checks the four new seed outputs and stages `d1_full4seeds_r5_newaug.csv` and `d1_e13_full8seeds_blend.csv` once predictions are available.

The redesigned notebooks use no pseudo-labels for CV and global r5 for full-data training.

## Authorized D1 launches

Kaggle accepted [D1-A versus D1-B](https://www.kaggle.com/code/youssefrabie22/an2dl-d1-augmentation-cv) v1 and [D1 full, seed slots 0–1](https://www.kaggle.com/code/youssefrabie22/an2dl-d1-full-r5-s01) v1. The second full-data commit hit the two-active-session limit before receiving a version. The collector will attempt its first commit when a slot is released. The launch quota was **30.00 hours remaining**. Both full-data packages are pinned to `pseudo_r5.npy`. Neither CV arm uses pseudo-labels.

The third authorized commit was accepted as version 1. [Kaggle notebook](https://www.kaggle.com/code/youssefrabie22/an2dl-d1-full-r5-s23)

The CV output and the first full-data seed pair have been downloaded. Seeds 42 and 43 passed the ID-order, probability, checkpoint and submission checks, with 98.62% and 98.57% test-label agreement with E13. The exact version of the final seed pair remains queued. Kaggle reported 2.74 hours used and 27.26 hours remaining at 05:54 CET on December 5.

## D1 completion and decision rules

Leakage check. Both arms trained with no pseudo-labels and excluded the designated validation fold's source groups. The held-out positions and flagged evaluation masks were independently verified.

| Eval split | Rows | D1-A weighted F1 | D1-B weighted F1 | B − A | Decision |
|---|---:|---:|---:|---:|---|
| 0 | 599 | 0.86415 | 0.85153 | -0.01262 | A leads |
| 1 | 600 | 0.81554 | 0.82725 | +0.01171 | B leads |
| pooled | 1199 | 0.83968 | 0.83915 | -0.00052 | Tie |

| Class | Pooled support | D1-B minus D1-A F1 |
|---|---:|---:|
| 0 | 73 | -0.04053 |
| 1 | 125 | +0.00625 |
| 2 | 177 | -0.00046 |
| 3 | 137 | -0.00169 |
| 4 | 22 | +0.01993 |
| 5 | 140 | +0.00425 |
| 6 | 123 | -0.00272 |
| 7 | 178 | +0.00072 |
| 8 | 97 | +0.00000 |
| 9 | 127 | +0.00818 |

The four full-data seeds used global r5 and have no held-out score.

- Seed 42 agrees with E13 on 98.62% of 14,736 test rows.
- Seed 43 agrees with E13 on 98.57% of 14,736 test rows.
- Seed 44 agrees with E13 on 98.55% of 14,736 test rows.
- Seed 45 agrees with E13 on 98.43% of 14,736 test rows.

An absolute pooled CV difference below 0.005 is a tie. The original and proposed augmentations tied. Treat public leaderboard differences below 0.003 as a tie and retain E13 as the reference unless a candidate leads by at least 0.003. Every full-data seed cleared the required 88% agreement with E13.

Both CSVs were validated against the official sample with equal seed weights and zero class offsets.

- d1_full4seeds_r5_newaug.csv changes 123 of 14,736 predictions versus B12 (0.83%).
- d1_e13_8model_blend.csv changes 60 of 14,736 predictions versus B12 (0.41%).

### Recommended submission order

1. The eight-model blend keeps half the weight on E13 and changes the fewest B12 predictions. [D1 + E13 eight-model blend](../../an2dl-dec4/subs/d1_e13_8model_blend.csv)
2. The four-seed D1 blend isolates the augmentation change at the same r5 round and seed count. [D1 four-seed r5](../../an2dl-dec4/subs/d1_full4seeds_r5_newaug.csv)

Kaggle quota after collection was 4.08 used and 25.92 remaining. No leaderboard submission was made.

## Public leaderboard update and Mohab’s average

The team reported **0.8713** for D1 four-seed r5 and **0.8732** for the eight-model blend. E13 scored **0.8743**. The proposed augmentation is dropped. Mohab’s plain average scored **0.8752**, its class-0 ×2 version **0.8769**, its class-0 ×3 version **0.8767**, and the standalone four-seed EfficientNetV2-M **0.8736**.

Kaggle’s submission descriptions identify four run groups in the 0.8752 average: E13 ConvNeXt-Small (four r5 seeds), ConvNeXt-Small with more pseudo-labels (two r6 seeds), ConvNeXt-Small with DINOv3 weights (two r6 seeds), and EfficientNetV2-M (two r6 seeds). The exact averaging weights and the three r6 probability outputs are pending. The shared `pseudo_r7.npy` disagrees with the plain average on 58 argmax predictions.

The downloaded plain and class-0 reference CSVs match the official sample’s 14,736 test IDs in order. The plain average predicts class 0 on 604 rows (4.10%), compared with 183 of 3,995 cleaned training rows (4.58%). The ×2 version changes 87 labels relative to the plain average. EM remains pending until the original probability matrix can be verified.

## Phase 0 — Recovered r6 and r7

Recovered the probabilities by taking square roots and renormalizing each row. Squaring and renormalizing reproduced the shared inputs within 1e-12 after normalization. The r7 argmax agrees with Mohab’s 0.8752 average on **14,678/14,736 (99.61%)** and with the 0.8769 class-0 ×2 submission on **14,602/14,736 (99.09%)**. It matches all **14,736** labels in submission 59387831 (0.8747), described as 40% ConvNeXt-Small (four r5 seeds and four more-PL r6 seeds), 40% EfficientNetV2-M (four r6 seeds), and 20% ConvNeXt DINOv3. This establishes exact argmax agreement and identifies the likely mixture. The submitted CSV contains only labels.

## Phase 1 — Label shift

The original-image cohort contains **2,998** rows after excluding all 997 rows marked is_high from the 3,995 cleaned rows. EM converged at absolute tolerance 1e-6 in 14 iterations for r7 and 10 for E13. Priors below are percentages. [Saerens et al.](https://doi.org/10.1162/089976602753284446)

| Class | Cleaned prior | Original prior | r7 EM prior | r7 weight | E13 EM prior | E13 weight | D1-A EM raw | D1-A EM calibrated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4.58 | 6.10 | 3.78 | 0.618 | 3.99 | 0.654 | 3.21 | 6.68 |
| 1 | 7.83 | 10.44 | 10.50 | 1.005 | 10.66 | 1.021 | 9.93 | 9.66 |
| 2 | 18.75 | 14.91 | 15.53 | 1.041 | 15.44 | 1.036 | 15.37 | 14.68 |
| 3 | 15.04 | 11.41 | 11.65 | 1.021 | 11.63 | 1.019 | 12.12 | 10.77 |
| 4 | 1.40 | 1.87 | 2.85 | 1.523 | 2.49 | 1.331 | 3.67 | 2.55 |
| 5 | 14.49 | 11.54 | 11.68 | 1.012 | 11.50 | 0.996 | 10.64 | 11.89 |
| 6 | 12.79 | 10.27 | 10.72 | 1.043 | 10.76 | 1.048 | 10.82 | 10.40 |
| 7 | 11.14 | 14.84 | 14.84 | 1.000 | 15.05 | 1.014 | 16.18 | 14.92 |
| 8 | 6.03 | 8.04 | 7.99 | 0.994 | 8.00 | 0.995 | 7.77 | 8.28 |
| 9 | 7.93 | 10.57 | 10.48 | 0.991 | 10.48 | 0.991 | 10.29 | 10.16 |

The calibration fit used 1,199 flagged OOF rows from D1-A. Each prediction came from a model that excluded the corresponding fold groups and trained without pseudo-labels. A temperature of 0.87917 and ten centered biases reduced in-sample OOF NLL from 0.48300 to 0.46667. Applying them to D1-A test probabilities moved class 0 by **+3.47 percentage points**, reversing the weight from 0.526× to 1.095×. This sensitivity and the public evidence for increasing class 0 favor leaving r7 unchanged for pseudo-label training. The calibration parameters were used only for D1-A.

| Export | Labels changed vs r7 | Departures by class 0–9 | Arrivals by class 0–9 | Overlap with Mohab’s ×2 edits | Differences vs ×2 |
|---|---:|---|---|---:|---:|
| [r7 plain](../../an2dl-dec4/subs/r7_plain.csv) | 0 | — | — | 0 | 134 |
| [r7 full EM](../../an2dl-dec4/subs/r7_em.csv) | 101 | 68, 5, 0, 10, 0, 0, 1, 6, 7, 4 | 0, 7, 7, 4, 23, 11, 6, 40, 3, 0 | 11 | 217 |
| [r7 half EM](../../an2dl-dec4/subs/r7_em_half.csv) | 40 | 24, 3, 0, 3, 0, 0, 1, 4, 3, 2 | 0, 1, 4, 2, 10, 4, 3, 16, 0, 0 | 7 | 160 |

The overlapping rows received different replacement labels in every case. All three exports matched official test ID order and contain 14,736 finite, normalized prediction rows before argmax.

The rotation benchmark is queued as a private Kaggle commit, version 1. Its two folds run independently while the duplicate audit uses only CPU. [Rotation benchmark](https://www.kaggle.com/code/youssefrabie22/an2dl-r7-rotation-audit)


## Phase 2 — CPU duplicate audit

Exhaustive grayscale screening found 10,181 candidate pairs. The follow-up used D1-A fold-0 ConvNeXt pooled features averaged over eight views on CPU. Both descriptors had to exceed 0.97 cosine.

- Test-to-test screening yielded **655 pairs**, **18 groups**, and **150 test images**. Similar centered galaxies can pass both cosine tests, so these are candidate near-duplicates. Group averaging changes one EM label. [r7 EM dedup](../../an2dl-dec4/subs/r7_em_dedup.csv)
- Train-to-test screening yielded **236 pairs** and **87 test IDs** with consistent train labels. The r7 argmax agrees on all 87 IDs and all 236 pairs. The train-match override produces the same labels as r7 EM. [r7 EM with train matches](../../an2dl-dec4/subs/r7_em_train_matches.csv)
- Examples from both match types. [Test–test 1](../../eda/r7_test_test_1.png), [test–test 2](../../eda/r7_test_test_2.png), [test–test 3](../../eda/r7_test_test_3.png), [train–test 1](../../eda/r7_train_test_1.png), [train–test 2](../../eda/r7_train_test_2.png), [train–test 3](../../eda/r7_train_test_3.png), [full pair list](r7_confirmed_pairs.csv)

Kaggle still showed the rotation benchmark queued after 90 minutes. A CPU fallback reuses the saved eight-view OOF probabilities and computes only the extra 45° and 22.5° views from the same frozen checkpoints. It saves each batch and checks the Kaggle status before each batch so it can stop when the GPU benchmark starts.


## Phase 3 — Rotation TTA

The Kaggle benchmark was still unavailable. On the same 1,199 flagged rows, D8 uses the saved AMP probabilities, and the extra views were computed in FP32 on CPU. Both frozen D1-A models excluded their validation groups and trained without pseudo-labels.

| Views | Pooled weighted F1 | Per-class F1 (0–9) |
|---|---:|---|
| 8 | 0.83968 | 0.4587, 0.9000, 0.9176, 0.8997, 0.8372, 0.8614, 0.7642, 0.7453, 0.9215, 0.9453 |
| 16 | 0.84254 | 0.4685, 0.8992, 0.9171, 0.8973, 0.8372, 0.8667, 0.7724, 0.7480, 0.9271, 0.9490 |
| 32 | 0.84087 | 0.4685, 0.8992, 0.9171, 0.8942, 0.8372, 0.8625, 0.7724, 0.7480, 0.9223, 0.9449 |

Selected **8 views**. Extra views require at least +0.003 pooled weighted F1 with every class within 0.01 of D8 F1.



## Phase 4 — r7 students

Before launching the sweep Kaggle reported 25.92 GPU hours free, 4.08 used, and 0.00 reserved.
The four notebooks have 3.5-hour time limits, for a 14-hour maximum across student jobs. They use the original E13 augmentation, unchanged sharpened r7, all 3,995 cleaned rows, and saved EMA weights.

- an2dl-r7-cnxs-s01 v1. [Kaggle notebook](https://www.kaggle.com/code/youssefrabie22/an2dl-r7-cnxs-s01)

## Queue update — December 5, 19:41 CET

Kaggle acknowledged the user’s cancellation of Rotation Audit v1. The original ConvNeXt-Small r7 S01 v1 remains queued. The quota meter reported **25.92 GPU hours left**, **4.08 used**, and **0.00 reserved**. The local automatic launcher was paused to preserve the revised queue instructions.

Kaggle retired P100 access and automatically switches legacy P100 requests to T4×2. A P100 relaunch and a P100 seed-0 race cannot be started there. Two private launch packages were staged locally for a compatible CUDA host. The AMP rotation benchmark runs the two folds in sequence with batch size 16. The second package trains only seed slot 0 (RNG seed 42). Both passed syntax checks. No replacement GPU job was launched. [Kaggle announcement](https://www.kaggle.com/discussions/product-announcements/735239) · [Single-GPU rotation](../../an2dl-dec4/notebooks/an2dl-r7-rotation-audit-single.ipynb) · [Single-GPU seed 0](../../an2dl-dec4/notebooks/an2dl-r7-cnxs-s0-single.ipynb)

Both requested CSVs were independently validated against the official sample’s 14,736 unique IDs in order. The full EM file changes 101 labels compared with plain r7. No submission was made. [Plain r7](../../an2dl-dec4/subs/r7_plain.csv) · [Full EM](../../an2dl-dec4/subs/r7_em.csv)

## Class-0 multiplier check — CPU only

D1-A trained without pseudo-labels and excluded the groups in its validation fold. The check used all 1,199 flagged OOF rows (599 from fold 0 and 600 from fold 1). The multiplier was applied to class 0 before argmax. No leaderboard results entered the selection.

The r7 EM weights for labels 0–9 are **0.618499, 1.005331, 1.041331, 1.021283, 1.523068, 1.012179, 1.043475, 0.999726, 0.993762, 0.990919**.

| Baseline split | Class-0 precision | Class-0 recall | Class-0 F1 | Predicted class-0 share | True class-0 share |
|---|---:|---:|---:|---:|---:|
| Fold 0 | 0.73684 | 0.37838 | 0.50000 | 3.17% (19/599) | 6.18% (37/599) |
| Fold 1 | 0.64706 | 0.30556 | 0.41509 | 2.83% (17/600) | 6.00% (36/600) |
| Pooled | 0.69444 | 0.34247 | 0.45872 | 3.00% (36/1,199) | 6.09% (73/1,199) |

| Class-0 multiplier | Fold 0 weighted F1 | Fold 1 weighted F1 | Pooled weighted F1 |
|---|---:|---:|---:|
| 0.50 | 0.86085 | 0.81351 | 0.83696 |
| 0.75 | 0.86185 | 0.81702 | 0.83926 |
| 1.00 | 0.86415 | 0.81554 | 0.83968 |
| 1.25 | 0.86108 | 0.81891 | 0.83982 |
| 1.50 | 0.86258 | 0.81753 | 0.83992 |
| **2.00** | **0.86554** | **0.82181** | **0.84351** |
| 2.50 | 0.86625 | 0.82041 | 0.84314 |
| 3.00 | 0.86834 | 0.81626 | 0.84209 |

| Weighted F1 gain of 2× over 1× | Point gain | Paired 90% bootstrap interval |
|---|---:|---:|
| Fold 0 | +0.00139 | [−0.00703, +0.01110] |
| Fold 1 | +0.00627 | [−0.00136, +0.01531] |
| Pooled | +0.00383 | [−0.00202, +0.01070] |

The 1,000 percentile bootstrap draws resampled source groups within folds, using the same draw for both multipliers. Each flagged group contributed one row. The same pooled-selected multiplier was held fixed for all intervals, so the intervals describe uncertainty conditional on that selection.

D1-A bias-corrected temperature scaling used one temperature (0.87917) and ten centered class biases. In-sample OOF NLL moved from 0.48300 to 0.46667. On D1-A’s own test probabilities, the class-0 EM prior moved from **3.21% to 6.68%**, against the same **6.10%** source prior. Its EM weight flipped from **0.526× to 1.095×**. This demonstrates sensitivity to probability calibration and does not establish a 2× multiplier for r7.

The 2× boost led pooled OOF by point estimate, but both fold intervals include zero. The boost fails the prespecified OOF gate and no class-0 CSV was exported. No Kaggle jobs or submissions were changed.

- 20:57 CET · an2dl-r7-cnxs-s01 QUEUED | an2dl-r7c0-cnxs-s23 QUEUED | an2dl-r7c0-effv2m waiting for a slot · 25.92 GPU hours left

## Corrected r7 decision and new student queue

The new recipe applies a **2× class-0 multiplier** to the recovered r7 teacher before sharpening and uses **16 inference views** for the corrected students. The CPU TTA comparison gave +0.00286 pooled weighted F1 and a worst class decrease of 0.00239 versus D8. The earlier threshold was +0.003. This is a deliberate override for the new jobs. Raw EM and dedup variants are out of the submission shortlist.

- The validated class-0 export changes **101** of 14,736 labels versus r7 plain and **61** versus Mohab’s 0.8769 class-0 export. [r7 2× CSV](../../an2dl-dec4/subs/r7_c0x2.csv)
- Sharpened teacher class-0 argmax share moved from **599/14,736 (4.06%)** to **700/14,736 (4.75%)**. At the training cutoff of 0.70, eligible pseudo-labels moved from **14,300** to **14,274**, including **536** to **625** for class 0. Without sharpening, the confidence counts were 13,399 and 13,340.
- The corrected file was uploaded as version 1 of a **private companion metadata dataset** because the original shared metadata belongs to Mohab. The downloaded file exactly matched the local bytes. SHA-256 is `0dd500bb527394773639682f4b1f88062cef4ba2de20973ca2bd5932613ad6d3`. Both new notebooks mount the companion and Mohab’s original data and metadata. [Private teacher dataset](https://www.kaggle.com/datasets/youssefrabie22/an2dl-r7c0-meta)
- The original ConvNeXt-S S01 remains the unmodified plain-r7 D8 control. The new ConvNeXt-S uses seed slots 2 and 3 (RNG seeds 44 and 45). The EfficientNetV2-M uses RNG seeds 42 and 43. Both keep original E13 augmentation, use 16 views, and save EMA weights. [S01 control](https://www.kaggle.com/code/youssefrabie22/an2dl-r7-cnxs-s01) · [Corrected ConvNeXt-S](https://www.kaggle.com/code/youssefrabie22/an2dl-r7c0-cnxs-s23)
- FINAL averages each corrected architecture’s accepted seeds, then gives equal weight to the available architecture means and plain r7. The plain-r7 control is excluded from that blend. The boost is applied after averaging. Any included corrected seed reaching 5.5% class-0 argmax share triggers a conservative **1.5×** multiplier, recorded in the report and selection file even though the requested export is named `FINAL_c0x2.csv`.
- Selection order is the best available boosted FINAL, or r7 2× while no corrected student has finished, followed by Mohab’s scored **0.8769** export as a hedge. No submissions were made.

- 21:28 CET · an2dl-r7-cnxs-s01 QUEUED | an2dl-r7c0-cnxs-s23 QUEUED | an2dl-r7c0-effv2m waiting for a slot · 25.92 GPU hours left

- 21:58 CET · an2dl-r7-cnxs-s01 QUEUED | an2dl-r7c0-cnxs-s23 QUEUED | an2dl-r7c0-effv2m waiting for a slot · 25.92 GPU hours left

- 22:29 CET · an2dl-r7-cnxs-s01 QUEUED | an2dl-r7c0-cnxs-s23 QUEUED | an2dl-r7c0-effv2m waiting for a slot · 25.92 GPU hours left

- 23:00 CET · an2dl-r7-cnxs-s01 QUEUED | an2dl-r7c0-cnxs-s23 QUEUED | an2dl-r7c0-effv2m waiting for a slot · 25.92 GPU hours left

- 23:30 CET · an2dl-r7-cnxs-s01 QUEUED | an2dl-r7c0-cnxs-s23 QUEUED | an2dl-r7c0-effv2m waiting for a slot · 25.92 GPU hours left

- 00:00 CET · an2dl-r7-cnxs-s01 QUEUED | an2dl-r7c0-cnxs-s23 QUEUED | an2dl-r7c0-effv2m waiting for a slot · 25.92 GPU hours left

- 00:03 CET · an2dl-r7-cnxs-s01 RUNNING | an2dl-r7c0-cnxs-s23 QUEUED | an2dl-r7c0-effv2m waiting for a slot · 25.91 GPU hours left

- 00:34 CET · an2dl-r7-cnxs-s01 RUNNING | an2dl-r7c0-cnxs-s23 QUEUED | an2dl-r7c0-effv2m waiting for a slot · 25.40 GPU hours left

- 00:49 CET · an2dl-r7-cnxs-s01 RUNNING | an2dl-r7c0-cnxs-s23 RUNNING | an2dl-r7c0-effv2m waiting for a slot · 25.13 GPU hours left

- 01:20 CET · an2dl-r7-cnxs-s01 RUNNING | an2dl-r7c0-cnxs-s23 RUNNING | an2dl-r7c0-effv2m waiting for a slot · 24.10 GPU hours left


### Verified outputs after an2dl-r7-cnxs-s01

| Run | RNG seed | Agreement with plain r7 | Predicted class 0 | Included in FINAL |
|---|---:|---:|---:|---|
| an2dl-r7-cnxs-s01 | 42 | 98.42% | 4.10% | Control |
| an2dl-r7-cnxs-s01 | 43 | 98.29% | 4.05% | Control |

No corrected student has passed validation yet. The r7 2× export remains the first pick.

Queued an2dl-r7c0-effv2m version 1. [Private notebook](https://www.kaggle.com/code/youssefrabie22/an2dl-r7c0-effv2m)

- 01:25 CET · an2dl-r7-cnxs-s01 COMPLETE | an2dl-r7c0-cnxs-s23 RUNNING | an2dl-r7c0-effv2m QUEUED · 23.94 GPU hours left


### Verified outputs after the S01 verification and export

| Run | RNG seed | Agreement with plain r7 | Predicted class 0 | Included in FINAL |
|---|---:|---:|---:|---|
| an2dl-r7-cnxs-s01 | 42 | 98.42% | 4.10% | Yes |
| an2dl-r7-cnxs-s01 | 43 | 98.29% | 4.05% | Yes |
The an2dl-r7-cnxs-s01 seed mean predicts class 0 on 4.12% of the test set and agrees with plain r7 on 98.60%.

Equal-weight members are plain r7 and convnext_small.fb_in22k_ft_in1k. Each architecture contributes its mean of accepted seeds.
FINAL boost uses **2×** and changes **62** labels relative to FINAL plain. No included corrected run mean reached the 5.5% cap.
[FINAL plain](../../an2dl-dec4/subs/FINAL_plain.csv) · [FINAL with class-0 boost](../../an2dl-dec4/subs/FINAL_c0x2.csv)

- 01:32 CET · an2dl-r7-cnxs-s01 COMPLETE | an2dl-r7c0-cnxs-s23 RUNNING | an2dl-r7c0-effv2m QUEUED · 23.82 GPU hours left

### S01 interim exports and updated FINAL membership

S01’s equal-seed mean predicts class 0 on **4.12%** of test rows and agrees with teacher r7 on **98.60%**. Individual seed agreement and class-0 share appear above. Kaggle lists both saved checkpoints. Both interim CSVs independently match the 14,736 official IDs in order.

- [S01-only with class-0 2×](../../an2dl-dec4/subs/s01_r7_c0x2.csv)
- [S01 and teacher r7, equal weight, with class-0 2×](../../an2dl-dec4/subs/final_v1_c0x2.csv)

The updated FINAL includes S01. S23’s accepted seeds will join S01’s seeds in the ConvNeXt-S family when they finish. The EfficientNetV2-M family then receives the same weight as the ConvNeXt-S family and teacher r7. For corrected runs, the 5.5% threshold is evaluated on each run’s seed-mean argmax share. S23 versus S01 also changes seed pair and TTA, so the comparison cannot isolate the teacher change. No submission was made.


## D1-A class errors and crop screen

All 1,199 flagged OOF rows come from D1-A checkpoints that excluded the validation groups and trained without pseudo-labels.

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| 0 | 0.69444 | 0.34247 | 0.45872 | 73 |
| 1 | 0.86667 | 0.93600 | 0.90000 | 125 |
| 2 | 0.89305 | 0.94350 | 0.91758 | 177 |
| 3 | 0.85526 | 0.94891 | 0.89965 | 137 |
| 4 | 0.85714 | 0.81818 | 0.83721 | 22 |
| 5 | 0.90551 | 0.82143 | 0.86142 | 140 |
| 6 | 0.76423 | 0.76423 | 0.76423 | 123 |
| 7 | 0.71282 | 0.78090 | 0.74531 | 178 |
| 8 | 0.93617 | 0.90722 | 0.92147 | 97 |
| 9 | 0.93798 | 0.95276 | 0.94531 | 127 |

Confusion matrix with true class in the rows and predicted class in the columns.

| Class | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 25 | 2 | 6 | 10 | 1 | 4 | 0 | 23 | 1 | 1 |
| 1 | 1 | 117 | 1 | 2 | 0 | 0 | 0 | 4 | 0 | 0 |
| 2 | 1 | 2 | 167 | 1 | 0 | 2 | 4 | 0 | 0 | 0 |
| 3 | 1 | 3 | 0 | 130 | 0 | 0 | 1 | 2 | 0 | 0 |
| 4 | 0 | 0 | 0 | 2 | 18 | 1 | 0 | 0 | 0 | 1 |
| 5 | 0 | 5 | 3 | 2 | 0 | 115 | 4 | 11 | 0 | 0 |
| 6 | 0 | 0 | 9 | 5 | 0 | 0 | 94 | 14 | 1 | 0 |
| 7 | 8 | 5 | 0 | 0 | 0 | 4 | 20 | 139 | 2 | 0 |
| 8 | 0 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 88 | 6 |
| 9 | 0 | 0 | 1 | 0 | 1 | 1 | 0 | 1 | 2 | 121 |

Class 0 had 25 true positives and 48 misses. Misses went to class 7 (23), class 3 (10), class 2 (6), class 5 (4), class 1 (2), class 9 (1), class 8 (1), class 4 (1).

- 01:39 CET · an2dl-r7-cnxs-s01 COMPLETE | an2dl-r7c0-cnxs-s23 RUNNING | an2dl-r7c0-effv2m CANCEL_ACKNOWLEDGED · 23.71 GPU hours left

- 01:42 CET · S23 RUNNING | an2dl-r8-effv2m-crop RUNNING | an2dl-r8-cnxs-crop-balanced waiting | an2dl-r8-cnxs-multicrop waiting · 23.63 GPU hours left

### New teacher and crop queue

The newest shared file is `pseudo_r8.npy`. Its unsharpened probabilities reproduce the input after resharpening and are saved as `out/teacher_best.npy`. R8 predicts class 0 on **692 of 14,736 rows (4.70%)** and agrees with r7 on **14,627 rows (99.26%)**. The specified 2× correction before sharpening raises the argmax count to **827 (5.61%)** and retains **14,202** pseudo-labels at confidence ≥0.70. Each crop notebook pins the shared r8 file checksum and derives the sharpened corrected probabilities privately at runtime.

Kaggle acknowledged the cancellation of uncropped EfficientNetV2-M v1 and accepted the private central-75% replacement v1. The replacement uses the original E13 augmentation, RNG seeds 42 and 43, 320-pixel inputs, 16-view TTA, and saves EMA weights. ConvNeXt-S S23 continues unchanged. Kaggle reported **23.69 GPU hours remaining** before the new commit. [Crop EfficientNetV2-M](https://www.kaggle.com/code/youssefrabie22/an2dl-r8-effv2m-crop)

The balanced ConvNeXt-S will launch when a slot opens. Its labeled epoch list repeats classes 0 and 4 once, with the original 1:1 pseudo-to-labeled draw ratio retained. It uses the best cropped-only fraction from the honest CPU benchmark if available, or 75% if the slot opens first. The additional ConvNeXt-S multi-crop inference job is conditional on the selected crop reducing class-0 F1. No leaderboard submission was made.

- 02:09 CET · an2dl-r7-cnxs-s01 COMPLETE | an2dl-r7c0-cnxs-s23 RUNNING | an2dl-r7c0-effv2m CANCEL_ACKNOWLEDGED · 22.73 GPU hours left

- 02:12 CET · S23 RUNNING | an2dl-r8-effv2m-crop RUNNING | an2dl-r8-cnxs-crop-balanced waiting | an2dl-r8-cnxs-multicrop waiting · 22.62 GPU hours left

Queued an2dl-r8-cnxs-crop-balanced at 75%. [Private notebook](https://www.kaggle.com/code/youssefrabie22/an2dl-r8-cnxs-crop-balanced)


### Verified outputs after an2dl-r7c0-cnxs-s23

| Run | RNG seed | Agreement with plain r7 | Predicted class 0 | Included in FINAL |
|---|---:|---:|---:|---|
| an2dl-r7-cnxs-s01 | 42 | 98.42% | 4.10% | Yes |
| an2dl-r7-cnxs-s01 | 43 | 98.29% | 4.05% | Yes |
| an2dl-r7c0-cnxs-s23 | 44 | 98.16% | 4.63% | Yes |
| an2dl-r7c0-cnxs-s23 | 45 | 98.17% | 4.70% | Yes |
The an2dl-r7-cnxs-s01 seed mean predicts class 0 on 4.12% of the test set and agrees with plain r7 on 98.60%.
The an2dl-r7c0-cnxs-s23 seed mean predicts class 0 on 4.62% of the test set and agrees with plain r7 on 98.43%.
The S23 class-0 share is +0.50 percentage points relative to S01. The runs also differ in seed pair and inference TTA.

Equal-weight members are plain r7 and convnext_small.fb_in22k_ft_in1k. Each architecture contributes its mean of accepted seeds.
FINAL boost uses **2×** and changes **76** labels relative to FINAL plain. No included corrected run mean reached the 5.5% cap.
[FINAL plain](../../an2dl-dec4/subs/FINAL_plain.csv) · [FINAL with class-0 boost](../../an2dl-dec4/subs/FINAL_c0x2.csv)

- 02:28 CET · an2dl-r7-cnxs-s01 COMPLETE | an2dl-r7c0-cnxs-s23 COMPLETE | an2dl-r7c0-effv2m CANCEL_ACKNOWLEDGED · 22.11 GPU hours left


### Verified outputs after the final queue check

| Run | RNG seed | Agreement with plain r7 | Predicted class 0 | Included in FINAL |
|---|---:|---:|---:|---|
| an2dl-r7-cnxs-s01 | 42 | 98.42% | 4.10% | Yes |
| an2dl-r7-cnxs-s01 | 43 | 98.29% | 4.05% | Yes |
| an2dl-r7c0-cnxs-s23 | 44 | 98.16% | 4.63% | Yes |
| an2dl-r7c0-cnxs-s23 | 45 | 98.17% | 4.70% | Yes |
The an2dl-r7-cnxs-s01 seed mean predicts class 0 on 4.12% of the test set and agrees with plain r7 on 98.60%.
The an2dl-r7c0-cnxs-s23 seed mean predicts class 0 on 4.62% of the test set and agrees with plain r7 on 98.43%.
The S23 class-0 share is +0.50 percentage points relative to S01. The runs also differ in seed pair and inference TTA.

Equal-weight members are plain r7 and convnext_small.fb_in22k_ft_in1k. Each architecture contributes its mean of accepted seeds.
FINAL boost uses **2×** and changes **76** labels relative to FINAL plain. No included corrected run mean reached the 5.5% cap.
[FINAL plain](../../an2dl-dec4/subs/FINAL_plain.csv) · [FINAL with class-0 boost](../../an2dl-dec4/subs/FINAL_c0x2.csv)


### Final selection

1. [FINAL with class-0 boost](../../an2dl-dec4/subs/FINAL_c0x2.csv)
2. Mohab’s public 0.8769 class-0 file, submission 59387878. [Kaggle submissions](https://www.kaggle.com/competitions/an2dl2627/submissions)

Kaggle quota at collection was 7.89 hours used and 22.11 remaining. No submission was made.

### S23 validation and newest-teacher full-frame export

Both S23 probability arrays passed shape, finiteness, normalization, exact test ID order, and saved-configuration checks. Seed 44 predicts class 0 on **4.63%** and agrees with r7 on **98.16%**. Seed 45 predicts class 0 on **4.70%** and agrees on **98.17%**. The S23 seed mean predicts class 0 on **681/14,736 (4.62%)**, versus **607/14,736 (4.12%)** for S01, an increase of **0.50 percentage points**. The S23 mean agrees with teacher r7 on **14,504/14,736 (98.43%)**. Seeds and TTA differ between the runs as well as the pseudo teacher.

The S23 mean falls below 5.5%, so both exports use a 2× multiplier after averaging.

| Candidate | Construction | Labels changed vs final_v1_c0x2 |
|---|---|---:|
| [S23 class-0 export](../../an2dl-dec4/subs/s23_c0.csv) | S23 seeds 44 and 45 equally | 234 |
| [Full-frame family](../../an2dl-dec4/subs/full_family_c0.csv) | Equal weight for unsharpened r8, S01 mean, and S23 mean | 137 |

Both CSVs have the official 14,736 IDs in order. EffV2M crop and balanced ConvNeXt-S crop have moved to RUNNING. No submission was made.

### Teacher r8 agreement with the scored 0.8787 ensemble

Kaggle submission 59401409 is `avg_all_class0_x2.csv`. The downloaded labels match official test order. Plain recovered r8 agrees on **14,712/14,736 (99.84%)**, with 24 differences. Applying class-0 2× to r8 agrees on **14,582/14,736 (98.95494%)**, with 154 differences. `full_family_c0.csv` agrees on **14,561/14,736 (98.81%)**, with 175 differences. The scored reference is much closer to plain r8 than to r8 with another boost. Argmax agreement alone does not establish how the original probabilities were built or rank the unscored blends.

- 02:39 CET · S23 COMPLETE | an2dl-r8-effv2m-crop RUNNING | an2dl-r8-cnxs-crop-balanced RUNNING | an2dl-r8-cnxs-multicrop waiting · 21.74 GPU hours left

### Class-0 share matching supersedes fixed multipliers

The full-frame family averages plain recovered r8, the S01 seed mean, and the S23 seed mean equally. Applying a single **1.39925435×** class-0 multiplier after averaging yields exactly **689/14,736 (4.67562%)** class-0 predictions and differs from Mohab’s 0.8787 file on **136 rows**. The official sample IDs were independently checked in order. The earlier fixed-boost full-frame export is withdrawn from the shortlist. [Full-frame matched CSV](../../an2dl-dec4/subs/full_family_match.csv)

Both running crop commits use the pinned r8 file, unsharpen it, apply an additional **2×** class-0 multiplier, and sharpen it again for training. The live logs confirmed **14,202** retained pseudo-labels on both commits. Those training runs are unchanged. The collector will report the raw per-seed and per-run class-0 shares, then average the completed crop runs and the full-frame family 50/50 and choose a single final multiplier in [0.5, 3] to reach 689 rows.


### Current 50/50 full-frame and crop blend

The full-frame side averages teacher r8, an2dl-r7-cnxs-s01, an2dl-r7c0-cnxs-s23. The crop side averages an2dl-r8-effv2m-crop.

| Crop run | RNG seed | Class-0 share | Agreement with teacher r8 |
|---|---:|---:|---:|
| an2dl-r8-effv2m-crop | 42 | 4.95% | 97.38% |
| an2dl-r8-effv2m-crop | 43 | 5.09% | 97.43% |
| an2dl-r8-effv2m-crop | mean | 5.01% | 97.74% |

The combined blend uses one class-0 multiplier of **0.96337853×**, giving **689** class-0 rows (4.67562%). It differs from the scored reference on 157 labels.
[Matched full/crop blend](../../an2dl-dec4/subs/blend_fullcrop_match.csv)

- 03:09 CET · S23 COMPLETE | an2dl-r8-effv2m-crop COMPLETE | an2dl-r8-cnxs-crop-balanced RUNNING | an2dl-r8-cnxs-multicrop waiting · 20.77 GPU hours left


### Current 50/50 full-frame and crop blend

The full-frame side averages teacher r8, an2dl-r7-cnxs-s01, an2dl-r7c0-cnxs-s23. The crop side averages an2dl-r8-effv2m-crop.

| Crop run | RNG seed | Class-0 share | Agreement with teacher r8 |
|---|---:|---:|---:|
| an2dl-r8-effv2m-crop | 42 | 4.95% | 97.38% |
| an2dl-r8-effv2m-crop | 43 | 5.09% | 97.43% |
| an2dl-r8-effv2m-crop | mean | 5.01% | 97.74% |

The combined blend uses one class-0 multiplier of **0.96337853×**, giving **689** class-0 rows (4.67562%). It differs from the scored reference on 157 labels.
[Matched full/crop blend](../../an2dl-dec4/subs/blend_fullcrop_match.csv)

### EfficientNetV2-M crop completion and standalone export

The v1 log records all 30 distinct epochs for RNG seeds 42 and 43, worker exit codes `[0, 0]`, and no error markers. Final losses were 0.7714 and 0.7605. Kaggle lists both saved checkpoints, two test probability arrays, the official test IDs, histories, and the metrics output. Local verification passed exact ID order, shape, finiteness, and probability normalization.

| Candidate | Class-0 multiplier | Matched class-0 rows | Differences vs 0.8787 |
|---|---:|---:|---:|
| [Standalone cropped EfficientNetV2-M](../../an2dl-dec4/subs/effv2m_crop_match.csv) | 0.72057496× | 689/14,736 (4.67562%) | 322 |
| [50/50 full-frame + cropped EfficientNetV2-M](../../an2dl-dec4/subs/blend_fullcrop_match.csv) | 0.96337853× | 689/14,736 (4.67562%) | 157 |

Before matching, the EfficientNetV2-M seed mean predicts class 0 on 739/14,736 rows (5.01%) and agrees with plain r8 on 14,403/14,736 rows (97.74%). Balanced ConvNeXt-S will be added to the crop family after its outputs pass validation. No submission was made.


### Current 50/50 full-frame and crop blend

The full-frame side averages teacher r8, an2dl-r7-cnxs-s01, an2dl-r7c0-cnxs-s23. The crop side averages EfficientNetV2-M.

| Crop run | RNG seed | Class-0 share | Agreement with teacher r8 |
|---|---:|---:|---:|
| an2dl-r8-effv2m-crop | 42 | 4.95% | 97.38% |
| an2dl-r8-effv2m-crop | 43 | 5.09% | 97.43% |
| an2dl-r8-effv2m-crop | mean | 5.01% | 97.74% |

The combined blend uses one class-0 multiplier of **0.96337853×**, giving **689** class-0 rows (4.67562%). It differs from the scored reference on 157 labels.
[Matched full/crop blend](../../an2dl-dec4/subs/blend_fullcrop_match.csv)

- 03:21 CET · S23 COMPLETE | an2dl-r8-effv2m-crop COMPLETE | an2dl-r8-cnxs-crop-balanced RUNNING | an2dl-r8-effv2m-crop-s23 RUNNING · 20.54 GPU hours left

### Private leaderboard diversity plan

The user reported **0.8770** for our share-matched EfficientNetV2-M crop75 versus **0.8746** for uncropped EfficientNet. The team’s crop variants and prior blends remain within a few thousandths of the **0.8787** public best. Public scores do not establish which family weights will generalize best.

EfficientNetV2-M crop75 seed slots 2–3 (RNG seeds 44–45) were accepted as private version 1. They repeat the exact first-pair crop, pseudo teacher and training recipe. The old optional multi-crop **training** run is removed. Multi-crop **inference** may reuse the saved crop checkpoints only if 100%+75% beats both of its single views by at least 0.003 pooled weighted F1 on the honest D1-A cohort. [Extra EfficientNet seeds](https://www.kaggle.com/code/youssefrabie22/an2dl-r8-effv2m-crop-s23)

FINAL_div weights r8, the S01/S23 full-frame ConvNeXt family, the EfficientNet crop family, and balanced ConvNeXt crop equally. FINAL_div60 assigns those families 20%, 20%, 30%, and 30%, respectively. Seed pairs within EfficientNet are pooled before the family weighting. Both candidates will be matched to 689 class-0 rows and compared with the scored 0.8787 labels and the original two-seed EfficientNet crop export.


### Current 50/50 full-frame and crop blend

The full-frame side averages teacher r8, an2dl-r7-cnxs-s01, an2dl-r7c0-cnxs-s23. The crop side averages EfficientNetV2-M.

| Crop run | RNG seed | Class-0 share | Agreement with teacher r8 |
|---|---:|---:|---:|
| an2dl-r8-effv2m-crop | 42 | 4.95% | 97.38% |
| an2dl-r8-effv2m-crop | 43 | 5.09% | 97.43% |
| an2dl-r8-effv2m-crop | mean | 5.01% | 97.74% |

The combined blend uses one class-0 multiplier of **0.96337853×**, giving **689** class-0 rows (4.67562%). It differs from the scored reference on 157 labels.
[Matched full/crop blend](../../an2dl-dec4/subs/blend_fullcrop_match.csv)

- 03:23 CET · S23 COMPLETE | an2dl-r8-effv2m-crop COMPLETE | an2dl-r8-cnxs-crop-balanced RUNNING | an2dl-r8-effv2m-crop-s23 RUNNING · 20.48 GPU hours left

- 03:54 CET · S23 COMPLETE | an2dl-r8-effv2m-crop COMPLETE | an2dl-r8-cnxs-crop-balanced RUNNING | an2dl-r8-effv2m-crop-s23 RUNNING · 19.46 GPU hours left


### CPU crop TTA

The full-frame reference uses the original saved AMP D8 predictions. Crop views are FP32 D8 on the same checkpoints and rows.

| Views | Weighted F1 | Per-class F1 (0–9) |
|---|---:|---|
| 100% | 0.83968 | 0.45872, 0.90000, 0.91758, 0.89965, 0.83721, 0.86142, 0.76423, 0.74531, 0.92147, 0.94531 |
| 90% | 0.84221 | 0.44660, 0.89494, 0.92737, 0.89796, 0.85714, 0.85821, 0.77236, 0.75066, 0.92857, 0.94862 |
| 85% | 0.83511 | 0.44231, 0.89062, 0.92222, 0.89796, 0.83721, 0.85714, 0.75410, 0.73766, 0.92308, 0.94024 |
| 75% | 0.83226 | 0.42424, 0.88889, 0.92222, 0.89655, 0.81818, 0.85171, 0.75918, 0.74000, 0.91753, 0.93227 |
| 100+85 | 0.83944 | 0.45283, 0.89494, 0.92222, 0.90034, 0.85714, 0.85821, 0.76423, 0.74406, 0.92308, 0.94488 |
| 100+75 | 0.83891 | 0.45098, 0.90196, 0.92265, 0.89726, 0.83721, 0.86142, 0.75720, 0.74611, 0.92228, 0.94118 |
| 100+90+75 | 0.83809 | 0.45098, 0.90119, 0.92265, 0.89420, 0.83721, 0.86142, 0.75720, 0.74611, 0.91753, 0.94118 |
Best cropped-only fraction is **90%**. Class-0 F1 changes by -0.01211 versus full-frame.
The equal full-frame and selected-crop OOF proxy chooses a class-0 multiplier of **2.5×** from {1.5: 0.8405841628979157, 2: 0.8445844316203638, 2.5: 0.8477335244717795}.
