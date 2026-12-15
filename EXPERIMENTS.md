# Experiment log

## Competition and dataset

- Kaggle competition: AN2DL [2026–2027] Image Classification (`an2dl2627`). Rules and data documentation reviewed in the authenticated session.
- Metric: support-weighted F1 across ten classes. The 4,328 labeled images are the only training examples; the 14,736 unlabeled images are only used for final prediction. Official pretrained checkpoints are allowed.
- EDA notebook version 7 completed in 142.4 s. Kaggle reported no missing image paths. The sample of 1,000 images per split showed lower RGB means in test ([0.1649, 0.1620, 0.1604]) than train ([0.2175, 0.2114, 0.2049]). The smallest training class has 83 examples and the largest 744.
- Reporting requires the official LaTeX layout, at most three pages of main text, a mandatory contribution appendix, an AI use appendix, and a ZIP with executed notebooks.
- Course team shown on Kaggle: Ministry of Overfitting. Student IDs and member contributions requested; they have to be supplied by the team.

## Design and reproducibility

- One stratified holdout (fold 0 of five), grouped by exact decoded RGB hash. The split CSV contains every assignment and hash. Primary score is weighted F1; macro F1 and per-class F1 diagnose minority-class errors.
- E01: frozen ImageNet-1K EfficientNet-B2 with a learned ten-class head.
- E02: same EfficientNet, brief head warmup followed by end-to-end fine-tuning.
- E03: ImageNet-1K ConvNeXt-Tiny, trained under the same validation protocol. Its convolutional backbone is a complementary comparison at moderate compute cost.
- Shared choices include 224-pixel inputs, orthogonal rotations and reflections, moderate photometric shifts, AdamW with lower backbone LR, cosine decay, minor label smoothing, and early stopping on identity-view weighted F1. Frequency-based loss weights are not assumed to improve the support-weighted objective.
- Final candidate selection measures identity and four-rotation inference for all models. An equal-weight ensemble of full fine-tunes must improve weighted F1 by at least 0.002 over the best single candidate. No leaderboard feedback is used.
- Official TorchVision weights verified by SHA-256 and stored in a private Kaggle input. Weight identifiers: `c35c1473` and `983f1562`.
- All model runs record per-epoch scores, run settings, elapsed time, selected checkpoints and aligned validation predictions. Kaggle is the source of competition metrics.

## Execution record

- Project source, local smoke test, and self-contained notebook generator implemented.
- Private Kaggle weight input created and verified ready.
- GPU benchmark version 1 requested a T4 accelerator, but the run had no CUDA device. It stopped in the accelerator preflight without collecting scores. The Kaggle editor still showed a phone-verification requirement for GPU access.
- The initial local CPU smoke test passed one epoch with each full benchmark configuration on generated input, including reload, inference and CSV validation. The synthetic scores are excluded from the report.
- CPU baseline version 1 was launched on Kaggle against the official competition data and pretrained EfficientNet-B2. The frozen model extracts one feature vector per labeled image at 160 pixels, then fits a classifier with cached features.
- Kaggle CPU reference version 1 completed: identity weighted F1 0.50597, four-rotation weighted F1 0.52244, macro F1 0.49671 and accuracy 0.52771 for the selected view. Fit/validation supports: 3,462/866. No exact decoded-pixel duplicates were found. The checkpoint, split, confusion matrix and curves are preserved in `artifacts/cpu-training/experiment/`.
- CPU baseline inference was launched with the validated rotation configuration.
- On request, the Mac GPU queue and the temporary dataset transfer were stopped before any dataset training took place. The preceding synthetic accelerator speed probe had already finished. The partial archive was removed. Later work uses Kaggle compute or local CPU verification.
- The CPU transfer study adds an augmented EfficientNet feature head and a frozen ConvNeXt comparator. It requires exact agreement with the reference split before comparison.
- After the user completed phone verification, GPU T4 access appeared in the notebook settings. GPU benchmark version 2 has verified CUDA execution with Torch 2.11.0+cu130 and TorchVision 0.26.0+cu130 on a Tesla T4. It includes frozen, full and partial transfer-learning comparisons.
- The training notebook is private. Haseeb Ali, Belal Hamouda Sobh and Mohab Ahmed Bahnassy were verified in Kaggle's sharing dialog with view access.
- E01 GPU frozen EfficientNet-B2: 0.46576 identity weighted F1, 0.48613 rotate-4. Its shorter training schedule, stronger spatial augmentation and different resolution make it a separate reference from E00.
- E02 GPU full EfficientNet-B2: best identity checkpoint at epoch 18, weighted F1 0.77812. Rotation averaging reached 0.79794 weighted F1 and 0.73003 macro F1.
- E05 CPU augmented frozen EfficientNet-B2: best identity checkpoint at epoch 23, 0.58392 weighted F1. Rotation averaging reached 0.59394 weighted F1. E05 changes both the classifier and the cached training views, so it does not isolate either factor.
- E07 photometric study version 1 launched on Tesla T4. The hypothesis comes from the EDA brightness gap. It changes brightness, contrast and gamma ranges and holds the E02 split, architecture, sampler, LR and schedule fixed.
- Kaggle's notebook download dialog exported actual cell outputs for EDA v7 and CPU baseline v1. The CLI source pull omits execution outputs. Verified executed notebook copies are under `artifacts/executed/`.

## Architecture and loss choices

- Vision Transformer transfer was considered based on the original [ViT paper](https://arxiv.org/abs/2010.11929). The first comparison uses an efficient pretrained convolutional baseline and a second modern convolutional architecture. [ConvNeXt](https://arxiv.org/abs/2201.03545) retains convolution while adopting several design choices associated with recent vision transformers. There is no measured transformer result in this project.
- [EfficientNet-B2 TorchVision weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b2.html) and [ConvNeXt-Tiny TorchVision weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.convnext_tiny.html) provide ImageNet-1K initialization. The portable checkpoints use the complete model state and its recorded classifier configuration.
- Cross-entropy with label smoothing downweights excessive confidence in the labeled archive. No class-frequency reweighting, focal loss, CutMix, or test labels were used. The metric weights classes by their support, and macro and per-class F1 are used to monitor minority errors.
- GPU training uses mixed precision, pinned loader memory and channel-last layout. The CPU study caches pooled pretrained features, allowing multiple classifier epochs without repeated backbone forwards.

## Completed comparison

| Variant | Epoch selected | Identity weighted F1 | Four rotations weighted F1 |
|---|---:|---:|---:|
| `e00_effnet_cached` | 18 / 24 | 0.50597 | 0.52244 |
| `e05_effnet_augmented` | 23 / 24 | 0.58392 | 0.59394 |
| `e06_convnext_cached` | 19 / 24 | 0.49202 | 0.51930 |
| `e01_effnet_frozen` | 5 / 6 | 0.46576 | 0.48613 |
| `e02_effnet_full` | 18 / 18 | 0.77812 | 0.79794 |
| `e03_convnext_full` | 12 / 16 | 0.81991 | 0.81655 |
| `e04_effnet_partial` | 8 / 12 | 0.71717 | 0.73797 |
| `e07_effnet_photometric` | 11 / 16 | 0.76795 | 0.77313 |

- The selected ensemble uses ConvNeXt-Tiny (one view) and EfficientNet-B2 (four rotations) with equal probability weights. It scores 0.83035 weighted F1, 0.76475 macro F1 and 0.83372 accuracy on the 866 validation images.
- Development-fold stratified bootstrap (2,000 draws, seed 2627) gives a 95% interval of [0.80407, 0.85565] for weighted F1. The paired gain interval vs. the best single model is [-0.00065, 0.02110]. It does not correct for selection on the same fold.
- The final comparison CSVs, plots and ranked candidates are under `artifacts/comparison/`. The two selected checkpoints were independently reloaded on CPU and each produced finite logits for all ten classes.
- The report includes actual validation results, uncertainty, error analysis, figures and AI disclosure. The template check confirms a three-page main body. Student IDs and truthful team contributions are still pending.

## Final inference and verified submission

- Kaggle final inference version 1 completed. ConvNeXt-Tiny and EfficientNet-B2 each covered all 14,736 test images. The inferred model configuration agrees with the merged local selection.
- The exported CSV independently passed header, row count, exact ID order, unique IDs, label range and SHA-256 checks. The six-notebook course archive passed execution and ZIP verification.
- Submission checksum: `84b06ab300d90319c3f1d1dcdfce9c1bd11082d3e07c50b1ff7aac018173e107`. Final artifacts are under `artifacts/final/`.
- The PDF draft uses the original course layout and has a three-page main body. Team IDs and verified contributions are pending.

## Follow-up F1 study

- The original 0.83035 weighted F1 submission remains staged under `artifacts/final/`.
- Classes 7, 5 and 6 contribute the most to the original ensemble's weighted F1 shortfall. Reweighting the original pair was unhelpful on the 866-image development fold. The best of 16 view/weight settings matched the original 0.83035. Five-way cross-fitted choice across those settings dropped to 0.82047.
- E08 continues fine-tuning the original ConvNeXt checkpoint at 256 px with a lower learning rate. Kaggle verifies exact equality of its original fit/validation assignments before loading the starting weights.
- E09 fine-tunes TorchVision ImageNet-1K Swin-T on the same fit split to test whether a different architecture contributes complementary predictions.
- The reflection study evaluates four rotations and their reflected counterparts on the existing checkpoints, using only labeled development images.
- All follow-up competition-data training runs on Kaggle. The follow-up comparison uses the existing 866-image fold and tests a small declared set of blends. Its cross-fitted check applies to blend selection, since those same development images were also used to select the best checkpoints.

### Follow-up comparison results

- E08 native resolution produced 0.82301 with one view and 0.82537 with four rotations. E09 Swin-T produced 0.81003 with one view and 0.80342 with four rotations. The eight-view reflection results were 0.81915 for ConvNeXt and 0.78720 for EfficientNet.
- The strongest uncalibrated trial scored 0.83447 on the full development fold, but cross-fitted ensemble selection fell below the fixed 0.83035 baseline.
- A regularized set of class-specific log-probability offsets on the original pair averaged 0.83849 weighted F1 across three repeats of five-fold cross-fitting. The individual scores were 0.83516, 0.84026, 0.84005.
- Paired bootstrap interval for the weighted F1 change: [-0.00060, 0.01675]. The interval includes zero. The cross-fitted macro F1 was 0.75564 versus 0.76475 for the baseline. The apparent score with offsets fit and scored on the entire development fold is excluded from model comparison.
- The candidate uses the unchanged selected checkpoints and fits only decision offsets. No hidden test labels or leaderboard scores are used.
- Kaggle follow-up inference version 1 validated all 14,736 IDs and labels. The calibrated CSV changes 425 predictions relative to the original and is saved at `artifacts/upgrades/calibrated/submission.csv`. The original CSV checksum and the candidate checksum both match their manifests.

## E10–E14 and grouped five-fold study

Protocol recorded before seeing any study scores:

- E03 is the control and checkpoint selection remains weighted F1 on identity validation. Each recipe reports identity and D4 across four rotations and their reflections.
- Promotion requires at least +0.005 weighted F1 comparing each model's better view and a nonnegative lower bound from a class-stratified paired bootstrap (2,000 draws, seed 2627). A negative lower bound is inconclusive. E10 and both E11 crops share the exact E03 settings except for the named transform. E12 requires independently promoted rotation and crop. E13 evaluates EMA (0.998) and EMA + LLRD (0.75) on the locked augmentation parent. E14 compares the ImageNet-1K ConvNeXt-Small to the best promoted recipe.
- The 4,328 competition train images are the only fitting data. Test images are first read for final predictions. No test statistics, calibration offsets, weight tuning, pseudo-labels, adaptation, or leaderboard feedback. Galaxy Zoo/DECaLS and non-TorchVision weights are excluded. Whether any non-TorchVision foundation checkpoint is permitted remains an open question for the team.
- Fold 0 uses the exact archived E03 `split.csv`. The local scikit-learn runtime generated different assignments, so those were discarded before training. The official Kaggle runtime must reproduce the archived fold exactly before fitting, and emits the full five-fold plan for bytewise comparison and reuse.
- The recipe and folds use the two authorized Kaggle T4 batch slots. Conservative launch-time limits keep the planned reservation below 25 GPU hours even when counting both allocated T4s. The existing `artifacts/final/` submission is retained byte-for-byte.
- E14 weight file `convnext_small-0c510722.pth` is TorchVision ConvNeXt-Small IMAGENET1K_V1. The vendor filename prefix and full SHA-256 were checked: `0c510722adfd92966a2bd72b92f785ca05966bbac03cafe2f7a90b1f54bfab9a`. The Kaggle notebook rejects any full digest mismatch.

- The pinned five-fold Kaggle plan has validation counts [866, 865, 866, 866, 865] and SHA-256 `5aca09b9aa3fa54576c9073095751580f059a08e8139a8d7fd3e121bfea693be`.

- e10 vs e03. Identity weighted/macro F1 0.81409/0.75159; D4 0.81706/0.74676. Best-view gain -0.00285, paired 95% interval [-0.02432, +0.01865]. **inconclusive**.

- e11-192 vs e03. Identity weighted/macro F1 0.81436/0.74981; D4 0.82189/0.75076. Best-view gain +0.00198, paired 95% interval [-0.01505, +0.01901]. **inconclusive**.

- e11-176 vs e03. Identity weighted/macro F1 0.81702/0.75386; D4 0.82646/0.76459. Best-view gain +0.00655, paired 95% interval [-0.01016, +0.02544]. **inconclusive**.

- E12 skipped. Continuous rotation and a center crop did not both qualify for promotion independently.

- e13-ema vs e03. Identity weighted/macro F1 0.81526/0.75505; D4 0.81560/0.76546. Best-view gain -0.00431, paired 95% interval [-0.02213, +0.01366]. **inconclusive**.

- e13-llrd vs e13-ema. Identity weighted/macro F1 0.81013/0.75691; D4 0.81104/0.74026. Best-view gain -0.00456, paired 95% interval [-0.01997, +0.01017]. **inconclusive**.

- e13-llrd vs e03. Identity weighted/macro F1 0.81013/0.75691; D4 0.81104/0.74026. Best-view gain -0.00887, paired 95% interval [-0.02693, +0.00891]. **inconclusive**.

- e14 vs e03. Identity weighted/macro F1 0.81345/0.75408; D4 0.82260/0.76735. Best-view gain +0.00269, paired 95% interval [-0.01469, +0.02047]. **inconclusive**.

- Locked five-fold recipe: `e03`. Fold 0 reuses its completed fit on the exact same split; the other four folds are independently trained from the same approved ImageNet-1K initialization.

- Five-fold OOF on all 4,328 IDs. Identity weighted/macro 0.78415/0.74550; D4 0.79398/0.75376. Selected dihedral8; weighted 95% interval [0.78272, 0.80530].

### Locked E03 fold results

| Fold | Validation images | Best epoch | Training seconds | Identity weighted / macro F1 | D4 weighted / macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 866 | 12 | 350.71 | 0.81991 / 0.75435 | 0.81915 / 0.76381 |
| 1 | 865 | 16 | 353.37 | 0.77268 / 0.75615 | 0.79441 / 0.77478 |
| 2 | 866 | 16 | 359.86 | 0.78765 / 0.73848 | 0.79752 / 0.74542 |
| 3 | 866 | 12 | 362.18 | 0.76924 / 0.73751 | 0.76465 / 0.73854 |
| 4 | 865 | 15 | 362.08 | 0.77708 / 0.73107 | 0.80213 / 0.74990 |

Fold 0 uses the archived E03 checkpoint and its saved identity and D4 probabilities. Folds 1–4 each ran on a Kaggle Tesla T4. The pooled OOF metrics above score all held-out examples together.


- Final five-fold inference verified all 14,736 IDs and valid labels. 1,424 predictions differ from the preserved original. SHA-256 `d02ab44903e4882790501b5e52bae67ac37c1c9a15413bba65ba6fac428150e9`.

### Morphology preprocessing, November 27

Evaluate two fixed alternatives to the 224-pixel E03 D4 inputs across all five held-out folds. One applies a per-channel asinh mapping with strength 3, the other resizes to 320 pixels. Each uses unchanged checkpoints. Promote a candidate only for a pooled OOF gain of at least 0.005 with a nonnegative paired bootstrap lower endpoint (2,000 class-stratified draws, seed 2627). Record fold-level gains and check the original predictions against the archive. The leaderboard is used solely to report the target. Candidate label disagreements are review flags only.

A separate fold-0 experiment adapts the verified E03 checkpoint to asinh(3x)/asinh(3) and 320-pixel inputs for six epochs. The deployment candidate fixes E15 D4 and the original E02 rotate4 at equal weights. Compare against the original pair on the same 866 IDs using the same paired gain threshold before considering inference. This trial measures the joint recipe.

The two-view audit flagged 113 high-confidence disagreements. Visual inspection found crowded fields and saturated cores in a class-stratified review sample. No label was changed. E16 compares E03 with a 50:50 mixture of its original smoothed cross-entropy and generalized cross-entropy (q=0.7), initialized from the same official ImageNet weights. Evaluate D4 on folds 0 and 3, pooling each held-out image once. Require a pooled gain of 0.005, a nonnegative paired lower endpoint and positive gains on both folds before expanding. The review flags are never used for fitting. References: Zhang and Sabuncu, NeurIPS 2018; Northcutt et al., JAIR 2021; Touvron et al., NeurIPS 2019; Identification of tidal features in deep optical galaxy images, MNRAS 2023.

The complementary-backbone study completes the missing four EfficientNet-B2 folds using the original E02 fit recipe and four rotations. The fixed candidate is equal-weight E03 D4 and E02 rotate4. Compare with E03 D4 on all 4,328 OOF images. Generate a test candidate only if weighted F1 increases by at least 0.005 and its paired lower bound is nonnegative. All model selection uses training labels.

The original 224-pixel D4 predictions reproduced the archived classifications on all 4,328 labeled images. Fixed asinh reduced weighted F1 from 0.79398 to 0.77755 (paired gain −0.01643, 95% CI −0.02347 to −0.00989). A 320-pixel resize alone scored 0.75350 (−0.04047, CI −0.05016 to −0.03078). Each change lost on every fold. Fine-tuning with both changes on fold 0 gave the fixed E15/E02 pair 0.81569 versus the original pair's 0.83035 (−0.01465, CI −0.03093 to +0.00117). All three candidates failed promotion.

Among 4,328 OOF examples, 113 had a shared incorrect prediction at probability at least 0.90 in both identity and D4 views of the held-out model. The review sheet samples up to two per recorded class. The images include a saturated core (train_00275) and multiple bright sources (train_01467). These observations do not establish a replacement label.

A final image-cleaning check retains 224-pixel geometry and blends the raw RGB image equally with a fixed 3×3 median-filtered image. This targets the speckling visible in the labeled contact sheet. Evaluate on all five original held-out checkpoints with D4 and the same predeclared paired promotion rule.

E16 gained 0.00366 over E03 D4 across 1,732 held-out images (95% paired interval −0.00842 to +0.01598). Fold 0 lost 0.00335 and fold 3 gained 0.01023. Fixed median denoising scored 0.78623 across all five folds (−0.00775, paired interval −0.01283 to −0.00306). The equal-weight E03 D4 and E02 rotate4 ensemble scored 0.79416 across all five folds (+0.00018, paired interval −0.00596 to +0.00634). All three missed their promotion criteria. The original submission checksum matched its manifest. Full metrics are in artifacts/morphology-study/results.json.

### Grouped CV restart, November 27

Reuse the exact five E03 fits from the pinned split and regenerate identity, rotate4, and D4 probabilities on each held-out fold. Export matching test probability arrays with the same transform implementation. The archived E03 identity and D4 scores establish the reference. The automated sweep screens fixed changes on folds 0 and 1, and the screen only determines which Tiny recipe is worth completing. Final model and view selection uses full OOF predictions. Crop comparisons use the same 256-pixel output size. Screen promotion requires gains on both folds and a mean gain of at least 0.005. The strongest screened Tiny configuration must independently clear the five-fold promotion threshold. ConvNeXt-Small and EfficientNet-B2 are included as ensemble candidates. Pseudo-labeling is disabled.

### Expanded suite

The updated suite includes a domain classifier (A0), supervised variants (B), calibrated ensembles (C), fold-local semi-supervision (D), and literature-driven augmentation (F). Public morphology data are excluded. Each D teacher uses only the supervised models that excluded the same held-out group fold as the student. The ensemble decision rule, teacher thresholds, and pseudo-label quotas are documented in the notebooks. A0 pooled ROC AUC was 0.91264 (fold SD 0.00191). The test images were darker and lower contrast after the common resize. B1 scored 0.79398 weighted F1 (fold SD 0.01766), 0.75376 macro F1 and 0.70043 class-7 F1. Its staged CSV is identical to the previous five-fold ConvNeXt-Tiny CSV. B2 gains were +0.00713 and −0.00632 on folds 0 and 1. B2 remains a screen only.

B3 center crop 208 gained 0.01339 on fold 0 and lost 0.01490 on fold 1. EMA 0.999 lost 0.02117 and 0.02820, and Swin-T lost 0.01261 and 0.03132. Each stayed screened-only. B8 scored 0.76327 weighted F1 (fold SD 0.01850) with rotate4. The B8 reporting cell failed on the per-class F1 argument, but all five saved fold arrays and checkpoints were retrieved and validated. The B8 export rebuilt the report and CSV from these arrays.

The preliminary B1/B8 ensemble kept equal weights in C2. C3's fold-wise held-out offset score is 0.80589 (fold SD 0.01341) versus 0.79416 (fold SD 0.01819) for the fixed equal-weight blend. The gain was +0.01173, with paired class-stratified bootstrap interval +0.00598 to +0.01793, and positive on four folds. This remains smaller than the cross-fold score spread. C3 offsets preferred weighted F1 while class-7 F1 fell from 0.71706 to 0.68119. Kaggle exported all five CSVs with local and remote checksums matching.

The initial D1 preview resumed the teacher's supervised checkpoint due to matching model settings. Its apparent zero gain is invalid and excluded. Resume now requires an explicitly attached run and matching augmentation, pseudo-label thresholds, and teacher lineage for semi-supervised stages.

The revised screening gate uses a mean paired gain above 0.003 and a maximum permitted fold loss of 0.015. EMA 0.99 averaged −0.00063 and EMA 0.995 averaged −0.00279. Mixup averaged +0.00031. The corrected uncapped D1 test used 5,509 and 5,274 extra images and averaged +0.00322, advancing narrowly. The 1.0× cap used 3,462 and 3,463 images and averaged −0.00394. B7 cleared the same gate with gains of +0.00776 and +0.01361. Both B7 and uncapped D1 advanced to full grouped CV. No submission was made from any screen.

The D4 teacher's 0.90-confidence predictions were correct for 1,952 of 2,006 labeled OOF examples. The class breakdown is in artifacts/experiment-suite/teacher_reliability_by_class.csv. The duplicate audit compared all 14,736 test images with all 4,328 labeled images after any dihedral transform and required at most 3 integer RGB levels of difference per pixel and channel. It found zero matches or conflicts. Each staged CSV was revalidated after the audit. The checkpoint audit verified 28 fold records and three ensemble input reconstructions, with no invalid matches among those records. The invalid first D1 preview remains marked in the ledger.

B7 finished full grouped CV with D4 weighted F1 0.79893 ± 0.01613, macro F1 0.76332 and class-7 F1 0.70122. It used 56.14 minutes of fitting across the five folds. B7 exceeds B1's pooled weighted F1 by 0.00495, which is smaller than the fold standard deviation. Full B7 checkpoint fingerprints matched the two previously screened folds, and the model audit found no unintended identical OOF arrays.

With B7, B1, and B8, C1 scored 0.80022 ± 0.01847. C2 selected weights 0.50, 0.40, 0.10 and scored 0.80384 ± 0.01886. C3 preserved those deployment weights and scored 0.81719 ± 0.01412 on cross-fitted calibration, compared with 0.79840 for its matched fold-local weighting reference. The paired gain interval was +0.01238 to +0.02478. C3 macro F1 was 0.77579 and class-7 F1 was 0.71150. The C3 OOF matrix stores the calibrated posteriors from fits on the other folds. Raw blends and fold adjustment parameters are available separately. The new D4 teacher at confidence 0.90 was correct for 2,281 of 2,355 labeled OOF rows. Kaggle suite index version 4 reproduced six CSVs byte for byte and retained zero duplicate overrides.

The original-teacher D1 fit completed all five folds at 0.79941 weighted F1 ± 0.01099, macro F1 0.76247, and class-7 F1 0.72180. Its +0.00543 gain over B1 had a paired 95% interval of −0.00236 to +0.01238. It used 5,509 / 5,274 / 5,376 / 5,612 / 5,094 pseudo-labels by fold. F1 continuous rotation was screened out with gains of −0.02523 and −0.02477 versus B7. The audit checked 45 fold or ensemble records with zero unexpected matches. Suite index version 5 reproduced all seven submitted-format files locally and on Kaggle. C3 and C2 remain the first two staged submissions. The 0.10 label-smoothing and current-teacher uncapped pseudo-label screens are in progress.

### S prototype refinement

S uses frozen B1 penultimate embeddings, L2-normalized per view, averaged over D4, and renormalized. For each pinned fold, only the fit labels initialize class anchors. All held-out features and test features are then treated as unlabeled. Ten soft cosine updates keep the total unlabeled contribution equal to the labeled anchor contribution, preserving the class seed mapping. S1 uses one seed per class. S2 uses three or five within-class k-means anchors. S3 blends each of those predictions with the same fold's B1 D4 predictions at 0.3, 0.5, or 0.7. Temperatures are 0.05 and 0.10 for all variants. Test-like OOF uses class-balanced fit-versus-test logistic density odds, clipped to [0.25, 4] and normalized within each held fold. The OOF labels are used only to evaluate the resulting predictions. The same weights apply to B1 and all variants. The selection gate is a strict gain above 0.003 in that estimate. None of the prototypes use class offsets.

S completed all 24 settings. B1 measured 0.79398 ordinary OOF weighted F1 (fold SD 0.01766), 0.76217 test-like OOF (fold SD 0.02505), and 0.79852 group purity. The best pure one-prototype result was S1_k1_t05_a10 at 0.75827 test-like OOF. The best pure multi-prototype result was S2_k5_t10_a10 at 0.76357. S3_k3_t10_a07, with three prototypes per class, temperature 0.10, and 70% prototype probability, reached 0.76730 test-like OOF (fold SD 0.02043) and 0.79406 ordinary OOF (fold SD 0.01559). Its +0.00513 test-like gain cleared the 0.003 export gate. The paired bootstrap interval, conditional on the selected setting and weights, was −0.00302 to +0.01368. Effective sample size was 1,684. Group purity was 0.79829. All 24 rows were merged into the suite ledger and the selected CSV was validated for 14,736 IDs and labels. Feature extraction took 20.31 minutes, followed by 0.87 minutes of CPU scoring.

## Leaderboard-guided ConvNeXt follow-up

The team reported public weighted F1 of 0.8281 for D1, 0.8265 for B7, and 0.8221 for B1. C1 and C2 scored 0.8199, C3 scored 0.8131, B8 scored 0.7831, and the teammate's four-model blend scored 0.8157. The active submission order and private output index prioritize the ConvNeXt recipes. Test-like OOF remains a diagnostic.

E1 averages D1 and B7 with equal weights across the five dihedral8 fold predictions and uses zero class offsets. It scored 0.80474 ± 0.01656 pooled OOF weighted F1, 0.76781 macro F1, and 0.71975 class-7 F1. Test-like OOF was 0.78699 ± 0.02544. The pooled gain over D1 was +0.00533, with fold deltas +0.01742, +0.00310, +0.00394, +0.00008, and +0.00696. The gain is smaller than D1's fold SD of 0.01099. The 14,736-row E1 CSV was validated locally and matched the private Kaggle index version 8 byte for byte.

D2 uses ConvNeXt-Small and the same-fold B1/B7 teacher. D3 uses ConvNeXt-Tiny at 22 epochs and the same-fold D1/B7 teacher. Both use threshold 0.90, a per-class cap of 1.5, and an uncapped total. The confident OOF teacher predictions were correct on 2,401 of 2,494 examples for D2 and 2,488 of 2,585 for D3. Before validation-pixel exclusions, the candidate pseudo-label counts across folds were 5,673 / 7,978 / 8,028 / 8,041 / 8,334 for D2 and 6,631 / 9,221 / 9,184 / 9,354 / 9,328 for D3. D1's historical training used a B1/B8 teacher. The new training uses ConvNeXt checkpoint predictions directly, with the D1 lineage preserved for D3.

The runner validates the exact frozen teacher arrays, Config and grouped split fingerprint per fold. The seed reruns use 4817 and 7919 on the pinned folds. D1's public score sets the seed recipe default, and D2 or D3 can advance with a paired mean OOF gain above 0.003 and a worst-fold drop at most 0.015. If D1 is selected, the seed reruns use the B1/B7 teacher. The final equal blends are E2 (D2 and D1), E3 (D2, D1 and B7), and E4 (D2, D3 and both seed reruns).

## Stage N Noisy Student

Stage N supersedes the D2/D3 follow-up. Both old runs had already completed when Stage N was requested. D2 scored 0.80193 ± 0.01664 weighted OOF F1 and D3 scored 0.79734 ± 0.01646. Their artifacts remain available in the experiment ledger. The already-running earlier seed job continues independently.

The Stage N teachers average the verified dihedral8 arrays from D1 and B7 from the student's own held-out fold. All students initialize from the official offline ImageNet-1K weights. ConvNeXt stochastic depth is 0.20. N1 uses 22 maximum epochs, keeps the original augmentation, and trains on hard pseudo-labels with confidence at least 0.90, a per-class prior cap multiplier of 1.5, and an uncapped total.

The N1 preflight found 6,631, 9,221, 9,184, 9,354, and 9,328 qualifying pseudo-labels across folds 0–4 before the runtime exact-pixel exclusion. The vectors below are ordered by label 0–9.

| Fold | N1 counts by class |
|---:|---|
| 0 | 41, 760, 1497, 1113, 118, 1007, 105, 532, 617, 841 |
| 1 | 95, 1094, 1883, 1359, 138, 1139, 663, 870, 862, 1118 |
| 2 | 104, 931, 2014, 1282, 138, 981, 565, 1148, 891, 1130 |
| 3 | 143, 1039, 1865, 1343, 99, 1123, 619, 1065, 907, 1151 |
| 4 | 139, 1067, 1907, 1318, 133, 985, 596, 1131, 909, 1143 |

N2 uses 14,736 soft targets at sharpening temperature 0.5 and coefficient 0.5 on the unlabeled loss. Its screen compares pooled weighted F1 on folds 0–1 and advances at a difference of at least −0.003. N3 uses the stronger completed Small recipe’s target mode. N4 uses the strongest completed N recipe by weighted OOF F1, both specified seeds, the exact rounded mean selected epoch, and the mean teacher across all five folds. N5 averages probabilities with equal member weights. The N1/N2/N3 blend requires a qualified full N2. Full-data candidates use all labeled training rows, so their OOF entry is blank.

## Stage H general-purpose pretrained models

The updated course rules allow general-purpose pretrained checkpoints and restrict training images to the competition data. The H notebooks are private. Kaggle internet access is used to install the pinned timm release if needed and download the exact public safetensors revisions. Each run verifies the downloaded file SHA-256 before constructing the pretrained model. H0 uses the already mounted TorchVision checkpoint.

| Recipe | Checkpoint identifier | Evaluation size |
|---|---|---:|
| H0 | TorchVision `convnext_tiny` ImageNet-1K | 224 |
| H1 | `convnext_base.fb_in22k_ft_in1k` | 288 |
| H2 | `convnextv2_base.fcmae_ft_in22k_in1k_384` | 384 |
| H3 | `vit_base_patch14_dinov2.lvd142m` | 224 |
| H4 | `eva02_base_patch14_224.mim_in22k` | 224 |
| H5 | `tf_efficientnetv2_m.in21k_ft_in1k` | 384 |

The recipe manifest in `artifacts/stage-h/recipes.json` records the exact revision and expected weight SHA-256. The primary model cards document the provenance of [H1](https://huggingface.co/timm/convnext_base.fb_in22k_ft_in1k), [H2](https://huggingface.co/timm/convnextv2_base.fcmae_ft_in22k_in1k_384), [H3](https://huggingface.co/timm/vit_base_patch14_dinov2.lvd142m), [H4](https://huggingface.co/timm/eva02_base_patch14_224.mim_in22k), and [H5](https://huggingface.co/timm/tf_efficientnetv2_m.in21k_ft_in1k).

The mandatory screens use only labeled fold 0 with the pinned grouped split. AdamW uses per-layer decay 0.75, backbone LR 5e-5 or 3e-5 for transformers, head LR 5e-4, and decay 0.05 on eligible parameters. An effective batch of 32 is used via gradient accumulation, with one epoch of warmup, cosine decay, AMP, the existing augmentation, and label smoothing 0.05. The run allows 30 epochs with patience 10. Checkpoint selection uses identity weighted F1. Screening on that same fold ranks by dihedral8 weighted F1 and is a selection measure. H0 controls for the new common recipe and epoch budget when comparing the candidate backbones. Historical B1 and D1 are reference runs.

The aligned fold-0 references are 0.81991 identity and 0.81915 dihedral8 for B1, and 0.81863 identity and 0.81993 dihedral8 for D1. The selected two recipes advance to supervised grouped CV. Their equal same-fold probabilities form the teacher for a second five-fold fit from the pinned pretrained weights. Each student selects the most confident pseudo-labels up to about 5,000 per fold with the 1.5 class cap and exact-pixel holdout exclusion. The final ensemble averages the two pseudo-trained recipes without class offsets. The optional DINOv2 336 screen is staged separately.

### Stage H revision 2

H1 revision 1 was cancelled after the team observed roughly 0.711 fold-0 weighted F1 and 1.0 training loss at epoch 10. The previous B1 reference was roughly 0.806 and 0.456 at that epoch. The revised screening sequence is H1, H0, H3, H2, H4, H5. It uses new private Kaggle notebook versions under distinct revision-specific slugs.

The CNNs use a uniform backbone peak LR of 1e-4, head peak LR 1e-3, one epoch of warmup, and cosine decay to 5% of the peak. The transformers use backbone peak LR 5e-5, head peak LR 1e-3, two epochs of warmup, and 0.85 decay per block. The first block in each 12-block transformer has peak LR 7.11e-6. The transformer cosine floor stays at zero. Both families use drop path 0.10. Each notebook logs the initial effective and peak rates for a representative first-stage or first-block parameter and the head.

A fold-0 screen stops at epoch 5 if identity weighted F1 is below 0.72 or mean smoothed training cross-entropy exceeds 0.75. The report records both epoch-5 metrics, the gate decision, and the best observed identity and dihedral8 scores. Only recipes that pass the gate are eligible for the two-recipe CV follow-up. CPU verification covered both failure conditions and the inclusive threshold boundary.
