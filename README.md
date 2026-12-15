<div align="center">

# AN2DL 2026–2027 — Galaxy Morphology Image Classification

### 🏆 **4th Place out of 176 Teams (Top 2.3%)** on the Kaggle Competition Leaderboard

[![Kaggle Rank](https://img.shields.io/badge/Kaggle_Competition-4th_%2F_176_Teams_(Top_2.3%25)-F59E0B?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/an2dl2627)
[![Weighted F1](https://img.shields.io/badge/Public_LB_(Weighted_F1)-0.8858-059669?style=for-the-badge)](submission_notebooks/11_final_ensemble_blend.ipynb)
[![PyTorch](https://img.shields.io/badge/PyTorch_%2B_timm-2×_T4_DDP-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](submission_notebooks/)
[![Politecnico di Milano](https://img.shields.io/badge/Politecnico_di_Milano-AN2DL_2026--2027-1E3A8A?style=for-the-badge)](report/)

**Team *Ministry of Overfitting*** — **Haseeb Ali · Mohab Ahmed Bahnassy · Belal Hamouda Sobh · Youssef Rabie**  
*Artificial Neural Networks and Deep Learning (A.Y. 2026–2027), Politecnico di Milano*

</div>

---

## Executive Summary

> **Achievement:** Ranked **4th out of 176 competing teams (Top 2.3%)** in the Politecnico di Milano AN2DL Galaxy Morphology Classification Challenge (`256×256` RGB telescope imagery across 10 imbalanced morphology classes, scored by **Support-Weighted F1**).
>
> Rather than relying on brute-force model scaling alone, our solution combined **forensic dataset cleaning**, **on-GPU domain-shift augmentation**, **9 rounds of calibrated semi-supervised soft pseudo-labeling**, **multi-family CNN + Large Vision Transformer ensembling (`ConvNeXt`, `EfficientNetV2`, `Swin`, `EVA-02`, `DINOv2-reg4`, `DINOv3`)**, and **zero-retrain test-time domain restoration**—lifting performance from **`0.5660`** (frozen-feature baseline) to **`0.8858`** on the Leaderboard.

---

## End-to-End System Architecture

<p align="center">
  <img src="assets/pipeline_architecture.png" alt="AN2DL End-to-End Galaxy Morphology Classification Architecture (4th / 176 Teams, 0.8858 LB)" width="100%"/>
</p>
<p align="center">
  <sub>High-resolution pipeline diagram (<a href="assets/pipeline_architecture.svg">Vector SVG</a> · <a href="assets/pipeline_architecture.png">2× Retina PNG</a>) illustrating all 8 stages, model weights, and verified Leaderboard milestones.</sub>
</p>

---

## Key Technical Contributions & Methodology

### 1. Forensic Data Cleaning & Leak-Free Grouped Validation (`nb. 01`)
- **Alien Artifact Removal:** Embedded all `4,328` training and `14,736` test images into a L2-normalized `768`-D space using pretrained `ConvNeXt-Tiny`, isolating and removing **333** non-galaxy "alien" training images with uniform random labels (`cosine similarity > 0.45`; `0` in test).
- **Duplicate Label-Swap Repair:** Detected **997** brightened duplicate copies (`border_mean > 0.2`), matched each to its source galaxy via dihedral-8 (`D8`) invariant `32×32` sky-subtracted thumbnails, and inverted systematic label swaps (`{2↔3, 5↔6}`), raising copy-original label agreement from **1.7% to 94.5%**.
- **Leak-Free Split:** Tied every copy to its original inside 5-fold `StratifiedGroupKFold` (`3,995` cleaned rows across `3,038` unique source groups), evaluating offline out-of-fold (OOF) F1 strictly on the **2,998** unique original galaxies.

### 2. From Frozen Features to Shift-Aware CNN Fine-Tuning (`nb. 02–03`, `E01–E02`)
- **Frozen Feature Baseline (`0.5660` LB):** A precomputed blended RBF-SVM (`75% DINOv2-Small` + `25% ResNet-18` embeddings) reached only `0.533` offline / `0.5660` LB, proving end-to-end fine-tuning is essential for fine astronomical structures.
- **On-GPU Domain-Shift Pipeline (`0.8589` LB, `+0.2929`):** Fine-tuning `ConvNeXt-Small` (256 px, 5 folds) with custom CUDA augmentations—D8 symmetries, reflection-padded continuous affine transforms, YIQ-space hue rotation, separable Gaussian blur matching the **2.4× blurrier** test set (median Laplacian `699` vs `1,705`), gamma/gain/sky-pedestal jitter, `MixUp`/`CutMix`, `AdamW` (`10×` head LR), `ModelEmaV2(0.999)`, and 8-view D8 TTA—jumped directly to `0.8461` OOF and `0.8589` LB.

### 3. Iterative Soft Pseudo-Labeling, Class-0 Calibration & Central Cropping (`nb. 04–06`, `E03–E05`)
- **9 Rounds of Soft Pseudo-Labels:** Exploited the **3.7× larger** unlabeled test set (`14,736` images) via `p²`-sharpened (`T=0.5`) teacher ensembles (`max p >= 0.70`, balanced 1:1 with labeled data per epoch), incorporating `Swin-Small` (`95%` CNN agreement) for early diversity and scaling to `320 px` full-data multi-seed training until round-to-round agreement converged at `99.1%–99.3%`.
- **Nested-CV Class-0 Calibration (`+0.0041` OOF):** Confidence thresholding selectively dropped ambiguous Class-0 ("disturbed") galaxies, causing students to under-predict Class 0 (`110` vs `183` true). Strict nested 5-fold CV probability scaling lifted the 7-run OOF average from `0.8746` to **`0.8787`** and **Blend A** (18 CNNs) to **`0.8787`** LB (`689` Class-0 predictions).
- **Central 75% Cropping + 16-View Reflect-Padded TTA:** Because the median test image has only `3.5%` bright pixels concentrated at the center, cropping the central `75%` (`192×192 → 320×320`) won every matched comparison (`+0.003` LB), pushing `EfficientNetV2-M` solo to **`0.8770`** LB.

### 4. Large Vision Transformers via `2×T4` DDP (`nb. 07–08`, `E06`)
- Our CNNs agreed on `97%–99%` of test images due to their shared local convolutional inductive bias. To introduce orthogonal global self-attention representations, we trained **`EVA-02-Base`** (`448 px`, MIM-CLIP pretraining, 2D RoPE, SwiGLU) and **`DINOv2-Large-reg4`** (`336 px`, 303.6M params, pure self-supervised distillation on LVD-142M with 4 register tokens) via `2×T4` `DistributedDataParallel`, gradient checkpointing (`6.65 GB` peak VRAM), Layer-Wise LR Decay (`0.80–0.82`), `1/group_size` sample debiasing, and high-confidence un-sharpened `r8+r9` consensus pseudo-labels (`>= 0.85`, `78.3%` of test).
- Agreeing with CNNs on only `~94.4%` of test galaxies, adding both ViT families lifted the ensemble from `0.8787` to **`0.8828`** LB (`+0.0041`).

### 5. Zero-Retrain Test-Time Domain Restoration & Final Ensemble (`nb. 09–11`, `E07`)
- **8D Gaussian KDE RGB-Permutation Restorer (`5,035` test rows):** Discovered that `~34.2%` of test images had randomly permuted RGB channels (including 2-channel reflections not covered by 2D hue rotation). Using gain-invariant `[log(R/G), log(B/G)]` ratios across galaxy color, core color, quiet-sky noise, and per-channel Laplacian sharpness, our 8D KDE detector achieved **98.3% 5-fold CV recall** (`97.2%` exact-permutation accuracy) at `0.5%` FPR.
- **Bright-Sky Inverse-Gamma Recovery (`803` test rows):** Restored gamma-brightened sky images (`border_median > 0.165`) via closed-form `x^(log(0.129)/log(bg_med))`, verified strictly out-of-fold on supervised-only models (`+0.0199` wF1 on natural bright-sky validation rows—5.5× higher than linear pedestal subtraction).
- **Final Blending & Exact Share-Matching (`0.8858` LB):** Re-inferred all 16 saved EMA checkpoints (`sanity32 = 1.0000`), dropped un-restorable legacy `r8/r9` blends exclusively on the `5,639` restored rows (`nor89`), and applied closed-form midpoint `share_match(689)`:
  - **Final Selection 1 (`final_nor89_8d_g4.csv`, `0.8858` Public LB):** `40%` CNN Mega-Mix (`nor89`) + `30%` `EVA-02-Base` (3 seeds) + `30%` `DINOv2-Large-reg4`.
  - **Final Selection 2 (`final_per_run.csv`, `0.8852` Public LB — Private-LB Hedge):** `40%` CNN Mega-Mix + `60%` split equally across 7 ViTs spanning 4 families (`EVA-02-Base`, `EVA-02-Large`, `DINOv2-Large`, `DINOv3-Large`).

---

## Experimental Progression Summary

| Stage | Notebook | Model / Intervention | Offline OOF wF1 | Public LB | Milestone Delta |
|---|---|---|---|---|---|
| **E01** | `nb. 02` | Frozen `DINOv2-S` + `ResNet-18`, Blended RBF-SVM | `0.533 ± 0.029` | `0.5660` | Baseline |
| **E02** | `nb. 03` | `ConvNeXt-Small` 256 px, 5-fold, cleaned + GPU shift aug | `0.8461` | `0.8589` | **`+0.2929`** |
| **E03** | `nb. 04–05` | Soft pseudo-labels (`r1` → `r4`), `Swin-Small` diversity, 320 px full-fit | `0.8782†` | `0.8742` | `+0.0153` |
| **E04** | `nb. 05` | Nested-CV Class-0 calibration + **Blend A** (18 CNNs, `c0×2` → `689`) | `0.8746 → 0.8787` | `0.8787` | `+0.0045` |
| **E05** | `nb. 06` | Central 75% crop (`192 → 320 px`) + 16-view reflect-padded TTA (`EffNetV2-M` solo) | — | `0.8770` *(solo)* | `+0.003` vs full |
| **E06** | `nb. 07–08` | `40%` CNN Mix + `30%` `EVA-02-Base` (448 px) + `30%` `DINOv2-Large-reg4` (336 px) | — | `0.8828` | **`+0.0041`** |
| **E07a** | `nb. 09–11` | + 6D RGB channel un-permutation (`4,804` rows) + `nor89` CNN patching | `+0.0020` *(OOF)* | `0.8857` | **`+0.0029`** |
| **E07b** | `nb. 09–11` | **Final Selection 1:** + 8D KDE detector (`5,035`) & G4 inverse-gamma (`803`) | `+0.0199` *(G4 OOF)* | **`0.8858`** | **4th / 176 (Top 2.3%)** |
| **E07c** | `nb. 10–11` | **Final Selection 2 (Hedge):** `40%` CNN + `60%` across 7 ViTs (`+EVA-L`, `DINOv3-L`) | — | **`0.8852`** | Diversity Hedge |

<sub>`†` OOF scores with pseudo-labels are optimistic because multi-fold teachers observed all folds; all restoration components were verified strictly out-of-fold on supervised-only checkpoints (`nb. 09`).</sub>

---

## Repository Structure

| Path | Contents |
|---|---|
| [`assets/`](assets/) | Vector (`pipeline_architecture.svg`) and 2× Retina (`pipeline_architecture.png`) end-to-end architecture diagrams |
| [`submission_notebooks/`](submission_notebooks/) | **Official 11 fully executed notebooks (`01` through `11`)** with visible outputs, inline comments, `blend_inputs/`, and final CSVs |
| [`submission_notebooks.zip`](submission_notebooks.zip) | Exact submitted course archive containing the 11 executed notebooks and selected Kaggle submissions |
| [`AN2DL_Project_Oral_Exam_Complete_Guide.pdf`](AN2DL_Project_Oral_Exam_Complete_Guide.pdf) | **30-page Complete Study Guide** (clear English, cell-by-cell walkthroughs, architecture internals, worked math examples, 50 Q&As) |
| [`AN2DL_Oral_Exam_Quick_Revision.pdf`](AN2DL_Oral_Exam_Quick_Revision.pdf) | **12-page Quick Revision Sheet** (pipeline, models, all 12 implemented formulas, hyperparameters, top 10 decisions, 50 Q&As) |
| [`AN2DL_Project_Oral_Exam_Complete_Guide.docx`](AN2DL_Project_Oral_Exam_Complete_Guide.docx) | Editable Word editions of the Complete Study Guide and [`AN2DL_Oral_Exam_Quick_Revision.docx`](AN2DL_Oral_Exam_Quick_Revision.docx) |
| [`an2dl-dec4/`](an2dl-dec4/) | Cleaned `meta/train_list.csv`, saved OOF & test `.npy` probability matrices (original, 6D, 8D+G4), and final `subs/` CSVs |
| [`artifacts/final/`](artifacts/final/) | 8D RGB-permutation & forensic caches (`rgb_perm/`, `forensic/`), teammate Kaggle notebooks (`teammate/`), and run summaries |
| [`eda/`](eda/) | Visual forensic diagnostics (RGB permutation chromaticity, 2D FFT spectra, sharpness & hue shift distributions) |
| [`src/`](src/) & [`tools/`](tools/) | Reusable training, inference, calibration, and SHA-256 verification scripts |
| [`report/`](report/) | Official Politecnico di Milano LaTeX report sources |

---

## Executed Notebook Index (`submission_notebooks/`)

| # | Notebook | Report Ref | Purpose & Verified Outputs |
|---|---|---|---|
| `01` | [`01_data_cleaning.ipynb`](submission_notebooks/01_data_cleaning.ipynb) | Sec. 2 | Drops 333 aliens, repairs 997 swapped bright copies (`1.7% → 94.5%`), builds 5-fold `StratifiedGroupKFold` (`train_list.csv`) |
| `02` | [`02_frozen_svm_baseline.ipynb`](submission_notebooks/02_frozen_svm_baseline.ipynb) | E01 | Frozen 224 px `DINOv2-S` + `ResNet-18` blended RBF-SVM baseline (`0.5660` LB) |
| `03` | [`03_convnext_supervised_baseline.ipynb`](submission_notebooks/03_convnext_supervised_baseline.ipynb) | E02 | 5-fold `ConvNeXt-Small` (256 px) + on-GPU domain-shift augmentations (`0.8461` OOF, `0.8589` LB) |
| `04` | [`04_swin_pseudo_labels.ipynb`](submission_notebooks/04_swin_pseudo_labels.ipynb) | E03 | 5-fold `Swin-Small` (224 px) + Round-2 soft pseudo-labels (`0.8638` LB, 95% CNN agreement diversity) |
| `05` | [`05_pseudo_labels_and_cnn_blends.ipynb`](submission_notebooks/05_pseudo_labels_and_cnn_blends.ipynb) | E03–E05 | Rebuilds all 10 pseudo-label rounds, nested-CV Class-0 boost (`+0.0041` OOF), Blend A (`0.8787`) & Blend B (`0.8781`) |
| `06` | [`06_effnetv2m_crop75_training.ipynb`](submission_notebooks/06_effnetv2m_crop75_training.ipynb) | E05 | Full-fit `EfficientNetV2-M` (320 px, central 75% crop, 16-view reflect-padded TTA → `0.8770` solo LB) |
| `07` | [`07_eva02_base_vit_training.ipynb`](submission_notebooks/07_eva02_base_vit_training.ipynb) | E06 | `2×T4` DDP `EVA-02-Base` (448 px, 75% crop, LLRD `0.80`, `1/group_size`, `r8+r9 >= 0.85` consensus) |
| `08` | [`08_dinov2_large_vit_training.ipynb`](submission_notebooks/08_dinov2_large_vit_training.ipynb) | E06 | `2×T4` DDP `DINOv2-Large-reg4` (336 px, 303.6M params, LLRD `0.82`, 30% of Final Selection 1) |
| `09` | [`09_test_restoration_oof_benchmark.ipynb`](submission_notebooks/09_test_restoration_oof_benchmark.ipynb) | E07 | Leak-free OOF verification of 8D KDE RGB detector (`98.3%` CV recall) & bright-sky inverse-gamma (`+0.0199` wF1) |
| `10` | [`10_test_restoration_inference.ipynb`](submission_notebooks/10_test_restoration_inference.ipynb) | E07 | Multi-GPU D4 TTA inference of all 16 saved EMA checkpoints on 8D-delta (`339`) and `G4_bright` (`803`) rows |
| `11` | [`11_final_ensemble_blend.ipynb`](submission_notebooks/11_final_ensemble_blend.ipynb) | E07 | Byte-for-byte SHA-256 reproduction of `final_nor89_8d_g4.csv` (`0.8858`) & `final_per_run.csv` (`0.8852`) |
