# AN2DL 2026–2027 — Galaxy Morphology Image Classification (`0.8858` Public LB)

**Politecnico di Milano — Artificial Neural Networks and Deep Learning (A.Y. 2026–2027)**  
**Team:** *Ministry of Overfitting* — Haseeb Ali, Mohab Ahmed Bahnassy, Belal Hamouda Sobh, Youssef Rabie

End-to-end solution for 10-class galaxy morphology classification (`256×256` RGB telescope images, evaluated by **Support-Weighted F1 Score**), progressing from **`0.5660`** (frozen-feature RBF-SVM baseline) to **`0.8858`** on the Public Leaderboard (`final_nor89_8d_g4.csv`) and **`0.8852`** (`final_per_run.csv`, 7-ViT 4-family diversity hedge).

---

## Key Highlights & Pipeline Progression

1. **Forensic Data Cleaning & Leak-Free Split (`nb. 01`):**
   - Removed **333** non-galaxy "alien" images with uniform random labels (`cosine similarity > 0.45` in pretrained ConvNeXt-Tiny space; 0 in test).
   - Matched **997** brightened duplicate copies (`border_mean > 0.2`) to their original galaxies via dihedral-8 (`D8`) invariant `32×32` sky-subtracted thumbnails and inverted systematic label swaps (`{2↔3, 5↔6}`), raising copy-original label agreement from **1.7% to 94.5%**.
   - Grouped copies with their originals inside 5-fold `StratifiedGroupKFold` (`3,995` cleaned rows across `3,038` unique source groups; offline F1 scored strictly on the `2,998` unique originals).
2. **Frozen Baseline vs. End-to-End Fine-Tuning (`nb. 02–03`, `E01–E02`):**
   - Precomputed blended RBF-SVM on frozen 224 px `DINOv2-Small` + `ResNet-18` embeddings scored **`0.5660`** LB (`0.533` Dev), proving full fine-tuning is essential.
   - Fine-tuning `ConvNeXt-Small` (256 px, 5 folds) with on-GPU domain-shift augmentations (D8, reflection-padded continuous affine, YIQ hue rotation, separable Gaussian blur matching the 2.4× blurrier test set, gamma/pedestal/noise, MixUp/CutMix, EMA `0.999`, D8 TTA) jumped to **`0.8589`** LB (`0.8461` OOF).
3. **Iterative Soft Pseudo-Labeling, Class-0 Calibration & Central 75% Crop (`nb. 04–06`, `E03–E05`):**
   - Leveraged the 3.7× larger unlabeled test set (`14,736` images) across 9 rounds of `p²`-sharpened (`T=0.5`) soft pseudo-labels (`max p >= 0.70`, 1:1 per epoch), adding `Swin-Small` for architectural diversity until round-to-round agreement saturated at `99.1%–99.3%`.
   - Strict nested 5-fold CV proved confidence filtering caused rare Class 0 ("disturbed") to be under-predicted (`110` vs `183` OOF); scaling Class-0 probability lifted 7-run OOF wF1 from `0.8746` to **`0.8787`** (`+0.0041`) and **Blend A** (18 CNNs) to **`0.8787`** LB (`689` Class-0 predictions).
   - Central **75% cropping** (`192×192 → 320×320`) + **16-view reflect-padded TTA** won every matched comparison (`EfficientNetV2-M` solo **`0.8770`** LB).
4. **Large Vision Transformers via 2×T4 DDP (`nb. 07–08`, `E06`):**
   - Broke the `97%–99%` CNN agreement ceiling by training `EVA-02-Base` (`448 px`, MIM-CLIP + 2D RoPE + SwiGLU) and `DINOv2-Large-reg4` (`336 px`, 303.6M params, pure SSL on LVD-142M + 4 register tokens) with 2-GPU DDP, gradient checkpointing, LLRD (`0.80–0.82`), `1/group_size` sample debiasing, and un-sharpened `r8+r9` consensus pseudo-labels (`>= 0.85`, `78.3%` of test), lifting the blend to **`0.8828`** LB.
5. **Test-Time Domain Restoration & Final Ensemble (`nb. 09–11`, `E07`):**
   - Built an **8D Gaussian KDE RGB-permutation detector** (gain-invariant `[log(R/G), log(B/G)]` over galaxy color, core color, sky noise, and per-channel Laplacian sharpness: **98.3% CV recall** at 0.5% FPR, flagging **5,035** test images) and a closed-form **bright-sky inverse-gamma fix** (`x^(log(0.129)/log(bg_med))` on **803** `G4_bright` test images; `+0.0199` OOF wF1 on natural bright-sky validation rows).
   - Re-inferred all 16 saved EMA checkpoints with zero retraining (`32`-row clean sanity check = `1.0000` agreement), dropped un-restorable legacy `r8/r9` blends exclusively on the `5,639` restored rows (`nor89`), and applied closed-form midpoint `share_match(689)` to reach **`0.8858`** Public LB.

---

## Repository Structure

| Path | Description |
|---|---|
| [`submission_notebooks/`](submission_notebooks/) | **Official 11 fully executed course notebooks (`01` through `11`)** with all outputs visible, inline comments, `blend_inputs/`, and final submission CSVs |
| [`submission_notebooks.zip`](submission_notebooks.zip) | Exact submitted course archive containing the 11 executed notebooks and selected submissions |
| [`AN2DL_Project_Oral_Exam_Complete_Guide.pdf`](AN2DL_Project_Oral_Exam_Complete_Guide.pdf) | **30-page Complete Oral Exam Study Guide** (clear B1–B2 English, every notebook cell, architectures, math formulas with worked numerical examples, 5 diagrams, 50 Q&As) |
| [`AN2DL_Oral_Exam_Quick_Revision.pdf`](AN2DL_Oral_Exam_Quick_Revision.pdf) | **12-page Quick Oral Exam Revision Sheet** (pipeline, models, all 12 formulas, hyperparameters, top 10 decisions, 50 Q&As) |
| [`AN2DL_Project_Oral_Exam_Complete_Guide.docx`](AN2DL_Project_Oral_Exam_Complete_Guide.docx) | Comprehensive bilingual (Egyptian Arabic + English) Word study guide & `AN2DL_Oral_Exam_Quick_Revision.docx` |
| [`an2dl-dec4/`](an2dl-dec4/) | Cleaned `meta/train_list.csv`, saved OOF & test `.npy` probability matrices (original, 6D-restored, 8D+G4-restored), and `subs/` CSVs reproducing `11_final_ensemble_blend.ipynb` byte-for-byte |
| [`artifacts/final/`](artifacts/final/) | Forensic feature & 8D RGB-permutation detector caches (`rgb_perm/`, `forensic/`), teammate Kaggle notebooks (`teammate/`), and summary JSONs |
| [`eda/`](eda/) | Diagnostic plots and visual forensic audits (RGB permutation chromaticity, FFT spectra, hue/sharpness distributions) |
| [`src/`](src/) & [`tools/`](tools/) | Reusable Python training/evaluation utilities, packaging scripts, and reproducibility verifiers |
| [`report/`](report/) | Official LaTeX report template and draft sources |

*(Note: Large raw `.pt`/`.pth` model weight files `>100 MB` and local virtual environments `.venv*` are excluded via `.gitignore`.)*

---

## Submitted Notebook Map (`submission_notebooks/`)

| # | Notebook | Report Section | Summary |
|---|---|---|---|
| `01` | `01_data_cleaning.ipynb` | Sec. 2 | Removes 333 aliens, repairs 997 swapped bright copies (`1.7% → 94.5%`), builds 5-fold `StratifiedGroupKFold` (`train_list.csv`) |
| `02` | `02_frozen_svm_baseline.ipynb` | E01 | Frozen 224 px `DINOv2-S` + `ResNet-18` blended RBF-SVM baseline (`0.5660` LB) |
| `03` | `03_convnext_supervised_baseline.ipynb` | E02 | 5-fold `ConvNeXt-Small` (256 px) with on-GPU shift augmentations (`0.8461` OOF, `0.8589` LB) |
| `04` | `04_swin_pseudo_labels.ipynb` | E03 | 5-fold `Swin-Small` (224 px) with Round-2 soft pseudo-labels (`0.8638` LB, 95% CNN agreement diversity) |
| `05` | `05_pseudo_labels_and_cnn_blends.ipynb` | E03–E05 | Rebuilds all 10 pseudo-label rounds, nested-CV Class-0 calibration (`+0.0041` OOF), Blend A (`0.8787`) & Blend B (`0.8781`) |
| `06` | `06_effnetv2m_crop75_training.ipynb` | E05 | Full-fit `EfficientNetV2-M` (320 px, central 75% crop, 16-view reflect-padded TTA -> `0.8770` solo LB) |
| `07` | `07_eva02_base_vit_training.ipynb` | E06 | 2×T4 DDP `EVA-02-Base` (448 px, 75% crop, LLRD `0.80`, `1/group_size`, `r8+r9 >= 0.85` consensus) |
| `08` | `08_dinov2_large_vit_training.ipynb` | E06 | 2×T4 DDP `DINOv2-Large-reg4` (336 px, 303.6M params, LLRD `0.82`, 30% of Final Selection 1) |
| `09` | `09_test_restoration_oof_benchmark.ipynb` | E07 | Leak-free offline OOF verification of 6D/8D KDE RGB detector (`98.3%` recall) and bright-sky inverse-gamma (`+0.0199` wF1) |
| `10` | `10_test_restoration_inference.ipynb` | E07 | Multi-GPU D4 TTA inference of all 16 saved EMA checkpoints on 8D-delta (`339`) and `G4_bright` (`803`) rows |
| `11` | `11_final_ensemble_blend.ipynb` | E07 | Reproduces `final_nor89_8d_g4.csv` (`0.8858`, SHA `accfc1d898e0`) & `final_per_run.csv` (`0.8852`, SHA `d452ca93861a`) byte-for-byte |
