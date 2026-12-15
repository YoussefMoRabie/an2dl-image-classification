# AN2DL [2026–2027] Image Classification — Complete Chronological Experiment Record

**Competition:** AN2DL [2026–2027]: Image Classification (`an2dl2627`, Kaggle private team competition)  
**Metric:** Support-weighted F1 across 10 galaxy morphology classes (0–9)  
**Dataset:** 4,328 raw labeled training images (256×256 RGB PNG) → **3,995 cleaned training images**; **14,736** unlabeled test images  
**Compliance:** General-purpose pretrained models only (`timm` / TorchVision); **zero external data** (no Galaxy10 or external labels/class counts).  
**Public LB noise:** ~±0.002 weighted F1; differences < 0.003 are treated as ties.  
**Team best public LB:** **0.8787** (`avg_all_class0_x2.csv`, Kaggle submission `59401409`).

---

## 1. Data Findings & Cleaning

### 1.1 Outlier ("Alien") Removal & Bright-Copy Label Swap Fix
- **Goal:** Diagnose and clean corrupted training samples and label noise discovered during visual and embedding EDA.
- **Setup & Data Used:** All 4,328 raw training PNGs and 14,736 test PNGs (descriptive image/embedding analysis; no external data).
- **Findings:**
  1. **"Alien" junk images (333 rows dropped):** 333 training images were non-galaxy artifacts ("alien" images), cleanly separated via ImageNet-embedding cosine similarity > 0.45 to the alien centroid. **Zero alien images appear in the 14,736 test images.**
  2. **Bright noisy copies with swapped labels (997 rows relabeled & grouped):** 997 training images (`is_high = True`, outer border mean > 0.20) were bright, noisy, transformed duplicates of clean-sky training images (`is_high = False`, 2,998 rows), systematically corrupted with label swaps **2 ↔ 3** and **5 ↔ 6** (matching cosine audit confirmed dominant mappings: 2→3 at 98.8%, 3→2 at 98.4%, 5→6 at 93.9%, 6→5 at 79.9%).
  3. **Cleaned dataset (`an2dl-meta/train_list.csv`):** Dropping the 333 aliens and relabeling the 997 bright copies to their source label reduced the dataset from **4,328 → 3,995 rows** (2,998 clean-sky originals marked `is_eval = 1` + 997 relabeled bright copies marked `is_eval = 0`).
  4. **Leak-free 5-fold grouped split:** Every bright copy was placed in the **same CV fold as its source image** (3,038 source groups across 5 folds of 799 rows each; `is_eval` counts per fold: 599, 600, 598, 597, 604; **0 groups crossing folds**). Validation scores are computed only on `is_eval = 1` (original clean-sky rows).
- **Result:** Switching from raw/partially-cleaned data to the 3,995-row cleaned + grouped pipeline jumped public LB from **~0.849** (BL14/BL18 best of earlier phase) to **0.8589** on the very first single supervised 5-fold model (`E1`, ConvNeXt-S 256, OOF 0.8461 on 2,998 `is_eval` rows / 0.8503 on all 3,995 rows).
- **Conclusion:** Data cleaning (alien removal + bright-copy relabeling + source-group folding) was the single largest lever of the entire competition (+0.010+ LB on a single model before any pseudo-labeling).

### 1.2 Train-to-Test Domain Shift Audit (Dec 4–5)
- **Goal:** Quantify pixel-level distribution shift between train and test without using labels or model predictions.
- **Setup & Data Used:** 4,328 raw train, 3,331 low-border raw train (border median < 0.20), 3,995 cleaned train, and 14,736 test PNGs.
- **Result:**

| Measure (p10 / p50 / p90) | Raw train (4,328) | Filtered raw train (3,331) | Cleaned train (3,995) | Test (14,736) |
|---|---:|---:|---:|---:|
| Luminance Laplacian variance (sharpness) | .00935 / .02475 / .08513 | .00886 / .01826 / .03603 | .00919 / .02540 / .09149 | **.00322 / .01086 / .03452** |
| Outer 12-px border median (background) | .12628 / .13099 / .28742 | .12595 / .12945 / .13592 | .12620 / .13092 / .28907 | **.10069 / .12742 / .14985** |
| Outer 12-px border std (noise) | .04223 / .06546 / .11975 | .04063 / .05696 / .09258 | .04170 / .06187 / .12022 | **.03206 / .05081 / .08655** |

  - **Blur:** Test median Laplacian variance is **−56% lower** than raw train (0.01086 vs 0.02475).
  - **Background:** ~90% of test images have border median < 0.150 (test lacks the high-border bright copies present in train; only ~2.9% of test has high border mean).
  - **Hue tails:** In circular YIQ hue coordinates (pixels > median(Y) + 0.05), **9.12%** of test (1,344/14,734) fall outside the raw train p01–p99 interval (**8.66%**, 1,276/14,734 vs cleaned train), with outer peaks around +70°..+80° (202 test images) and +120°..+140° (265 test images).
- **Conclusion:** Substantial blur, background, and hue shift motivated strong photometric augmentation (hue rotation, blur, pedestal, noise) and later the D1 augmentation experiment (Section 5.1) and central-crop experiments (Section 5.6).

### 1.3 Near-Duplicate Audits (Nov 27 & Dec 5)
- **Goal:** Test whether exact/near duplicates between train and test or within test could safely override or average predictions.
- **Setup & Data Used:** (a) Nov 27: exhaustive dihedral exact-pixel audit (≤3 RGB levels) across 4,328 train × 14,736 test. (b) Dec 5: exhaustive grayscale screening (10,181 candidates) followed by D1-A fold-0 ConvNeXt 8-view pooled embedding cosine (> 0.97 on both descriptors).
- **Result:**
  - Exact-pixel dihedral audit: **0 train–test matches**.
  - Dec 5 near-duplicate audit:
    - **Train–test:** 236 pairs covering 87 test IDs with consistent train labels; `r7` argmax already agreed on **87/87 (100%)** → 0 label changes.
    - **Test–test:** 655 pairs (18 groups, 150 test images; mostly visually similar centered galaxies); group averaging changed only **1 label** on `r7_em`.
- **Conclusion:** Near-duplicate post-processing yields **no gain**; rejected.

---

## 2. Earlier Phase (Nov 25–30 — Before Full Cleaning Was Trusted)

### 2.1 Initial Transfer Learning & Grouped CV Progression (Nov 25–28)
- **Goal:** Establish clean transfer-learning baselines, compare architectures (EfficientNet-B2, ConvNeXt-Tiny/Small/Base, ConvNeXtV2-Base, Swin-T/V2-B), and test fold-local pseudo-labeling on the raw 4,328-image archive.
- **Setup & Data Used:** Raw 4,328 training images (5-fold exact-pixel-grouped CV, 866/865 per fold).
- **Key Results:**
  - **Fold-0 screen (866 rows):** Frozen EffNet-B2 0.4861 → Full EffNet-B2 (`E02`) 0.7979 → Full ConvNeXt-T (`E03`) 0.8199 → Equal pair 0.8304 (initial LB `submission.csv` **0.8131**).
  - **5-fold ImageNet-1K models (4,328 OOF rows):** `B8` EffNet-B2 OOF 0.7633 (LB **0.7831**); `B1` ConvNeXt-T OOF 0.7940 (LB **0.8221**); `B7` ConvNeXt-S OOF 0.7989 (LB **0.8265**); `D1` ConvNeXt-T + fold-local hard PL OOF 0.7994 (LB **0.8281**); `E1` blend (D1+B7) OOF 0.8047 (LB **0.8301**).
  - **Calibration (`C3`):** Cross-fitted per-class log-prob offsets on `C2` raised 5-fold OOF from 0.8038 → 0.8172 (+0.0134), but **dropped LB from 0.8199 → 0.8131** (early warning that per-class bias tuning overfits train shift).
  - **Prototype refinement (`S3_k3_t10_a07`):** Multi-prototype cosine refinement on frozen B1 embeddings gave +0.0051 test-like OOF, but **dropped LB to 0.8213** (vs B1 0.8221).
  - **Stage H (ImageNet-22K/FCMAE backbones, 4,328 raw train):**
    - `H1` (`convnext_base.fb_in22k_ft_in1k`, 288 px, 5 folds): fold OOFs 0.7753–0.8371; LB **0.8403**.
    - `H2` (`convnextv2_base.fcmae_ft_in22k_in1k_384`, 384 px): 3 folds (0, 2, 4) LB **0.8388**; 4 folds (0, 1, 2, 4) LB **0.8431**.
    - Teammate Haseeb models (3,297 clean OOF): ConvNeXt-S OOF 0.7703 (LB **0.8380**); SwinV2-B OOF 0.7550 (LB **0.8175**).
  - **Multi-backbone blends on raw train:**
    - **BL9** (50% H1 + 50% H2_3f): LB **0.8432**
    - **BL10** (H1 + H2_3f + Haseeb ConvNeXt-S): LB **0.8471**
    - **BL11** (H1 + H2_3f + Haseeb ConvNeXt-S + Haseeb SwinV2-B): LB **0.8483**
    - **BL11b** (replacing H2_3f with H2_4f): LB **0.8474** (within noise of BL11); **BL12** (with Haseeb PL runs 06/07): LB **0.8480**; **BL13**: LB **0.8479**.

### 2.2 V1 vs V2 Label-Fix Comparison & Leakage Post-Mortem (Nov 29–30)
- **Goal:** Test dropping high-sky rows (`V1`, 3,303 rows) vs relabeling matched high-sky copies (`V2`, 3,911 rows) using H2 ConvNeXtV2-Base 384 on fold 0 (668 clean holdout rows).
- **Setup & Data Used:** Fold 0 of the old exact-pixel-grouped split (`V1`: 2,635 train / 668 val; `V2`: 3,018 train / 668 val; compared against original uncleaned H2 fold-0 reference on the same 668 clean rows).
- **Result:**
  - Original uncleaned H2 fold 0 on 668 clean val rows: **0.81569** (and 0.92553 on high-sky rows!).
  - `V1` fold 0: clean OOF **0.80260**, LB **0.8327** (vs H2 fold 4 standalone LB 0.8295).
  - `V2` fold 0: clean OOF **0.80815**, LB **0.8248**.
  - Blends adding V1/V2: `BL14` (+V2 f0) **0.8493**, `BL15` (+V1 f0) **0.8489**, `V1_3f` (3 folds) **0.8416**, `BL17` **0.8488**, `BL18` **0.8493**.
- **Conclusion (Critical Lesson):** The apparent H2 lead on fold-0 CV (0.8157 vs V1 0.8026 / V2 0.8082) was **invalid due to data leakage**: the old exact-pixel split only grouped identical pixels, so bright noisy copies of clean holdout galaxies leaked into the training folds of the original H2 model (explaining both its inflated 0.8157 clean score and absurd 0.9255 high-sky score!). Once copies were properly relabeled and **grouped with their source image** into the same fold (Section 1.1), cleaning immediately jumped LB from 0.849 → 0.859.

---

## 3. Production Pipeline (`an2dl-dec4/src/train.py`, Dec 1–7)

Every run from `E1` onward (both Mohab's `an2dl-x-e*` runs and our Dec 5–7 runs) uses the unified Kaggle dual-T4 pipeline in `an2dl-dec4/src/train.py` (embedded directly in each notebook):

- **Backbone (default):** `convnext_small.fb_in22k_ft_in1k` (also tested `tf_efficientnetv2_s/m.in21k_ft_in1k`, `convnext_base`, `swin_small/base`, `convnext_small` DINOv3).
- **Input resolution:** Native 256×256 RGB PNGs cached once to `/kaggle/tmp_cache`, upsampled on GPU via bicubic interpolation to **320×320** (after `E6` proved 320 > 256 and 320 ≥ 384).
- **GPU Augmentation (`gpu_augment` + `photometric`):**
  - Random dihedral (rot90 + horizontal flip).
  - Random continuous rotation (`±180°`), zoom (`0.9–1.1`), translation (`±6%`, reflection padding).
  - Photometric domain-shift simulation: YIQ hue rotation (`hue_p=0.5`, full `±π`), saturation (`±0.3`), separable Gaussian blur (`blur_p=0.5`, three independent draws at `p/3` for σ ∈ `(0.6, 1.0, 1.6)`), gain/channel-gain/gamma (`color_aug=0.15`), additive sky pedestal (`±0.06`), Gaussian noise (`U(0, 0.02)`).
  - Batch-level **Mixup (`Beta(0.4, 0.4)`) / CutMix (`Beta(1.0, 1.0)`)** with `mix_prob=0.5` (50/50 split).
- **Optimization:** AdamW (`lr=1e-4` backbone, `head_lr_mult=10.0`, `weight_decay=0.05`), cosine decay to 1% floor with **1 warmup epoch**, gradient clipping `2.0`, **label smoothing 0.1** (on labeled rows only), **EMA decay 0.999** (`ModelEmaV2`), **drop path 0.2**, **AMP FP16**, `channels_last`, batch size 32, **30 epochs**.
- **Inference TTA:** Dihedral-8 (`D8`) for E1–E13 and S01; upgraded to **16-view rotation+flip TTA** (`D8` + 45° rotated `D8`) for Dec 6 student runs (`S23`, EffV2M crop, balanced CNX-S crop).
- **Iterative Soft Pseudo-Labeling:** Teacher test probabilities `p` are stored sharpened as `r = p^2 / sum(p^2)` (and recovered cleanly via `p = sqrt(r) / sum(sqrt(r))`). Training keeps pseudo-samples with `max(r) >= 0.70` (~13.5k–14.4k of 14,736 test rows) and samples `pseudo_frac=1.0` (1:1 ratio vs labeled train size per epoch; Mohab also tested `2×` pseudo per epoch for 20 epochs) with soft cross-entropy loss. Full-data runs (`full_fit=True`) train multiple RNG seeds on all 3,995 cleaned rows + pseudo-labels.

---

## 4. Cleaned Pipeline Runs E1–E13 & Early Blends (Dec 1–4)

- **Goal:** Scale up the cleaned 3,995-row pipeline via iterative pseudo-labeling rounds (`e1`, `b1`, `r2`–`r5`), input resolution (`256 → 320 → 384`), backbone diversity (`ConvNeXt-S/B`, `EffNetV2-S`, `Swin-S/B`, `DINOv2-B`), and full-data multi-seed training.
- **Data Used:** 3,995 cleaned training rows (`train_list.csv`: 2,998 `is_eval` rows across 5 grouped folds) + iterative sharpened test pseudo-labels (`pseudo_e1`, `b1`, `r2`–`r5` at confidence ≥ 0.70). Note: OOF scores on pseudo-labeled CV runs (`E3`–`E8`) are slightly optimistic because the global teacher saw test patterns and all folds; LB is the primary comparator.

| Run | Setup (Backbone / Res / PL Round / Mode) | Data | OOF all (3,995) | OOF `is_eval` (2,998) | Public LB | Conclusion |
|---|---|---|---:|---:|---:|---|
| **E1** (`an2dl-x-e1-cnxs`) | ConvNeXt-S, 256 px, supervised (no PL), 5 folds, 30 ep | 3,995 | 0.85028 | 0.84607 | **0.8589** | Huge jump (+0.010 LB over best uncleaned blend 0.8493) |
| **E2** (`an2dl-x-e2-effv2s`) | EffNetV2-S, 256 px, supervised (no PL), 5 folds, 30 ep | 3,995 | 0.84357 | 0.84530 | *(b1 blend: **0.8574**)* | Slightly behind E1; E1+E2 blend did not beat E1 on LB |
| **E3** (`an2dl-x-e3-cnxs-pl`) | ConvNeXt-S, 256 px, `pseudo_e1` (13,694 kept), 5f | 3,995 + PL1 | 0.87699* | 0.87845* | **0.8662** | **+0.0073 LB** from round-1 soft pseudo-labels |
| **E4** (`an2dl-x-e4-cnxb-pl`) | ConvNeXt-B, 256 px, `pseudo_b1` (13,515 kept), 5f, 25 ep | 3,995 + PL1 | 0.86618* | 0.86562* | **0.8647** | Bigger backbone (Base) trailed Small; E3+E4 blend **0.8667** |
| **E5** (`an2dl-x-e5-swins-pl2`) | Swin-S, 224 px, `pseudo_r2` (14,055 kept), 5f | 3,995 + PL2 | 0.86368* | 0.86648* | **0.8638** | ViT diversity helped early 3-model blend (**0.8691**) |
| **E6** (`an2dl-x-e6-cnxs320-pl2`) | ConvNeXt-S, **320 px**, `pseudo_r2`, 5f | 3,995 + PL2 | 0.87644* | 0.87817* | **0.8716** | **+0.0054 LB** jump from upsampling 256 → 320 px + r2 PL |
| **E7** (`an2dl-x-e7-swinb-pl3`) | Swin-B, 224 px, `pseudo_r3` (14,098 kept), 5f, 25 ep | 3,995 + PL3 | 0.85913* | 0.86086* | **0.8641** | Bigger Swin-B no better than Swin-S |
| **E8** (`an2dl-x-e8-cnxs384-pl3`) | ConvNeXt-S, **384 px**, `pseudo_r3`, 5f | 3,995 + PL3 | 0.87651* | 0.87618* | **0.8700** | 384 px did not beat 320 px (0.8716); extra blur/cost |
| **E9** (`dinov2_b_2folds`) | DINOv2 ViT-B, 252 px, `pseudo_r3`, 2 folds | 3,995 + PL3 | — | ~0.868* | **0.8639** | Solid ViT diversity, trailed ConvNeXt-S 320 |
| **E10** (`an2dl-x-e10-cnxs320-full-pl4`) | ConvNeXt-S, 320 px, `pseudo_r4` (14,203 kept), full-fit 2 seeds | 3,995 + PL4 | — | — | **0.8742** | **+0.0026 LB** from full-data fit + r4 PL |
| **E11** (`an2dl-x-e11-cnxs320-full-pl4-s23`) | Same as E10, 2 extra seeds (seed-variance check) | 3,995 + PL4 | — | — | **0.8720** | Quantified ~±0.002 seed/LB variance; 4-seed r4 avg **0.8732** |
| **E12** (`an2dl-x-e12-swins-full-pl4`) | Swin-S, 224 px, `pseudo_r4`, full-fit 2 seeds | 3,995 + PL4 | — | — | **0.8650** | Too weak vs CNX-S 320; E10+E12 blend dropped to **0.8721** |
| **E13** (`an2dl-x-e13-cnxs320-full-pl5-s01/-s23`) | ConvNeXt-S, 320 px, `pseudo_r5` (14,369 kept), full-fit **4 seeds** | 3,995 + PL5 | — | — | **0.8743** | **Dec 4 baseline** (`b12_full4seeds_r5.csv`); 8-seed r4+r5 avg **0.8735** |

*\*OOF on global pseudo-label runs is optimistic and not used for honest ablation decisions.*

**What did NOT help in E1–E13:** Bigger backbones (`ConvNeXt-B` 0.8647 / 0.8728, `Swin-B` 0.8641 vs `ConvNeXt-S`), upsampling further to `384 px` (0.8700 vs 320 px 0.8716), per-class bias tuning (overfit OOF), and longer training schedules.

---

## 5. December 5–7 Experiments

### 5.1 Test-Matched Augmentation Study (D1 — Dec 5)
- **Goal:** Test whether matching training augmentation pixel quantiles to the measured test blur/background/noise distribution (Section 1.2) improves honest CV and full-data LB over E13's original augmentation.
- **Setup:** Measured 5,120 draws of E13's original augmentation vs proposed settings (`blur_p=0.35`, sigmas `0.50/0.75/1.10`, noise `0.011 + 0.064·U^3`, pedestal `[−0.024, +0.016]`, `color_aug=0.065`; all 9 marginal quantiles within 10.11% of test).
  - **Honest CV (`an2dl-d1-augmentation-cv`):** Folds 0–1 (3,196 train / 599 + 600 = **1,199** `is_eval` val rows), ConvNeXt-S 320, 30 epochs, **no pseudo-labels** in either arm (`D1-A` original vs `D1-B` proposed).
  - **Full-data (`an2dl-d1-full-r5-s01`, `an2dl-d1-full-r5-s23`):** 4 seeds (42–45), 3,995 rows + `pseudo_r5`.
- **Result:**
  - **Honest CV (1,199 rows):** `D1-A` (original) **0.83968** (f0 0.86415, f1 0.81554) vs `D1-B` (proposed) **0.83915** (f0 0.85153, f1 0.82725) → Δ = **−0.00052** (tie; class-0 F1 dropped −0.04053 on D1-B).
  - **Public LB:** `d1_full4seeds_r5_newaug.csv` = **0.8713** (vs E13 **0.8743**); `d1_e13_8model_blend.csv` = **0.8732**.
- **Conclusion:** Narrowing augmentation to match marginal test quantiles hurt regularization and LB (**−0.0030** vs E13); **dropped**. Kept original E13 augmentation for all subsequent runs.

### 5.2 Label-Shift EM Audit (Saerens et al., 2002 — Dec 5)
- **Goal:** Test whether test class priors shifted relative to the original-image cohort (2,998 `is_eval` rows; class-0 prior 6.10%) and whether EM prior-shift reweighting improves predictions.
- **Setup & Data Used:** Unsharpened `r7`, `E13`, and `D1-A` test probability matrices (`14,736 × 10`); honest calibration fit on `D1-A`'s 1,199 `is_eval` OOF rows (temperature `T = 0.87917` + 10 centered class biases, reducing OOF NLL 0.48300 → 0.46667).
- **Result:**
  - Raw EM on `r7` estimated test class-0 prior = **3.78%** → weight **0.618×** (downweighting class 0, moving 68 class-0 rows away!). Raw EM on `D1-A` gave class-0 prior **3.21%** → weight **0.526×**.
  - After bias-corrected temperature scaling on `D1-A`, EM class-0 prior **flipped from 3.21% → 6.68%** and weight **flipped from 0.526× → 1.095×** (+3.47 pp swing!).
- **Conclusion:** Raw EM's downweighting of class 0 was a **calibration artifact** caused by systematic under-prediction of class 0. **Raw EM (`r7_em`, `r7_em_half`, `r7_em_dedup`) rejected.**

### 5.3 Honest OOF Error Analysis & Class-0 Multiplier Sweep (Dec 5)
- **Goal:** Diagnose why class 0 was under-predicted and measure the effect of a single class-0 probability multiplier before argmax on leak-free OOF.
- **Setup & Data Used:** `D1-A` checkpoints (no pseudo-labels, leak-free grouped folds 0–1, **1,199** `is_eval` rows; 73 true class-0 rows = 6.09%).
- **Result:**
  - Baseline `D1-A` class-0 metrics: precision **0.6944**, recall **0.3425** (25 TP / 48 misses, 23 to class 7 and 10 to class 3), F1 **0.4587**; predicted class-0 share **3.00%** (36/1,199) vs true **6.09%** (73/1,199).
  - Multiplier sweep on 1,199 OOF rows: `0.5×` 0.83696 | `1.0×` 0.83968 | `1.5×` 0.83992 | **`2.0×` 0.84351** (+0.00383 pooled; f0 +0.00139, f1 +0.00627; 90% group-bootstrap CI `[−0.00202, +0.01070]`) | `2.5×` 0.84314 | `3.0×` 0.84209.
  - **Public LB confirmation:** Applying class-0 ×2 to Mohab's 0.8752 plain average jumped LB **0.8752 → 0.8769 (+0.0017)** (`avg_best_class0_x2.csv`), while ×3 gave **0.8767** (`avg_best_class0_x3.csv`); applying ×2 to `r7` (`r7_c0x2.csv`) moved **0.8747 → 0.8769 (+0.0022)**.
- **Conclusion:** Class-0 under-prediction is real and consistent across OOF and LB, and a single class-0 multiplier works cleanly without tuning all 10 classes. However, stacking class-0 boosts across teacher → student → post-processing over-corrects, motivating the **class-0 share-matching rule** (match exact 689 rows = 4.68% via a single post-blend multiplier `m`).

### 5.4 Rotation TTA Benchmark (CPU on D1-A Checkpoints — Dec 5)
- **Goal:** Test 16-view (`D8` + 45° rotated `D8`) and 32-view (`+22.5°`) TTA on leak-free `D1-A` checkpoints.
- **Setup & Data Used:** Frozen `D1-A` fold 0–1 checkpoints (no PL), **1,199** `is_eval` OOF rows.
- **Result:**
  - **8 views (`D8`):** **0.83968** pooled weighted F1 (class-0 F1 0.4587).
  - **16 views:** **0.84254** (**+0.00286** pooled; class-0 F1 0.4685; worst per-class delta −0.00239).
  - **32 views:** **0.84087** (+0.00119; no better than 16 views).
- **Conclusion:** **16-view TTA** adopted for all subsequent Dec 6 student runs (`S23`, EffV2M crop, balanced CNX-S crop); 32 views dropped.

### 5.5 Round-7 Student Runs & Blends (Dec 5–6)
- **Goal:** Train fresh ConvNeXt-S 320 full-data students on `r7` (`S01` plain control) and class-0-corrected `r7c0` (`S23`, 2× class-0 boost before sharpening, 16-view TTA; private companion dataset `youssefrabie22/an2dl-r7c0-meta`).
- **Setup & Data Used:** 3,995 cleaned rows + `pseudo_r7` (S01, seeds 42–43, D8) or `pseudo_r7c0` (S23, seeds 44–45, TTA16), original E13 augmentation, 30 epochs, EMA weights saved.
- **Result:**
  - `an2dl-r7-cnxs-s01` (2 seeds): raw c0 **4.12%** (607 rows), 98.60% agreement with `r7` (98.41% with `r8`).
  - `an2dl-r7c0-cnxs-s23` (2 seeds): raw c0 **4.62%** (681 rows, +0.50 pp vs S01), 98.43% agreement with `r7` (98.62% with `r8`).
  - **Public LB:** `r7_plain` proxy (`avg_cnx8_effv2m4_dino.csv`) **0.8747** → `r7_c0x2.csv` **0.8769**, `final_v1_c0x2.csv` (r7 + S01, c0×2) **0.8768**, `FINAL_c0x2.csv` (r7 + S01 + S23, c0×2) **0.8768** (all statistical ties).
- **Conclusion:** Class-0-boosted pseudo-labels successfully lifted student class-0 share from 4.12% → 4.62% natively; all three c0×2 blends tied at 0.8768–0.8769.

### 5.6 Teammate (Mohab) Multi-Backbone, `r8`, and Central-Crop Breakthrough (Dec 5–7)
- **Goal:** Expand backbone diversity (ConvNeXt-S + EffNetV2-M + ConvNeXt-DINOv3), iterate pseudo-labels (`r6` → `r7` → `r8` → `r9`), and test central galaxy cropping (`75%` and `60%` center crop before resizing to 320 px) to suppress noisy sky borders.
- **Data Used:** 3,995 cleaned rows + iterative sharpened pseudo-labels (`r6`–`r9`).
- **Key Public LB Results:**
  - **Multi-backbone full-frame (`r6`–`r7`):**
    - `convnext_dinov3_320_full_pl6.csv` (2s): **0.8686**; `convnext_base320_full_pl6.csv` (2s): **0.8728**; `effnetv2m_320_full_pl6.csv` (2s): **0.8740**; `effnetv2m_320_full_4seeds.csv` (4s): **0.8736**; `convnext320_full_pl6_more_pseudo.csv` (2× pseudo, 20 ep): **0.8743**.
    - Plain 4-family average (`avg_cnxs_dinov3_effv2m.csv`): **0.8752** → with c0 ×2 (`avg_best_class0_x2.csv`): **0.8769**; with c0 ×3: **0.8767**.
    - **`avg_all_class0_x2.csv` (Kaggle `59401409`):** 40% ConvNeXt-S (12 models) + 40% EffNetV2-M (6 models) + 20% ConvNeXt-DINOv3 (2 models), class-0 ×2 → **0.8787 (TEAM BEST)**. Plain `pseudo_r8.npy` (unsharpened) matches `59401409` on **14,712/14,736 (99.84%, only 24 diffs)**, proving `r8` already embeds the class-0 boost (692 c0 rows = 4.70%).
  - **Central-crop models (`r8` & `r9`):**
    - Uncropped `r8` baselines: `convnext320_full_pl8_class0.csv` **0.8745**; `effnetv2m_320_full_pl8.csv` **0.8746**.
    - **Central 75% crop (single 2-seed runs):** `convnext320_crop75_pl8.csv` **0.8778** (**+0.0033** over uncropped 0.8745!); `convnext320_crop60_pl8.csv` **0.8774**; `effnetv2m_320_crop75_pl8.csv` **0.8765** (**+0.0019** over uncropped 0.8746).
    - **Crop blends:** `avg_crop_models.csv` (crops-only, c0 ×1.25) **0.8778**; `avg_crop_models_and_best.csv` (60% crops + 40% 0.8787 best, c0 ×1.5) **0.8782**; `r8` mixed blends **0.8769–0.8772**.
    - **Dec 7 `r9` crop expansion (Mohab):** `avg_crop_models_14.csv` (14 crop models: 8 CNX-S + 6 EffV2M, c0 ×1.25) **0.8781**; `convnext320_crop75_pl9.csv` (2 new seeds on r9 crop teacher) **0.8780**; `avg_crop_models_14_and_best.csv` **0.8775**.
- **Conclusion:** Central **75% cropping** consistently gave **+0.002 to +0.0033 LB** on single 2-seed models across both ConvNeXt-S and EfficientNetV2-M by removing border sky-shift artifacts and magnifying galaxy morphology. (Note: CPU crop-TTA on *full-frame-trained* D1-A checkpoints scored 0.8323 at 75% and 0.8422 at 90% vs 0.8397 at 100%, showing crop must be trained end-to-end rather than applied only at test time.)

### 5.7 Our Crop Students, Balanced Training & Final Share-Matched Blends (Task 1 — Dec 6–7)
- **Goal:** Build diverse 75%-crop families on `r8` (4-seed EfficientNetV2-M + 2-seed class-0/4-oversampled ConvNeXt-S) with 16-view TTA, verify all finished runs, and export share-matched final blends (exact **689** class-0 rows = 4.68%) without stacked class-0 over-correction.
- **Setup & Data Used:** 3,995 cleaned rows + `pseudo_r8.npy` (unsharpened, boosted ×2 on class 0, resharpened → 14,202 kept at ≥0.70), central 75% crop resized to 320 px, original E13 augmentation, 30 epochs, 16-view TTA. `an2dl-r8-cnxs-crop-balanced` additionally oversampled labeled classes 0 and 4 by ×2 per epoch.
- **Verified Finished Run Results (all logs passed 30/30 epochs, exit codes `[0, 0]`, exact IDs & normalized probs):**

| Run (`youssefrabie22/...`) | Backbone / Crop / Special | Seeds | Raw c0 (count / %) | Argmax agreement vs `r8` | Public LB |
|---|---|---|---:|---:|---:|
| `an2dl-r8-effv2m-crop` | EffNetV2-M, 75% crop, TTA16 | 42–43 | 739 (5.01%) | 97.74% | **0.8770** (`effv2m_crop_match.csv`, `m=0.7206`) |
| `an2dl-r8-effv2m-crop-s23` | EffNetV2-M, 75% crop, TTA16 | 44–45 | 758 (5.14%) | 97.61% | *(pooled into 4-seed & final blends)* |
| `an2dl-r8-cnxs-crop-balanced` | ConvNeXt-S, 75% crop, c0/c4 ×2 oversample, TTA16 | 42–43 | **827 (5.61%)** | 97.73% | *(triple-boosted; pooled into final blends)* |

- **Final Validated Share-Matched Candidates (`an2dl-dec4/subs/`, exact 689 c0 rows = 4.68%, 14,736 rows validated):**

| Candidate CSV | Composition | Raw c0 | Class-0 `m` | Diff vs 0.8787 (`59401409`) | Diff vs `effv2m_crop_match` (0.8770) | Diff vs `FINAL_div` |
|---|---|---:|---:|---:|---:|---:|
| **`FINAL_div.csv`** | 25% `r8` + 25% CNX-S full (S01+S23, 4s) + 25% EffV2M crop (4s) + 25% CNX-S bal crop (2s) | 727 (4.93%) | **0.795017** | 146 | 283 | 0 |
| **`FINAL_div60.csv`** | 20% `r8` + 20% CNX-S full (4s) + 30% EffV2M crop (4s) + 30% CNX-S bal crop (2s) | 737 (5.00%) | **0.716753** | 165 | 281 | 29 |
| **`effv2m_crop4_match.csv`** | EffNetV2-M 75%-crop, 4 seeds (42–45) | 746 (5.06%) | **0.697299** | 328 | 114 | 281 |
| **`cnxs_crop_balanced_match.csv`** | ConvNeXt-S 75%-crop balanced c0/c4 ×2, 2 seeds (42–43) | 827 (5.61%) | **0.357630*** | 285 | 410 | 183 |

  *\*`cnxs_crop_balanced_match.csv` required `m = 0.357630` (below the `[0.5, 3]` guardrail; `m = 0.5` still left 732 c0 rows = 4.97%) because it stacked three class-0 boosts (`r8` already boosted + extra ×2 on pseudo-labels + ×2 labeled oversampling). Inside `FINAL_div` and `FINAL_div60`, the post-blend multiplier stays cleanly in `[0.5, 3]` and every class count (0–9) stays within ±9 rows of the 0.8787 reference.*

- **Conclusion:** Our 2-seed share-matched EffV2M 75%-crop already scored **0.8770** (+0.0024 over uncropped EffV2M 0.8746). Pooling 4 EffV2M crop seeds + balanced ConvNeXt-S crop + full-frame ConvNeXt-S + `r8` teacher into `FINAL_div.csv` gives maximum cross-architecture and cross-scale (full-frame + 75% crop) diversity with clean class-0 calibration (`m = 0.7950`).

---

## 6. Lessons Learned

1. **What actually moved the score (ranked by impact):**
   - **Data cleaning & grouped splits** (~+0.010+ LB: 0.849 → 0.859 on a single model; removing 333 aliens and fixing 997 bright swapped-label copies).
   - **Iterative soft pseudo-labeling on the large unlabeled test set** (+0.007–0.015 LB across rounds `r1`–`r9`, leveraging 14,736 test images vs 3,995 train images).
   - **Resolution & central cropping** (+0.0054 LB from 256 → 320 px; +0.0020–0.0033 LB on single models from central 75% crop trained end-to-end).
   - **Multi-backbone ensembling & single class-0 calibration** (+0.002–0.004 LB combining ConvNeXt-S, EfficientNetV2-M, and ConvNeXt-DINOv3 + correcting systematic class-0 under-prediction).
   - **What did NOT help:** Larger backbones (ConvNeXt-B, Swin-B), 384 px upsampling, per-class 10-way bias tuning (`C3` overfit OOF), raw Saerens EM (calibration artifact), narrowing augmentation to match marginal test quantiles (`D1`), and near-duplicate overrides.
2. **Leakage trap:** Grouping only exact pixels failed to catch bright noisy copies of clean training galaxies, invalidating the early V1/V2 fold-0 comparison. Near-duplicate/copy groups **must** share folds, and OOF on global pseudo-label runs must never be treated as an unbiased ablation metric.
3. **Public LB noise (~±0.002):** Seed-only variation moved single 2-seed models by 0.0022 (`E10` 0.8742 vs `E11` 0.8720). Treating differences < 0.003 as ties prevented chasing noise on the top cluster (0.8768–0.8787).
4. **Never stack class-0 boosts blindly:** Because `r8` already embedded Mohab's class-0 ×2 boost (4.70%), adding another ×2 pseudo-label boost pushed EffV2M crop to 5.01–5.14%, and adding ×2 oversampling pushed balanced ConvNeXt-S crop to 5.61% (requiring `m = 0.358` to undo). Post-blend **share matching** (single multiplier `m` to hit exact 689 rows = 4.68%) prevents double/triple boosting cleanly.

---

## 7. Final Selection & Rationale

See `artifacts/final/SUBMIT.md` for full submission details. Our recommended two final picks for the private leaderboard are:

1. **Pick 1 — `an2dl-dec4/subs/FINAL_div.csv`:** Equal-weight 4-family ensemble (25% `r8` teacher [ConvNeXt-S + EffV2M + ConvNeXt-DINOv3], 25% full-frame ConvNeXt-S S01+S23, 25% 4-seed EffV2M 75%-crop, 25% 2-seed balanced ConvNeXt-S 75%-crop), share-matched to exact 689 class-0 rows (`m = 0.795017`). It combines the broadest set of architectures, training views (full-frame + 75% crop), TTA (D8 + TTA16), and seeds while keeping all 10 class counts within ±9 rows of the team-best reference — making it the safest bet against private-LB variance.
2. **Pick 2 — `avg_all_class0_x2.csv` (scored `0.8787`, Kaggle submission `59401409`):** Verified team-best full-frame multi-backbone ensemble (40% ConvNeXt-S 12 models, 40% EffV2M 6 models, 20% ConvNeXt-DINOv3 2 models, class-0 ×2). Differs from `FINAL_div.csv` on 146 labels (99.01% agreement), providing an ideal uncorrelated hedge in case full-frame dominates crop on the private split.

---

## 8. Complete Public Leaderboard Submission Table (Sorted by Score)

All **124** team submissions recorded on Kaggle for `an2dl2627`, sorted descending by public weighted F1:

| # | File | What it is | Date | Public LB |
|---:|---|---|---|---:|
| 1 | `avg_all_class0_x2.csv` | 40% convnext small (12 models), 40% effnetv2 m (6), 20% convnext dinov3 (2), class 0 probs x2 | 2026-12-05 | **0.8787** |
| 2 | `avg_crop_models_and_best.csv` | 60% the cropped runs avg, 40% the 0.8787 avg, class 0 x1.5 | 2026-12-06 | **0.8782** |
| 3 | `avg_crop_models_14.csv` | avg of all cropped runs: half convnext (8 models), half effnet (6 models), class 0 x1.25 | 2026-12-07 | **0.8781** |
| 4 | `convnext320_crop75_pl9.csv` | convnext small 320 crop 75, 2 new seeds, 9th round pseudo labels made from the cropped models | 2026-12-07 | **0.8780** |
| 5 | `avg_crop_models.csv` | avg of the cropped runs only: half convnext (crop 75 + crop 60), half effnet crop 75, class 0 x1.25 | 2026-12-06 | **0.8778** |
| 6 | `convnext320_crop75_pl8.csv` | same as convnext320_full_pl8_class0 but images cropped to the central 75% before resizing to 320 (zoom on the galaxy) | 2026-12-06 | **0.8778** |
| 7 | `avg_crop_models_14_and_best.csv` | 60% all cropped runs avg (14 models), 40% the 0.8787 avg, class 0 x1.5 | 2026-12-07 | **0.8775** |
| 8 | `convnext320_crop60_pl8.csv` | same as convnext320_crop75_pl8 but a stronger crop, central 60% of the image | 2026-12-06 | **0.8774** |
| 9 | `avg_best_and_crop_half.csv` | half the 0.8787 avg, half the convnext crop 75 run (0.8778), class 0 x1.5 | 2026-12-06 | **0.8772** |
| 10 | `effv2m_crop_match.csv` | EffV2M 75%-crop (2 seeds: 42–43), r8 c0×2 teacher, TTA16, share-matched to 689 c0 rows (m=0.7206) | 2026-12-06 | **0.8770** |
| 11 | `r7_c0x2.csv` | Recovered r7 teacher probabilities with class-0 ×2 multiplier before argmax | 2026-12-06 | **0.8769** |
| 12 | `avg_all_r8_class0_x2.csv` | same as avg_all_r8_class0_x15 but class 0 x2 | 2026-12-06 | **0.8769** |
| 13 | `avg_all_r8_nocrop_class0_x15.csv` | same but without the cropped convnext run, class 0 x1.5 | 2026-12-06 | **0.8769** |
| 14 | `avg_all_r8_class0_x15.csv` | the 0.8787 avg (half) + all 8th round runs (convnext, convnext crop, effnet 320 and 384), class 0 probs x1.5 | 2026-12-06 | **0.8769** |
| 15 | `avg_best_class0_x2.csv` | same as the 0.8752 avg but class 0 probs x2 before argmax (class 0 is under predicted, helped in cv on every 5 fold run) | 2026-12-05 | **0.8769** |
| 16 | `final_v1_c0x2.csv` | Equal weight: r7 teacher + S01 (2 seeds plain r7 CNX-S 320), post-blend class-0 ×2 | 2026-12-06 | **0.8768** |
| 17 | `FINAL_c0x2.csv` | Equal weight: r7 teacher + CNX-S 320 (S01 + S23, 4 seeds), post-blend class-0 ×2 | 2026-12-06 | **0.8768** |
| 18 | `avg_best_class0_x3.csv` | same as the 0.8752 avg but class 0 probs x3 | 2026-12-05 | **0.8767** |
| 19 | `effnetv2m_320_crop75_pl8.csv` | effnetv2 m 320 all data 2 seeds, 8th round pseudo labels, central 75% crop | 2026-12-06 | **0.8765** |
| 20 | `avg_cnxs_dinov3_effv2m.csv` | avg of convnext small 4 seeds, convnext small more pseudo, convnext dinov3 and effnetv2 m | 2026-12-05 | **0.8752** |
| 21 | `avg_cnx8_effv2m4_dino.csv` | 40% convnext small 8 models, 40% effnetv2 m 4 seeds, 20% convnext dinov3 | 2026-12-05 | **0.8747** |
| 22 | `effnetv2m_320_full_pl8.csv` | effnetv2 m 320 all data 2 seeds, 8th round pseudo labels (class 0 boosted) | 2026-12-06 | **0.8746** |
| 23 | `convnext320_full_pl8_class0.csv` | convnext small 320 all data 2 seeds, 2x pseudo per epoch, 8th round pseudo labels where class 0 was boosted x2 before sharpening, no boost at the end | 2026-12-06 | **0.8745** |
| 24 | `avg_cnx8_effv2m4.csv` | half convnext small (8 models: 4 pl5 + 4 more pseudo), half effnetv2 m (4 seeds) | 2026-12-05 | **0.8745** |
| 25 | `avg_cnxs_effv2m_half.csv` | half convnext small (4 seeds pl5 + 2 seeds more pseudo), half effnetv2 m, no dinov3 | 2026-12-05 | **0.8745** |
| 26 | `convnext320_full_pl6_more_pseudo.csv` | convnext small 320 on all data, 2 seeds, 6th round pseudo labels, 2x pseudo imgs per epoch and 20 epochs | 2026-12-05 | **0.8743** |
| 27 | `convnext320_full_4seeds_pl5.csv` | convnext small 320 on all data, 4 seeds, 5th round pseudo labels (from the 4 seed one) | 2026-12-02 | **0.8743** |
| 28 | `convnext320_full_2seeds.csv` | convnext small 320 trained on all data (no val), 2 seeds, 4th round pseudo labels | 2026-12-02 | **0.8742** |
| 29 | `effnetv2m_320_full_pl6.csv` | efficientnetv2 m 320, all data, 2 seeds, 6th round pseudo labels | 2026-12-05 | **0.8740** |
| 30 | `convnext320_full_pl7_more_pseudo.csv` | convnext small 320 all data, 2 seeds, 2x pseudo per epoch, 7th round pseudo labels (from convnext + effnet + dinov3 avg) | 2026-12-05 | **0.8739** |
| 31 | `effnetv2m_320_full_4seeds.csv` | effnetv2 m 320, all data, 4 seeds, 6th round pseudo labels | 2026-12-05 | **0.8736** |
| 32 | `avg_cnxs4seeds_cnxb.csv` | avg of the 4 seed convnext small (pl5) and the 2 seed convnext base | 2026-12-05 | **0.8736** |
| 33 | `convnext320_full_8seeds.csv` | avg of the 8 full data convnext 320 models (4 with pl4 + 4 with pl5) | 2026-12-02 | **0.8735** |
| 34 | `d1_e13_8model_blend.csv` | 8-model equal blend: 4 seeds D1 proposed aug + 4 seeds E13 (all r5) | 2026-12-05 | **0.8732** |
| 35 | `convnext320_full_4seeds.csv` | convnext small 320 on all data, 4 seeds averaged, 4th round pseudo labels | 2026-12-02 | **0.8732** |
| 36 | `convnext_base320_full_pl6.csv` | convnext base 320 on all data, 2 seeds, 6th round pseudo labels | 2026-12-05 | **0.8728** |
| 37 | `avg_cnx320full_swinfull.csv` | avg of the full data convnext 320 and full data swin small | 2026-12-02 | **0.8721** |
| 38 | `convnext320_full_seeds23.csv` | same as convnext320_full_2seeds but 2 other seeds, to see the seed noise | 2026-12-02 | **0.8720** |
| 39 | `convnext320_pl2.csv` | convnext small at 320px + 2nd round pseudo labels, cv 0.878 | 2026-12-02 | **0.8716** |
| 40 | `avg_swin_cnx320_cnx384_full.csv` | avg of swin small, convnext 320, convnext 384 and convnext 320 full data | 2026-12-02 | **0.8715** |
| 41 | `avg_cnx320_folds_full.csv` | avg of convnext 320 5 fold models + the 2 full data ones | 2026-12-02 | **0.8715** |
| 42 | `avg_swin_cnx320_cnx384.csv` | avg of swin small + convnext small 320 + convnext small 384 | 2026-12-02 | **0.8715** |
| 43 | `d1_full4seeds_r5_newaug.csv` | ConvNeXt-S 320, 4 seeds, r5 pseudo-labels, proposed test-matched augmentation (dropped) | 2026-12-05 | **0.8713** |
| 44 | `convnext384_pl3.csv` | convnext small at 384px + 3rd round pseudo labels, cv 0.876 | 2026-12-02 | **0.8700** |
| 45 | `avg_4models.csv` | avg of the 4 pseudo label models (cnx small 256, cnx base, swin small, cnx small 320) | 2026-12-02 | **0.8700** |
| 46 | `avg_cnx320_cnx384.csv` | avg of convnext small 320 and 384 | 2026-12-02 | **0.8697** |
| 47 | `submission_swin_convnext_50_50.csv` | Teammate 50/50 blend of Swin-S and ConvNeXt-S | 2026-12-07 | **0.8696** |
| 48 | `avg_cnxs_swin_cnx320.csv` | avg of convnext small 256, swin small and convnext small 320, no convnext base | 2026-12-02 | **0.8694** |
| 49 | `avg_cnxs_cnxb_swin.csv` | avg of convnext small, convnext base and swin small (all with pseudo labels) | 2026-12-02 | **0.8691** |
| 50 | `convnext_dinov3_320_full_pl6.csv` | convnext small with the dinov3 weights, 320, all data, 2 seeds, 6th round pseudo labels | 2026-12-05 | **0.8686** |
| 51 | `candidate-round12-milestone1-clean-supervised-7cfd9471daf2.csv` | Teammate clean-data supervised milestone candidate (round 12) | 2026-12-07 | **0.8678** |
| 52 | `b2_e3e4.csv` | avg of convnext small pseudo + convnext base pseudo | 2026-12-01 | **0.8667** |
| 53 | `submission_e5-convnext-r2-full256.csv` | Teammate ConvNeXt-S 256 full-data r2 pseudo-labels | 2026-12-07 | **0.8663** |
| 54 | `submission_e3-cnxs-pl.csv` | convnext small + pseudo labels from the first model, cv 0.879 (prob a bit inflated) | 2026-12-01 | **0.8662** |
| 55 | `swin_s_full_2seeds.csv` | swin small 224 trained on all data, 2 seeds, 4th round pseudo labels | 2026-12-02 | **0.8650** |
| 56 | `submission_e4-cnxb-pl.csv` | convnext base + pseudo labels from the blend, 25 epochs, cv 0.866 | 2026-12-01 | **0.8647** |
| 57 | `swin_b_pl3.csv` | swin base 224 + 3rd round pseudo labels, cv 0.861 | 2026-12-02 | **0.8641** |
| 58 | `dinov2_b_2folds.csv` | dinov2 vit base 252px + 3rd round pseudo labels, only 2 folds, cv ~0.868 | 2026-12-02 | **0.8639** |
| 59 | `swin_s_pl2.csv` | swin small 224 + 2nd round pseudo labels, cv 0.866 | 2026-12-02 | **0.8638** |
| 60 | `submission_e5-swins-pl2-w10-final.csv` | Teammate Swin-S pl2 (weight 1.0) final | 2026-12-07 | **0.8624** |
| 61 | `candidate-round7-confirmed-6eb216684568.csv` | Teammate confirmed candidate (round 7) | 2026-12-06 | **0.8622** |
| 62 | `submission_e5-swins-r3-f04 crop.csv` | Teammate Swin-S r3 fold 0–4 with crop | 2026-12-06 | **0.8607** |
| 63 | `submission_e5-swins-r3-f04.csv` | Teammate Swin-S r3 folds 0–4 | 2026-12-06 | **0.8607** |
| 64 | `submission_e5-swins-pl2-w10-f04.csv` | Teammate Swin-S pl2 (weight 1.0) folds 0–4 | 2026-12-06 | **0.8589** |
| 65 | `submission_e1-cnxs.csv` | convnext small on cleaned train (removed the alien imgs, fixed the swapped labels) + color/blur aug, 5 folds, cv 0.846 | 2026-12-01 | **0.8589** |
| 66 | `submission_e5-swins-pl2-w05-f04.csv` | Teammate Swin-S pl2 (weight 0.5) folds 0–4 | 2026-12-06 | **0.8579** |
| 67 | `b1_e1e2.csv` | avg of convnext small and effnetv2 s, cv 0.852 | 2026-12-01 | **0.8574** |
| 68 | `submission_BL18.csv` | Equal 6-way blend: BL11b (4 members) + V1_3f + V2 fold 0 | 2026-11-30 | **0.8493** |
| 69 | `submission_BL14.csv` | Equal 5-way blend: H1 (5f) + H2_4f + Haseeb CNX-S + Haseeb SwinV2 + V2 fold 0 | 2026-11-29 | **0.8493** |
| 70 | `submission_BL15.csv` | Equal 5-way blend: H1 (5f) + H2_4f + Haseeb CNX-S + Haseeb SwinV2 + V1 fold 0 | 2026-11-29 | **0.8489** |
| 71 | `submission_BL17.csv` | Equal 5-way blend: BL11b (4 members) + V1_3f (V1 folds 0, 2, 3) | 2026-11-30 | **0.8488** |
| 72 | `submission_BL11.csv` | Equal 4-way blend: H1 (5f) + H2_3f + Haseeb CNX-S + Haseeb SwinV2-B | 2026-11-29 | **0.8483** |
| 73 | `submission_BL12.csv` | Equal 4-way blend: H1 (5f) + H2_3f + Haseeb run 06 CNX-S PL + Haseeb run 07 SwinV2 PL | 2026-11-29 | **0.8480** |
| 74 | `submission_BL13.csv` | Equal 5-way blend: BL12 + Haseeb run 04 ConvNeXt-B | 2026-11-29 | **0.8479** |
| 75 | `submission_BL11b.csv` | Equal 4-way blend: H1 (5f) + H2_4f + Haseeb CNX-S + Haseeb SwinV2-B | 2026-11-29 | **0.8474** |
| 76 | `submission_BL10.csv` | Equal 3-way blend: H1 (5f) + H2_3f + Haseeb CNX-S | 2026-11-29 | **0.8471** |
| 77 | `submission_BL16.csv` | Earlier-phase pre-cleaning ensemble variant BL16 | 2026-11-29 | **0.8468** |
| 78 | `candidate-E16-locked-member0-test-616bbd828626.csv` | Teammate candidate E16 locked member 0 | 2026-12-04 | **0.8444** |
| 79 | `submission_BL9.csv` | Equal 2-way blend: H1 ConvNeXt-B (5f) + H2 ConvNeXtV2-B (3f: folds 0, 2, 4) | 2026-11-29 | **0.8432** |
| 80 | `submission_H2_4f.csv` | H2 ConvNeXtV2-Base 384 (4 folds: 0, 1, 2, 4; raw train) | 2026-11-29 | **0.8431** |
| 81 | `submission_V1_3f.csv` | V1 clean-sky H2 ConvNeXtV2-Base 384 (3 folds: 0, 2, 3; 3,303 rows) | 2026-11-29 | **0.8416** |
| 82 | `submission_H1_cv.csv` | H1 ConvNeXt-Base 288 5-fold CV (raw 4,328 train) | 2026-11-28 | **0.8403** |
| 83 | `submission_4.csv` | Teammate submission 4 | 2026-11-29 | **0.8388** |
| 84 | `submission_H2_3f.csv` | H2 ConvNeXtV2-Base 384 (3 folds: 0, 2, 4; raw train) | 2026-11-29 | **0.8388** |
| 85 | `submission_step4_best_single.csv` | step 4 best | 2026-11-29 | **0.8380** |
| 86 | `submission_step3c_convnext_optuna.csv` | Haseeb ConvNeXt-S (Optuna-tuned, 3,297 clean OOF 0.7703) | 2026-11-28 | **0.8380** |
| 87 | `submission_step3_best.csv` | Teammate step-3 best ConvNeXt model | 2026-11-28 | **0.8380** |
| 88 | `submission_BL1.csv` | Earlier-phase Stage-H blend BL1 | 2026-11-28 | **0.8377** |
| 89 | `candidate-round6-peer-diagnostic-110c58028cbf.csv` | Teammate peer diagnostic candidate (round 6) | 2026-12-05 | **0.8368** |
| 90 | `candidate-E10-finetune-zoobot_small-test-c0b1517a1b0c.csv` | Teammate fine-tune candidate (non-final diagnostic) | 2026-12-04 | **0.8347** |
| 91 | `submission_V1_f0.csv` | V1 clean-sky fold 0 (2,635 train rows; clean OOF 0.8026 on 668 rows) | 2026-11-29 | **0.8327** |
| 92 | `submission_CLEAN_V1_fold0.csv` | V1 clean-sky fold 0 (initial Kaggle export, identical to V1_f0) | 2026-11-29 | **0.8327** |
| 93 | `submission_step3_best.csv` | Teammate step-3 best ConvNeXt model | 2026-11-28 | **0.8312** |
| 94 | `submission-V1-New.csv` | Teammate V1-New submission | 2026-12-02 | **0.8302** |
| 95 | `submission_E2.csv` | Equal blend of D1 + D2 (pre-cleaning ConvNeXt-T/S pseudo-label) | 2026-11-27 | **0.8301** |
| 96 | `submission_E1.csv` | Equal blend of D1 + B7 (pre-cleaning ConvNeXt-T PL + ConvNeXt-S) | 2026-11-27 | **0.8301** |
| 97 | `submission_H2_fixed_f4.csv` | H2 ConvNeXtV2-Base 384 fold 4 standalone (OOF 0.8059) | 2026-11-29 | **0.8295** |
| 98 | `submission_D1.csv` | D1 ConvNeXt-Tiny 5-fold with fold-local pseudo-labels (raw 4,328 train, OOF 0.7994) | 2026-11-27 | **0.8281** |
| 99 | `submission_D1.csv` | D1 ConvNeXt-Tiny 5-fold with fold-local pseudo-labels (raw 4,328 train, OOF 0.7994) | 2026-11-27 | **0.8281** |
| 100 | `submission_B7.csv` | B7 ConvNeXt-Small ImageNet-1K 5-fold (raw 4,328 train, OOF 0.7989) | 2026-11-27 | **0.8265** |
| 101 | `submission_CLEAN_V2_fold0.csv` | V2 relabeled high-sky fold 0 (3,018 train rows; clean OOF 0.8082 on 668 rows) | 2026-11-29 | **0.8248** |
| 102 | `submission_V2_f0.csv` | V2 relabeled high-sky fold 0 (re-export, identical to CLEAN_V2_fold0) | 2026-11-29 | **0.8248** |
| 103 | `candidate-round5-supervised-five-fold-05b83ba684b0.csv` | Teammate supervised 5-fold candidate (round 5) | 2026-12-05 | **0.8243** |
| 104 | `submission-V2.csv` | Teammate V2 submission | 2026-12-03 | **0.8237** |
| 105 | `submission_B1.csv` | B1 ConvNeXt-Tiny ImageNet-1K 5-fold baseline (raw 4,328 train, OOF 0.7940) | 2026-11-27 | **0.8221** |
| 106 | `submission_S3_k3_t10_a07.csv` | S3 multi-prototype cosine refinement on B1 embeddings (k=3, T=0.10, alpha=0.7) | 2026-11-27 | **0.8213** |
| 107 | `submission-02.csv` | Teammate exploratory submission-02 | 2026-11-30 | **0.8208** |
| 108 | `submission-01.csv` | Teammate exploratory submission-01 | 2026-11-30 | **0.8208** |
| 109 | `submission_step3a_shift_aug_mixup.csv` | Teammate step-3a shift augmentation + mixup experiment | 2026-11-28 | **0.8201** |
| 110 | `submission_C2.csv` | C2 weighted blend of B7/B1/B8 (0.50/0.40/0.10, OOF 0.8038) | 2026-11-27 | **0.8199** |
| 111 | `submission_C1.csv` | C1 equal blend of B7/B1/B8 (OOF 0.8002) | 2026-11-27 | **0.8199** |
| 112 | `submission_baseline.csv` | baseline submission 25/11/2026 first haseeb | 2026-11-25 | **0.8199** |
| 113 | `submission_HASEEB_SWINV2.csv` | Haseeb SwinV2-Base standalone (clean OOF 0.7550) | 2026-11-29 | **0.8175** |
| 114 | `submission-resnet-full.csv` | Teammate ResNet full-data baseline | 2026-11-26 | **0.8167** |
| 115 | `submission-four-model-labels.csv` | Teammate 4-model label-level blend | 2026-11-27 | **0.8157** |
| 116 | `candidate-E21-supervised-final-test-32e4d81a562f.csv` | Teammate E21 supervised candidate | 2026-12-05 | **0.8154** |
| 117 | `candidate-E21-supervised-final-test-32e4d81a562f.csv` | Teammate E21 supervised candidate | 2026-12-05 | **0.8154** |
| 118 | `submission-clean-labels.csv` | should have looked at the data first | 2026-11-27 | **0.8152** |
| 119 | `submission-03.csv` | Teammate exploratory submission-03 | 2026-11-30 | **0.8150** |
| 120 | `submission_C3.csv` | C3 cross-fitted per-class log-prob offsets on C2 (OOF 0.8172 -> LB 0.8131, overfit) | 2026-11-27 | **0.8131** |
| 121 | `submission.csv` | Initial baseline submission (ConvNeXt-T + EffNet-B2 fold-0 pair) | 2026-11-25 | **0.8131** |
| 122 | `submission.csv` | swin transformer | 2026-11-26 | **0.8105** |
| 123 | `submission_B8.csv` | B8 EfficientNet-B2 5-fold baseline (raw 4,328 train, OOF 0.7633) | 2026-11-27 | **0.7831** |
| 124 | `submission.csv` | DINOv2 fully frozen | 2026-12-04 | **0.5663** |
