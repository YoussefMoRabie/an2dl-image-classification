# Ranked Ideas to Beat 0.8787 (Honest Assessment)

**Current status:** Team best public LB is **`0.8787`** (`avg_all_class0_x2.csv`, 20 full-frame models). Five distinct full/crop blends now sit in `0.8775–0.8787` (within ±0.002 public LB noise); our `FINAL_div.csv` scored **`0.8779`**.  
**Remaining compute:** **18.24 / 30.00 Kaggle GPU hours** remaining (0 reserved), T4×2 only, max 2 active sessions, ~1 day left, recent T4×2 queue waits 2–6 hours.  
**Honest OOF benchmarks used below (zero pseudo-labels, zero leakage):**
1. **`E1 + E2` (`n = 2,998` `is_eval` rows across all 5 grouped folds):** Supervised `ConvNeXt-S 256` (`0.84607`) + supervised `EffNetV2-S 256` (`0.84530`), equal mean **`0.85168`**, 265 cross-architecture disagreements.
2. **`D1-A` full + crop OOF (`n = 1,199` `is_eval` rows, grouped folds 0–1):** Supervised `ConvNeXt-S 320` (`0.83968` at 100%, `0.84221` at 90%, `0.83511` at 85%, `0.83226` at 75%).

---

## Plain-Truth Bottom Line (Read First)

**Nothing remaining within ~1 day and ≤ 8 Kaggle T4 GPU hours has a high-confidence *expected* gain ≥ +0.003 over `0.8787` (i.e., reaching ≥ `0.8817`).**

Here is the quantitative evidence why:
1. **The ensemble ceiling is already tight:** Mohab's 20-model full-frame ensemble (`r8`, `0.8787`) and newly uploaded 14-model crop ensemble (`r9`, `0.8781`) agree on **99.09% of all 14,736 test rows** (only **134 disagreements**). Even an oracle on half of those disagreements adds at most ~`+0.0045`; any realistic CPU combination/decoding improvement on our existing models has an expected gain of **`+0.0005` to `+0.0015`** (plausibly nudging `0.8787` → `0.879–0.880`, **not** `+0.003`).
2. **Where the remaining error lives (error budget on 2,998 honest `E1+E2` OOF rows):** **60.9%** of total weighted-F1 loss comes from just three visually ambiguous classes: **Class 7 (24.1% of error, F1 0.760)**, **Class 0 (22.2% of error, F1 0.460, recall 0.350)**, and **Class 6 (14.6% of error, F1 0.790)**. Top confusion pairs: `0→7` (50), `7→6` (38), `6→7` (34), `0→3` (26), `7→0` (20).
3. **Why top LB teams sit near ~0.886 (+0.007 above us):** Likely a combination of (a) **much larger orthogonal foundation backbones** (e.g., 300M–600M ViTs like `EVA-02-Large-448`, `DINOv2-Large-reg4-518`, `SigLIP-SO400M`, `ConvNeXt-Large-CLIP-384` trained on A100/H100/4090 hardware) breaking out of our 50M-param ImageNet-22k CNN echo chamber (`r1→r9` kept 96.4% of test at threshold 0.70, forcing every new CNN to memorize the same teacher errors), and/or (b) **unbiased training weights** (we just discovered all 997 bright copies in `train_list.csv` have `weight=1.0` and belong *exclusively* to classes `{2, 3, 5, 6}`, overweighting those 4 classes by **1.67×** in every training run!).
4. **GPU launch decision:** Under the strict gate (*"launch GPU ideas only if expected gain is clearly above the noise [≥ +0.003], fits in remaining time incl. queue risk, and ≤ 8 GPU hours"*), **zero GPU runs are launched**. Our highest-upside GPU idea (#1 below) has a realistic median gain of **`+0.0015` to `+0.0025`** (tail upside `+0.003–0.004`, downside `0.000` if ViTs trail CNNs on 3,995 rows as `Swin`/`DINOv2-B-252` did), which does **not** clear "clearly above +0.003" given 2–6h T4×2 queue risk. If you want to take that ~4 GPU-hour high-variance swing anyway, its exact spec is in Idea #1 below.

---

## Ranked Ideas (Highest Plausible Gain → Lowest)

### Rank 1 (GPU, NOT launched — highest ceiling, only idea with tail upside ≥ +0.003)
**Orthogonal Large Foundation Backbone at Crop75 + Group-Debiased Weights + High-Confidence Consensus PL**
- **Exact proposal:** Train `eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` (86M ViT, MIM+IN22k, native 448×448) or `convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384` (200M CLIP-LAION2B, 384×384) or `vit_large_patch14_reg4_dinov2.lvd142m` (304M self-supervised, 336×336) at **central 75% crop**, with:
  1. **Group-debiased sample weights** (`weight = 1 / group_size`, i.e., `0.5` on paired source + bright copy) to eliminate the **1.67× training-prior bias toward `{2, 3, 5, 6}`** we discovered in `train_list.csv` (which alone gave **`+0.00315`** on 2,998 honest `E1+E2` OOF rows via pure Bayes prior correction!).
  2. **High-confidence consensus pseudo-labels** (`0.5·r8 + 0.5·r9`, unsharpened, threshold **≥ 0.85–0.90** instead of 0.70, keeping ~75–80% of test instead of 96.4%) to break the `r1→r9` echo chamber on ambiguous class 0/6/7 rows.
  3. **Lower label smoothing (`0.05`) + 16-view TTA.**
- **Why it could work here:** All 34 models in `r8` + `r9` are ~50M supervised ImageNet-22k CNNs (`ConvNeXt-S`, `EffV2M`) plus 2 uncropped `ConvNeXt-S DINOv3` seeds (which added `+0.0007` despite scoring 0.8686 solo). Global ViT self-attention (MIM/DINOv2) or LAION-2B CLIP pretraining at 384–448 px on crop75 directly targets the 60.9% fine-grained morphology error budget in Classes 0, 6, and 7.
- **How to test honestly without public LB:** First run a **2-fold zero-PL honest CV** on folds 0–1 (1,199 `is_eval` rows) directly comparable to `D1-A = 0.83968`, and check both solo OOF and `0.5·D1-A + 0.5·new_model` OOF. Only proceed to full-data if solo or blend beats `D1-A` by ≥ +0.010.
- **Cost:** ~1.5–2.5 GPU hours for 2-fold honest CV + ~3.5–4.5 GPU hours for 2 full-data seeds (**5–7 GPU hours total**, **high queue risk**: two sequential T4×2 commits could take 8–16h wall clock in today's queues).
- **Expected gain:** Median **`+0.0015` to `+0.0025`** over `0.8787` (tail upside `+0.003–0.005`, downside `0.000`).
- **Risk:** Earlier ViTs/larger CNNs underperformed `ConvNeXt-S 320` on 3,995 rows (`DINOv2-B 252` 0.8639, `Swin-S/B` 0.864–0.865, `ConvNeXt-B` 0.8728); 304M ViTs risk OOM or >4h wall time on 15 GB T4. **Not launched** because median expected gain does not clearly exceed +0.003 under queue risk.

---

### Rank 2 (CPU, EXECUTED NOW — strongest zero-GPU gain)
**Clean `r8 + r9` (and Full 44-Model Team Mega-Ensemble) Fixing Mohab's Double Class-0 Boost Bug**
- **Why it could work here:** `mohabahmedbahnassy/an2dl-meta` now contains **`pseudo_r9.npy`** (Mohab's 14-model crop ensemble, LB **`0.8781`**). When Mohab blended `r9` + `r8` (`avg_crop_models_14_and_best.csv`), he applied **`class-0 ×1.5`** on top of two *already class-0-boosted* ensembles (`r8` = 4.70% c0, `r9` = 4.72% c0), inflating class-0 to **~768 rows (5.21%)** and dropping LB to **`0.8775`** (worse than *both* parents!). Meanwhile, our `FINAL_div.csv` (`0.8779`) did not include `r9` at all. Combining `r8` (20 full-frame, `0.8787`) + `r9` (14 crop, `0.8781`) — both standalone (`r8_r9_match.csv`) and with our 4-seed TTA16 `EffV2M crop` + `CNX-S` (`mega_fullcrop_match.csv`, 44 models) — with **exact share-matching to 689 rows (`m = 0.9465` / `0.9138`)** fixes the double-boost bug cleanly.
- **How to test honestly without public LB:** Arithmetic mean + exact 4.68% share-matching validated on `E1+E2` (`n = 2,998` honest OOF rows): `0.85168 → 0.85590 (+0.00422)` vs plain argmax, and preventing double-boost avoided a **`−0.00377`** drop we reproduced on boosted `E1+E2`. (The marginal lift of adding `r9` to `r8` itself cannot be measured on OOF because both are full-data pseudo-label ensembles.)
- **Cost:** < 5 seconds CPU, 0 GPU hours, 0 queue risk.
- **Expected gain:** **`+0.0005` to `+0.0015`** over `0.8787` (realistic LB `0.8785–0.8800`; below the +0.003 noise threshold, but strictly dominant risk-adjusted improvement over `avg_crop_models_14_and_best` and `FINAL_div`).
- **Risk:** Very low (`r8_r9_match.csv` differs on only **76** rows from `0.8787` and **56** rows from `r9`).

---

### Rank 3 (CPU, EXECUTED NOW — principled metric-optimal decoding)
**Zero-Parameter Bayes-Optimal Expected Weighted-F1 Decoding (on Unboosted Probabilities)**
- **Why it could work here:** Support-weighted F1 is **not** maximized by `argmax(p)` when an ambiguous class like Class 0 is under-predicted (`N_hat_0 < N_0`). Maximizing expected support-weighted F1 via coordinate ascent:
  $$\hat{y}_i = \arg\max_c \left[\frac{2 w_c}{N_c + \hat{N}_c} P_{ic} - \frac{2 w_c\,\widehat{\text{TP}}_c}{(N_c + \hat{N}_c)^2}\right], \quad N_c = N \pi_{\text{orig}, c}$$
  has **zero fitted parameters** and simultaneously handles class-0 under-prediction *and* borderline 6/7/5/3 trade-offs.
- **Honest OOF validation (`E1+E2`, `n = 2,998` leak-free rows, 5 grouped folds):**
  - `Expected-wF1(pi_orig)` vs plain argmax: **`+0.00530`** (`0.85168 → 0.85698`, **5/5 folds positive**, 95% bootstrap CI **`[+0.00007, +0.01033]`**, `P(>0) = 0.978`).
  - `Expected-wF1(pi_orig)` vs `m0 = 2.0`: **`+0.00246`** (4/5 folds, `P(>0) = 0.946`).
  - `Expected-wF1(pi_orig)` vs exact 4.68% share-matching: **`+0.00108`** (3/5 folds, 95% CI `[−0.00182, +0.00396]`, `P(>0) = 0.781`).
  - On `E1` solo (2,998 rows): **`+0.00316`**; on `D1-A` (1,199 rows): **`+0.00103`**.
  - **Critical safeguard discovered on OOF:** Applying `Expected-wF1` directly to *already-boosted* probabilities double-boosts class 0 and **drops honest OOF by `−0.00383`**! We mathematically confirmed that `r8 / 2.0` recovers `c0 = 598` (`meanP0 = 0.0472`), matching unboosted `r7` (`c0 = 599`, `meanP0 = 0.0473`) to 4 decimals. Therefore, we **first un-boost** `r8` (`÷ 2.0`) and `r9` (`÷ 1.5`) before running `Expected-wF1(pi_orig)`, landing cleanly at **661 class-0 rows (4.49%)** (79 diffs from `0.8787`, 52 diffs from `r8_r9_match.csv`).
- **Cost:** < 5 seconds CPU, 0 GPU hours, 0 queue risk.
- **Expected gain:** **`+0.0005` to `+0.0015`** over share-matched `r8+r9` (matches the `+0.00108` OOF edge over share-matching; below +0.003).
- **Risk:** Low–moderate (relies on `pi_orig` from the 2,998 clean training rows approximating test class priors; lands at 4.49% c0 vs 4.68% in `0.8787`).

---

### Rank 4 (GPU, NOT launched)
**Multi-Crop / Multi-Scale TTA (`75% + 85% + 100%`) on Saved Crop Checkpoints**
- **Why it could work here:** Our 6 saved crop checkpoints (`EffV2M crop` 4 seeds, `CNX-S bal crop` 2 seeds) only ran single-scale 75% TTA. Averaging 75% + 85% (+ 100%) views could recover outer halo/arm context for diffuse galaxies without retraining.
- **How to test honestly without public LB:** **Impossible directly** on the crop checkpoints because all 6 are full-fit (no holdout). On the `D1-A` full-frame-trained OOF proxy (1,199 rows), `100% + 90%` scored `0.84157` (+0.00189 over 100%, but slightly *below* `90%` alone `0.84221`), while `100% + 75%` dropped to `0.83891` (−0.00077) because evaluating far from a model's training scale hurts.
- **Cost:** ~0.8–1.2 GPU hours (inference-only on T4×2) + 2–6h queue wait.
- **Expected gain:** **`+0.0005` to `+0.0010`** on top of a 34-model full+crop ensemble (far below +0.003).
- **Risk:** Evaluating 75%-trained models at 100% can hurt (just as evaluating 100%-trained `D1-A` at 75% lost `−0.0074`).

---

### Rank 5 (GPU, NOT launched)
**Crop75 at Higher Input Resolution (384–448 px) on Existing CNNs (`ConvNeXt-S` / `EffV2M`)**
- **Why it could work here:** 256→320 gave +0.0054 earlier; 384 px on crop75 adds fine-grained capacity for `EffV2M` (whose native ImageNet size is 384–480).
- **How to test honestly without public LB:** 2-fold zero-PL CV on folds 0–1 (1,199 rows) vs `D1-A`.
- **Cost:** ~4–5 GPU hours for 2 full seeds + queue wait.
- **Expected gain:** **`+0.0000` to `+0.0010`**. Native images are only 256×256, so crop75 is **192×192 native pixels** — already upsampled 1.67× at 320 px; upsampling 192 px to 384–448 px adds zero new pixel detail, and full-frame `E8` (384 px) already lost to `E6` (320 px, `0.8700` vs `0.8716`).
- **Risk:** High compute/queue cost for near-zero expected gain.

---

### Rank 6 (GPU, NOT launched)
**Final Pseudo-Label Round (`r10`) from Best Crop + Full Ensemble (`r8 + r9 + ours`)**
- **Why it could work here:** Distilling the combined 44-model full+crop ensemble back into fresh crop/full students could consolidate gains.
- **How to test honestly without public LB:** Impossible cleanly on full-data students (global teacher leaks folds).
- **Cost:** ~4–8 GPU hours (2–4 seeds) + queue risk.
- **Expected gain:** **`+0.0000` to `+0.0008`**. Empirical PL rounds have completely plateaued (`r5` 0.8743 → `r6` 0.8743 → `r7` 0.8739 → `r8` crop 0.8778 → `r9` crop 0.8780), and `r8` vs `r9` already agree on 99.09% of test rows.
- **Risk:** Pure echo-chamber diminishing returns.

---

### Rank 7 (CPU — TESTED & REJECTED)
**Better Combination Rules on Full-Frame vs Crop Disagreements (~282 test rows)**
- **Hypothesis:** Geometric mean, power mean, inverse-entropy/max-prob weighting, or per-family temperature scaling might resolve the 282 full-vs-crop disagreements better than plain arithmetic mean.
- **Honest OOF test (`E1+E2`, 2,998 rows, 265 disagreements):**
  - Arithmetic mean: **`0.85168`**
  - Geometric mean (log-prob): `0.84989` (**−0.00180**)
  - Power mean `g=0.5`: `0.85093` (−0.00076) | `g=2.0`: `0.85137` (−0.00031)
  - Inverse-entropy weighted: `0.85103` (−0.00065) | Max-prob weighted: `0.85135` (−0.00033)
  - Cross-fitted per-model temperature + Arith: `0.85149` (−0.00019) | + Geo: `0.85186` (+0.00017)
- **Honest OOF test (`D1-A` 100% + crop, 1,199 rows):** `D1A+C90` Arith `0.84157` vs Geo `0.84231` (+0.00074); `D1A+C75` Arith `0.83891` vs Geo `0.83811` (−0.00080); `D1A+D1B` identical across all 4 rules (`0.84319`).
- **Test-set impact:** On all 14,736 test rows, arithmetic vs geometric mean differs on only **3 rows** for `full_div + crop_mean` and **2 rows** for `r8 + r9`!
- **Expected gain:** **`~0.0000`**. **Rejected.**

---

### Rank 8 (CPU — TESTED & REJECTED)
**Targeted Class-0 vs Class-7 Adjustment**
- **Hypothesis:** Since 50 of 119 class-0 misses on `E1+E2` (and 23 of 48 on `D1-A`) go to class 7, boosting class 0 *only* against class 7 (or tuning `(m0, m7)`) might recover class-0 recall without harming other classes.
- **Honest OOF test (5-fold cross-fitted on `E1+E2`, 2,998 rows):**
  - Targeted `0-vs-7` only: **`0.84921` (−0.00248 vs plain argmax!)** — hurts because over half of class-0 misses go to classes 3, 2, 5, etc., and distorting only the 0/7 boundary hurts class-7 precision/recall (`F1_7` dropped `0.7596 → 0.7410`).
  - Cross-fitted 2-parameter `(m0, m7)`: `0.85327` (+0.00158 vs argmax, noisy fold `m7 ∈ [0.75, 1.25]`, **worse** than both exact 4.68% share-matching `0.85590` and zero-param `Expected-wF1` `0.85698`).
- **Expected gain:** **`≤ 0.0000`** (negative vs share-matching). **Rejected.**

---

### Rank 9 (CPU — AUDITED & REJECTED)
**Hue-TTA on Out-of-Range-Hue Test Images (~8.66%, 1,276 rows)**
- **Hypothesis:** Models might struggle on the 1,276 test images whose circular YIQ hue falls outside the cleaned train p01–p99 interval (`−157.2°` to `+65.2°`).
- **Direct test-set diagnostic (`test_shift_cleaned.csv` merged with `r8`, `r9`, `CNX-S`, `EffV2M`):**

| Test slice | Count | `r8` mean max-prob | `r8` mean entropy | `r9` mean max-prob | `dis(full, crop)` | `dis(r8, r9)` |
|---|---:|---:|---:|---:|---:|---:|
| In-range hue | 13,458 | 0.8713 | 0.5417 | 0.8781 | 1.88% | 0.89% |
| **OOR hue (8.66%)** | **1,276** | **0.8793** | **0.5047** | **0.8849** | **2.27%** | **1.10%** |
| Sharp (top 90% lap) | 13,262 | 0.8707 | 0.5431 | 0.8774 | 1.92% | 0.94% |
| **Blurry (bot 10% lap)** | **1,474** | **0.8832** | **0.4967** | **0.8898** | **1.90%** | **0.61%** |

- **Why:** `train.py` already applies **full ±180° YIQ hue rotation (`hue_p = 0.5`)** and **3-sigma Gaussian blur (`blur_p = 0.5`)** during training. Models are **more confident and lower entropy** on OOR-hue and blurry test images than on normal test images; excess `r8`-vs-`r9` disagreement on OOR-hue is just **3 images** out of 14,736!
- **Expected gain:** **`~0.0000`** (ceiling `< 0.0005`). **Rejected.**
