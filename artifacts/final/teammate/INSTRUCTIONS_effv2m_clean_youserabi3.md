# Clean-Round EfficientNetV2-M on `youserabi3` (Auto-Fit, Hard Cutoff 18:50 CET)

Trains **2 to 4 clean seeds** of `tf_efficientnetv2_m.in21k_ft_in1k` (`crop75 → 320 px`, D8 TTA) on **100% RGB-unpermuted test images** (`5,035` 8D-flagged rows restored before training & TTA!) with our **`0.8857` `final_perm_all_nor89`** consensus soft teacher.

- **Timing on GPU T4 × 2:** Wave 1 (seeds 42 & 43 in parallel) takes **~1.25 h (~75 min)**; if remaining quota & time before **18:50 CET** allows `>= 16` epochs, Wave 2 (seeds 44 & 45) runs automatically (**~2.5 h total**). Guaranteed to finish before **19:00 CET** via `DEADLINE_UTC = "2026-12-08 17:50:00"`.
- **Start right after** `unpermute-8d-delta-youserabi3.ipynb` finishes (ideally before **15:30 CET** for 4 full seeds, or before **17:15 CET** for 2 full seeds).

## Steps (6 steps)
1. **Create → New Notebook → File → Import Notebook** → upload `effv2m-clean-youserabi3.ipynb`.
2. **Cell 1:** Edit `GPU_HOURS_AVAILABLE` to `youserabi3`'s remaining GPU hours (default `2.5`).
3. **Add Input (3 datasets — no notebooks needed!):**
   - `mohabahmedbahnassy/my-dataset`
   - `mohabahmedbahnassy/an2dl-meta`
   - `youssefrabie22/an2dl-teacher-ab25` (**latest v4**, contains `pseudo_nor89_consensus.npz` + `rgb_perm_8d_all.csv`)
4. **Settings (right panel):** **Accelerator → `GPU T4 x2`** | **Internet → ON** (needed once to download `tf_efficientnetv2_m.in21k_ft_in1k` weights).
5. **Save Version → "Save & Run All (Commit)"**.
6. **Share** the notebook with **`youssefrabie22`** and send Youssef the slug once started!
