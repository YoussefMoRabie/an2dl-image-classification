# Un-Permuted Inference for All 4 Teammate Models (`youserabi3`, ~25–30 min)

Run this single notebook on **`youserabi3`** to un-permute the 4,804 RGB-permuted test images for **all 4 teammate ViT-Large models** in priority order (`DINOv3-L` → `EVA-02-L` → `Haseeb DINOv2 22 ep` → `Belal DINOv2 11 ep`).

- **Expected time:** **~25–30 min** on **GPU T4 × 2** (`GPU_HOURS_AVAILABLE = 1.0`, **Internet OFF**).
- **Outputs saved immediately after each model:** `unperm_dinov3l_best_s42.npy`, `unperm_eva02l_best_s42.npy`, `unperm_dinov2l_best_s43.npy`, `unperm_dinov2l_belal_s43.npy`, `unperm_manifest.json`, `unperm_ids.csv`.
- Any unattached notebook is automatically skipped (no crash).

## Steps (6 steps)
1. **Create → New Notebook → File → Import Notebook** → upload `unpermute-all-youserabi3.ipynb`.
2. **Add Input (Datasets):**
   - `mohabahmedbahnassy/my-dataset`
   - `youssefrabie22/an2dl-teacher-ab25` (**latest version / v2**, contains `rgb_perm_flagged.csv`)
3. **Add Input (Notebooks → "Your Work" / "Shared with you"):**
   - **Your Work:** `youserabi3/notebookef6a65ed45` (DINOv3-L)
   - **Your Work:** `youserabi3/notebook7c1939e7e8` (EVA-02-L)
   - **Shared with you:** `haseeb1ali/an2dl-youssef` (Haseeb DINOv2-L 22 ep)
   - **Shared with you:** `belalhamoudasobh/yo-final` (Belal DINOv2-L 11 ep)
4. **Settings (right panel):** **Accelerator → `GPU T4 x2`** | **Internet → OFF** (no internet needed).
5. **Save Version → "Save & Run All (Commit)"** (do not leave interactive session open).
6. **Share** the notebook with **`youssefrabie22`** (Viewer or Editor) and send Youssef the notebook slug/link once started or finished.
