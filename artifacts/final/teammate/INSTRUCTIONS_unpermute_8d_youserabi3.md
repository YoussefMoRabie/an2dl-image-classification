# 8D RGB-Permutation Delta (+ Optional G4 Inverse-Gamma) Inference on `youserabi3` (~6–15 min)

Runs D4 TTA across **all 16 models** (order: 4 core ViTs → 4 teammate ViTs → 8 CNNs) with hard wall-time guard **`0.30 h` (`18 min`)** and **Internet OFF**:
- **Phase 1 (~5.5 min, runs FIRST across all 16 models):** `339` NEW + RePerm 8D RGB-permuted images (`rgb_perm_8d_delta.csv`) → `unperm8d_<key>.npy`.
- **Phase 2 (~9.5 min, `RUN_G4_INVERSE_GAMMA = True` in Cell 1):** `803` `G4_bright` images (`g4_bright_rows.csv`, `bg_med > 0.165`) after 8D un-perm + inverse-gamma (`target_bg = 0.129`) → `invgamma_<key>.npy`. Set `RUN_G4_INVERSE_GAMMA = False` if you only want the ~5.5 min 8D delta run.

## Steps
1. **Share from `youssefrabie22` to `youserabi3` (Viewer)** if not already shared:
   - Core ViTs (4): `youssefrabie22/an2dl-big-eva02b-crop75` (v2), `youssefrabie22/an2dl-big-eva02b-full-s44`, `youssefrabie22/an2dl-big-eva02b-crop75-s43`, `youssefrabie22/an2dl-big-dinov2l-crop75`
   - CNNs (4): `youssefrabie22/an2dl-r8-effv2m-crop`, `youssefrabie22/an2dl-r8-effv2m-crop-s23`, `youssefrabie22/an2dl-r7-cnxs-s01`, `youssefrabie22/an2dl-r7c0-cnxs-s23`
2. On **`youserabi3`**: **Create → New Notebook → File → Import Notebook** → upload `unpermute-8d-delta-youserabi3.ipynb`.
3. **Add Input (Datasets):**
   - `mohabahmedbahnassy/my-dataset`
   - `youssefrabie22/an2dl-teacher-ab25` (**latest v3**, contains `rgb_perm_8d_delta.csv` and `g4_bright_rows.csv`)
4. **Add Input (Notebooks — Your Work / Shared with you):**
   - The 8 `youssefrabie22` notebooks from Step 1
   - The 4 teammate ViTs: `youserabi3/notebookef6a65ed45` (DINOv3-L), `youserabi3/notebook7c1939e7e8` (EVA-02-L), `haseeb1ali/an2dl-youssef` (Haseeb DINOv2), `belalhamoudasobh/yo-final` (Belal DINOv2)
   *(Any unattached notebook is auto-skipped cleanly.)*
5. **Settings:** **Accelerator → `GPU T4 x2`** | **Internet → OFF**.
6. **Save Version → "Save & Run All (Commit)"** and **Share** the notebook with **`youssefrabie22`**.
