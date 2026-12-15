# Post-Training Un-Permuted Inference (~6 min per ViT-L model)

Run your account's notebook right after your training notebook finishes (takes **~6 min** per model on **GPU T4 x2**, no Internet required).

| Kaggle Account | Notebook to Import | Finished Run(s) to Attach (in addition to `my-dataset` + `an2dl-teacher-ab25` v2) | Output File(s) | Est. Time |
|---|---|---|---|---|
| **`haseeb1ali`** | `unpermute-haseeb.ipynb` | `haseeb1ali/an2dl-youssef` (DINOv2-L 22 ep) | `unperm_dinov2l_best_s43.npy` | ~6 min |
| **`belalhamoudasobh`** | `unpermute-belal.ipynb` | `belalhamoudasobh/yo-final` (DINOv2-L 11 ep) | `unperm_dinov2l_belal_s43.npy` | ~6 min |
| **`youserabi3`** | `unpermute-youserabi3.ipynb` | `youserabi3/notebook7c1939e7e8` (EVA-02-L) and/or `youserabi3/notebookef6a65ed45` (DINOv3-L) | `unperm_eva02l_best_s42.npy`, `unperm_dinov3l_best_s42.npy` | ~6–12 min |

## Steps (same for all 3 accounts)
1. **Create → New Notebook → File → Import Notebook** → upload your account's `unpermute-*.ipynb`.
2. **Add Input:** attach `mohabahmedbahnassy/my-dataset`, `youssefrabie22/an2dl-teacher-ab25` (**v2**), and **your finished training notebook** from the table above.
3. **Settings:** **Accelerator → `GPU T4 x2`** (Internet can be OFF or ON).
4. **Save Version → "Save & Run All (Commit)"**.
5. **Share** the notebook with **`youssefrabie22`** and send the `unperm_*.npy` output file(s) to Youssef.
