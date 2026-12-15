# Running `unpermute-infer.ipynb` on Kaggle (Un-Permuted D4 TTA on 4,804 Flagged Test Images)

**Requirements:** Phone-verified Kaggle account and **`>= 0.75` GPU hours** (~30 min for 4 core ViTs + 10 CNNs; ~50 min if all 4 teammate ViTs are also attached). **No Internet needed** (all weights load from attached kernel outputs).

1. **Create & import:** On Kaggle, click **Create → New Notebook → File → Import Notebook**, and upload `unpermute-infer.ipynb`.
2. **Edit quota (Cell 1):** Set `GPU_HOURS_AVAILABLE` to your remaining GPU hours (default `1.0`; hard guard auto-sets `0.08 h` below it).
3. **Add datasets:** Click **Add Input** and attach:
   - `mohabahmedbahnassy/my-dataset`
   - `youssefrabie22/an2dl-teacher-ab25` (**v2** — contains `rgb_perm_flagged.csv`)
4. **Attach model kernel outputs:** Click **Add Input → Your Work / Shared With You (Notebooks)** and attach any completed model kernels you want scored (unattached ones are skipped automatically):
   - **Core ViTs:** `youssefrabie22/an2dl-big-eva02b-crop75`, `an2dl-big-eva02b-full-s44`, `an2dl-big-eva02b-crop75-s43`, `an2dl-big-dinov2l-crop75`
   - **Teammate ViTs (once finished):** `haseeb1ali/an2dl-youssef`, `belalhamoudasobh/yo-final`, `youserabi3/notebook7c1939e7e8`, `youserabi3/notebookef6a65ed45`
   - **10 CNNs:** `youssefrabie22/an2dl-r8-effv2m-crop`, `an2dl-r8-effv2m-crop-s23`, `an2dl-r7-cnxs-s01`, `an2dl-r7c0-cnxs-s23`, `an2dl-r8-cnxs-crop-balanced`
5. **Configure settings & launch:** Set **Accelerator → `GPU T4 x2`** (Internet can stay OFF or ON), then click **Save Version → "Save & Run All (Commit)"**.
6. **Share & send outputs:** Share the notebook with **`youssefrabie22`**; when done, download all `unperm_*.npy` files + `unperm_manifest.json` from Output (or tell Youssef it finished so he can pull them directly).
