# Running `dinov3l-best.ipynb` on Kaggle (DINOv3-Large `384×384`, Quota Auto-Fit ≤20 Epochs, Seed 42)

**Requirements:** Phone-verified Kaggle account, **`>= 8.5` GPU hours** remaining, and **start before `12:00 CET`** so it finishes by ~`20:00 CET` (expected total runtime **~7.5 h** for 20 epochs).

1. **Create & import:** On Kaggle, click **Create → New Notebook → File → Import Notebook**, and upload `dinov3l-best.ipynb`.
2. **Add all 3 inputs:** Click **Add Input** and attach:
   - `mohabahmedbahnassy/an2dl-meta`
   - `mohabahmedbahnassy/my-dataset`
   - `youssefrabie22/an2dl-teacher-ab25`
3. **Configure settings:** Under **Notebook options / Settings**, set **Accelerator → `GPU T4 x2`** and **Internet → `ON`**.
4. **Set your GPU quota:** In the **first code cell**, edit `GPU_HOURS_AVAILABLE = 10.0` to your actual remaining Kaggle GPU hours (auto-fits `epochs ∈ [8, 20]` with a `0.5 h` margin).
5. **Launch commit run (before `12:00 CET`):** Click **Save Version → "Save & Run All (Commit)"** (do **not** use the interactive Run All button).
6. **Share & check logs:** Click **Share** on the notebook and add **`youssefrabie22`**; check the version Logs at **~10 min** for `ALL PREFLIGHT CHECKS PASSED!` + `smoke check PASSED | chosen_epochs=...`, and at **~35 min** for `[rank0] ep=00/... elapsed=... proj_finish=... CET`.
7. **Download & send output:** When complete (`RUN COMPLETE exit=0`), open the version's **Output** tab, download **`test_seed42.npy`**, and send it to Youssef.
