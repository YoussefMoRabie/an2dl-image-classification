# Running `eva02l-best.ipynb` on Kaggle (EVA-02-Large `336×336`, Quota Auto-Fit ≤14 Epochs, Seed 42)

**Requirements:** Phone-verified Kaggle account and **start before `13:00 CET`**. The notebook automatically measures GPU speed and chooses the maximum epochs (`8–14`) that fit inside your remaining quota with a `0.5 h` safety margin.

1. **Import notebook:** On Kaggle, click **Create → New Notebook → File → Import Notebook**, and upload `eva02l-best.ipynb`.
2. **Set your GPU quota:** In the **first code cell**, edit `GPU_HOURS_AVAILABLE = 7.0` to your actual remaining Kaggle GPU hours (check Settings / Quota; `~4.5 h` minimum for 8 epochs, `~6.5–7.0 h` for all 14 epochs).
3. **Add all 3 inputs:** Click **Add Input** and attach:
   - `mohabahmedbahnassy/an2dl-meta`
   - `mohabahmedbahnassy/my-dataset`
   - `youssefrabie22/an2dl-teacher-ab25`
4. **Configure settings:** Under **Notebook options / Settings**, set **Accelerator → `GPU T4 x2`** and **Internet → `ON`**.
5. **Launch before `13:00 CET`:** Click **Save Version → Save & Run All (Commit)**.
6. **Check the logs:** At **~10 min**, confirm `ALL PREFLIGHT CHECKS PASSED!` and `smoke check PASSED | chosen_epochs=...` with the projected finish time; at **~45 min**, confirm `[rank0] ep=00/... elapsed=... proj_finish=... CET`. (If `< 8` epochs fit or anything is missing, it stops immediately with a clear message.)
7. **Share & send output:** When complete (`RUN COMPLETE exit=0`), click **Share** on the notebook and add **`youssefrabie22`** (Viewer/Collaborator), then download **`test_seed42.npy`** from the **Output** tab and send it to Youssef.
