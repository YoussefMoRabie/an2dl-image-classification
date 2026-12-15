# Running `dinov2l-best.ipynb` on Kaggle (DINOv2-Large, 22 Epochs, Seed 43)

**Requirements:** Phone-verified Kaggle account, **`>= 9.0` GPU hours** remaining, and **start before `10:30 CET`** (expected total runtime **~8.3 h**, with an automatic `8.0 h` training guard).

1. **Create & import:** On Kaggle, click **Create → New Notebook → File → Import Notebook**, and upload `dinov2l-best.ipynb`.
2. **Add all 3 inputs:** Click **Add Input** and attach:
   - `mohabahmedbahnassy/an2dl-meta`
   - `mohabahmedbahnassy/my-dataset`
   - `youssefrabie22/an2dl-teacher-ab25`
3. **Configure settings:** In the right sidebar under **Notebook options / Settings**, set **Accelerator → `GPU T4 x2`** and **Internet → `ON`**.
4. **Launch commit run:** Click **Save Version → Save & Run All (Commit)** (make sure you start before **10:30 CET**).
5. **Check the log at ~10 min:** Open the running version's Logs tab and confirm you see `ALL PREFLIGHT CHECKS PASSED!` followed by `smoke check PASSED` with the projected epoch time (~21 min) and projected total (~8.3 h). If anything is missing, Cell 1 stops immediately with the exact fix.
6. **Check the log at ~40 min:** Confirm you see `[rank0] ep=00/22 ... elapsed=... proj_total=... proj_finish=... CET` (printed after every epoch).
7. **Download & send:** Once finished (~8.3 h, `RUN COMPLETE exit=0`), open the version's **Output** tab, download **`test_seed43.npy`** (from `/kaggle/working/test_seed43.npy`), and send it to Youssef.
