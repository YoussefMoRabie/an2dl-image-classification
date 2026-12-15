# How to Run DINOv2-Large Seed 43 on Kaggle (Belal)

**Prerequisites:** Phone-verified Kaggle account with **≥ 5.0 GPU hours** remaining (expected runtime: **~4.5 h** on GPU T4 ×2, ~0.5 h margin). **Start any time before 16:00 CET** so it finishes comfortably before the competition deadline.

1. On Kaggle, click **Create → New Notebook**, then **File → Import Notebook** and upload `an2dl-dinov2l-s43.ipynb`.
2. In the right sidebar under **Input → Add Input**, attach **both** datasets: `mohabahmedbahnassy/an2dl-meta` and `mohabahmedbahnassy/my-dataset`.
3. In the right sidebar under **Session options**, set **Accelerator → GPU T4 x2** and toggle **Internet → ON** (needed to download pretrained DINOv2-Large weights from Hugging Face).
4. *(Optional sanity check)* Run **Cell 1** interactively first — it verifies 2× T4 GPUs, Internet, and all input files in ~10 seconds and prints `ALL PREFLIGHT CHECKS PASSED!`.
5. Click **Save Version → Save & Run All (Commit)** to launch the background run (**11 epochs**, full cosine schedule, `3.85 h` training guard + ~30 min Dihedral-8 TTA → **~4.5 h total**).
6. When the commit shows **Succeeded**, open the **Output** tab, download **`test_seed43.npy`** (576 KB, at the top level of `/kaggle/working/`), and send it to Youssef *(along with the executed notebook via `⋯ → Download Notebook` for the course archive)*.
