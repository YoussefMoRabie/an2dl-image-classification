# AN2DL team run

Coordinate one active team run. The dual-T4 notebook starts seeds 2627 and 4817 in separate processes, one per GPU. It uses the 4,328 training images, adds the same 5,250 hard pseudo-labels and writes validated seed CSVs and final blends under `/kaggle/working`.

- [Original private Kaggle commit](https://www.kaggle.com/code/youssefrabie22/an2dl-final-investment) for teammates who already have access to its inputs.
- [Portable dual-T4 notebook](notebooks/an2dl-final-investment-team.ipynb) and [probability input bundle](artifacts/final-investment/team/investment_teacher_bundle.npz) for a teammate using their own Kaggle quota.
- [Single-GPU fallback notebook](notebooks/an2dl-final-investment-single.ipynb), configured for seed 2627 and at least 15 GB of CUDA memory.

For the portable run, import the notebook privately, attach the organizer-authorized competition images and CSVs, and attach the probability bundle as a private input. Keep the original bundle filename. The notebook checks its SHA-256 and the full test ID order. Enable internet for the pinned public timm checkpoint, choose **GPU T4 ×2**, and use **Save & Run All**.

Keep the notebook and derived probabilities within the registered competition team. Return the notebook URL/version and `metrics.json` to the team. The agreement threshold for each full-data seed is 85% against H1. The notebook exports candidates without submitting them to the leaderboard.

Kaggle retired native P100 sessions. The single-process fallback accepts any available CUDA GPU with at least 15 GB, including a P100 on an authorized separate host if one is available. [Kaggle accelerator announcement](https://www.kaggle.com/product-announcements/735239)
