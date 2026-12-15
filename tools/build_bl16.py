import numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "artifacts"

# ==== المسارات ====
P = {
    "H1":     A / "final-investment/H1_test_dihedral8.npy",          # H1 five-fold mean
    "H2_4f":  A / "final-phase/H2_4f_test_dihedral8.npy",            # H2 folds 0, 1, 2, 4
    "HS_CNX": A / "haseeb/run_02_step3c_convnext_optuna/test_probs.npy",
    "HS_SWN": A / "haseeb/run_03_step4_swinv2_base_window12to16_192to256/test_probs.npy",
    "V1":     A / "final-phase/V1_f0_test_dihedral8.npy",            # V1 fold 0
    "V2":     A / "final-phase/V2_f0_test_dihedral8.npy",            # V2 fold 0
}
# No local sample_submission.csv; the label audit asserted that its ID order
# equals artifacts/final/submission.csv row for row.
SAMPLE   = A / "final/submission.csv"
BL11B    = A / "final-phase/submissions/submission_BL11b.csv"
OUT      = A / "final-phase/submissions/submission_BL16.csv"
# ============================

ids = pd.read_csv(SAMPLE)["id"].values
probs = {}
for k, p in P.items():
    a = np.load(p).astype(np.float64)
    assert a.shape == (14736, 10), f"{k}: shape {a.shape}"
    assert np.isfinite(a).all(), f"{k}: NaN/inf"
    s = a.sum(1)
    assert np.allclose(s, 1, atol=1e-3), f"{k}: rows don't sum to 1 (min {s.min():.3f})"
    probs[k] = a
    print(f"{k:7s} ok | class counts {np.bincount(a.argmax(1), minlength=10)}")

# فحص أمان: إعادة بناء BL11b ومقارنتها بالملف اللي اتسلم
bl11b = np.mean([probs[k] for k in ["H1", "H2_4f", "HS_CNX", "HS_SWN"]], axis=0)
ref = pd.read_csv(BL11B)
assert (ref["id"].values == ids).all(), "BL11b ID order differs from sample_submission"
match = (bl11b.argmax(1) == ref["label"].values).mean()
print(f"\nRebuilt BL11b vs submitted BL11b: {match:.4%}")
assert match > 0.999, "BL11b rebuild mismatch: check paths / member list before using BL16"

# BL16
bl16 = np.mean([probs[k] for k in P], axis=0)
pred = bl16.argmax(1)
sub = pd.DataFrame({"id": ids, "label": pred})
assert len(sub) == 14736 and sub["label"].between(0, 9).all()
sub.to_csv(OUT, index=False)

print(f"BL16 vs BL11b agreement: {(pred == bl11b.argmax(1)).mean():.4%}")
for k in ["V1", "V2"]:
    print(f"BL16 vs {k} agreement:   {(pred == probs[k].argmax(1)).mean():.4%}")
print(f"Saved {OUT}")
