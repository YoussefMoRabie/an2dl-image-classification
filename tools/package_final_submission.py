#!/usr/bin/env python3
"""Package all 17 executed competition notebooks (01-16 + freshly executed 99_final_blend.ipynb)
and updated README.md into artifacts/final/submission_notebooks/ and rebuild
artifacts/final/submission_notebooks.zip (zero weights, zero tokens, zero raw images).

Reproduces BOTH final Kaggle selections byte-for-byte:
  - Slot 1 (Best LB): final_nor89_8d_g4.csv (0.8858 public weighted F1)
  - Slot 2 (7-ViT Diversity Hedge): final_per_run.csv (0.8852 public weighted F1)
  - Plus milestone: final_perm_all_nor89.csv (0.8857 public weighted F1)
"""
import hashlib
import json
import zipfile
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(".").resolve()
PKG_DIR = ROOT / "artifacts/final/submission_notebooks"
ZIP_PATH = ROOT / "artifacts/final/submission_notebooks.zip"

NEW_EXECUTED = [
    (
        "09_an2dl-big-eva02b-crop75-s43.ipynb",
        "an2dl-dec4/out/big-vits/an2dl-big-eva02b-crop75-s43/v1/__notebook__.ipynb",
        "# 09 — EVA-02-Base-448 75%-Crop Seed 43 (`an2dl-big-eva02b-crop75-s43`)\n\n"
        "- **Role:** Third member of the EVA-02-Base family (`20/20` epochs, `3.61 h` on 2× T4 DDP, D8 TTA).\n"
        "- **Training recipe:** `eva02_base_patch14_448.mim_in22k_ft_in22k_in1k`, central 75% crop → 448 px, LLRD 0.80, EMA 0.998, debiased `1/group_size` sample weights, `r8+r9 >= 0.85` consensus soft targets.\n"
        "- **Validation:** Raw class-0 `4.55%`, `r8` agreement `94.94%`, disagreement vs CNN `mega` `4.99%`.",
    ),
    (
        "10_an2dl-dinov2l-belal-s43.ipynb",
        "an2dl-dec4/out/teammates/belal_yo-final/__notebook__.ipynb",
        "# 10 — DINOv2-Large Seed 43, 11 Epochs (`belalhamoudasobh/yo-final`)\n\n"
        "- **Role:** Teammate DINOv2-Large seed 43 run (`11/11` epochs, `4.53 h` on 2× T4 DDP, D8 TTA).\n"
        "- **Training recipe:** `vit_large_patch14_reg4_dinov2.lvd142m`, central 75% crop → 336 px, LLRD 0.82, EMA 0.998, `r8+r9 >= 0.85` consensus teacher.\n"
        "- **Validation:** Raw class-0 `4.38%`, `r8` agreement `93.38%`, disagreement vs CNN `mega` `6.65%`.",
    ),
    (
        "11_an2dl-dinov2l-best-s43.ipynb",
        "an2dl-dec4/out/teammates/haseeb_dinov2l/__notebook__.ipynb",
        "# 11 — DINOv2-Large Seed 43, 22 Epochs on `AB_25` Teacher (`haseeb1ali/an2dl-youssef`)\n\n"
        "- **Role:** Full 22-epoch DINOv2-Large seed 43 run (`8.40 h` on 2× T4 DDP, D8 TTA) used in our 7-ViT diversity hedge (`final_per_run.csv`, LB `0.8852`).\n"
        "- **Training recipe:** `vit_large_patch14_reg4_dinov2.lvd142m`, central 75% crop → 336 px, LLRD 0.82, EMA 0.998, `AB_25 + r8` agreement (`>= 0.85`, 11,184 pseudo rows).\n"
        "- **Validation:** Raw class-0 `4.72%`, `r8` agreement `94.11%`, disagreement vs CNN `mega` `5.77%`.",
    ),
    (
        "12_an2dl-eva02l-best-s42.ipynb",
        "an2dl-dec4/out/teammates/youserabi3_eva02l/__notebook__.ipynb",
        "# 12 — EVA-02-Large Seed 42, 14 Epochs (`youserabi3/notebook7c1939e7e8`)\n\n"
        "- **Role:** Third distinct ViT family (`EVA-02-Large`, `14/14` epochs, `5.77 h` on 2× T4 DDP, D8 TTA) used in `final_per_run.csv` (`0.8852`).\n"
        "- **Training recipe:** `eva02_large_patch14_448.mim_m38m_ft_in22k_in1k`, central 75% crop → 336 px, LLRD 0.85, EMA 0.998, `AB_25` consensus teacher.\n"
        "- **Validation:** Raw class-0 `4.40%`, `r8` agreement `94.02%`, disagreement vs CNN `mega` `5.88%`.",
    ),
    (
        "13_an2dl-dinov3l-best-s42.ipynb",
        "an2dl-dec4/out/teammates/youserabi3_dinov3l/__notebook__.ipynb",
        "# 13 — DINOv3-Large Seed 42, 20 Epochs (`youserabi3/notebookef6a65ed45`)\n\n"
        "- **Role:** Fourth distinct ViT family (`DINOv3-Large`, `20/20` epochs, `8.15 h` on 2× T4 DDP, D8 TTA) used in `final_per_run.csv` (`0.8852`).\n"
        "- **Training recipe:** `vit_large_patch16_dinov3.lvd1689m`, central 75% crop → 384 px (576 tokens), LLRD 0.82, EMA 0.998, `AB_25` consensus teacher.\n"
        "- **Validation:** Raw class-0 `4.23%`, `r8` agreement `93.21%`, disagreement vs CNN `mega` `6.83%`, vs EVA-Base `6.88%`, vs EVA-Large `5.56%`, vs DINOv2 `4.51%`.",
    ),
    (
        "14_an2dl-unperm-infer-4vit-10cnn.ipynb",
        "an2dl-dec4/out/unperm_infer/v2/__notebook__.ipynb",
        "# 14 — Un-Permuted RGB Inference on 4,804 Flagged Test Images: 4 ViTs + 8 CNNs (`youssefrabie22/an2dl-unperm-infer-4vit-10cnn`)\n\n"
        "- **Role:** Re-scores ONLY the `4,804` RGB-permuted test images (`rgb_perm_flagged.csv`, 6D detector) after applying each image's exact inverse channel permutation `restore_perm` with D4 TTA (`29.2 min` on 2× T4).\n"
        "- **Models scored (12/14 before quota guard):** All 4 of our core ViTs (`EVA-02-Base v2`, `EVA-02-Base full s44`, `EVA-02-Base s43`, `DINOv2-Large s42`) + 8 CNN checkpoints (`EffV2M crop f0..f3`, `CNX-S full f0..f3`).\n"
        "- **Verification:** Every checkpoint passed 32-row clean-image sanity checks (`0.938–1.000` agreement, `mad 0.0017–0.0083`) and flipped `3.54–4.87%` of the 4,804 corrupted rows, lifting LB from `0.8828` → **`0.8855`** (`+0.0027`) and **`0.8857`** (`final_perm_all_nor89.csv`).",
    ),
    (
        "15_an2dl-unperm-infer-4teammates.ipynb",
        "an2dl-dec4/out/unperm_infer/teammates/__notebook__.ipynb",
        "# 15 — Un-Permuted RGB Inference (D8 TTA) for All 4 Teammate ViT-Large Models (`youserabi3/notebookbc581ac578`)\n\n"
        "- **Role:** Re-scores the `4,804` RGB-permuted test images with **full D8 TTA** (`46.4 min` on 2× T4, offline) for all 4 teammate ViT-Large EMA checkpoints (`DINOv3-Large`, `EVA-02-Large`, `Haseeb DINOv2-L 22 ep`, `Belal DINOv2-L 11 ep`), used in `final_per_run.csv` (`0.8852`).\n"
        "- **Verification:** **Bit-exact `sanity32 = 1.0000` (`mad = 0.0`)** on all 4 models; flipped `3.91–4.41%` (`188–212` rows).",
    ),
    (
        "16_an2dl-unperm-8d-delta-g4-invgamma.ipynb",
        "an2dl-dec4/out/unperm_infer/8d_g4/__notebook__.ipynb",
        "# 16 — 8D RGB-Permutation Delta (339 Rows) + `G4_bright` Inverse-Gamma (803 Rows) Across All 16 Models (`youserabi3/notebook15619be35f`)\n\n"
        "- **Role:** Two-phase D4 TTA refinement (`19.0 min` total on 2× T4, offline) across all 16 saved EMA checkpoints (8 ViTs + 8 CNNs):\n"
        "  - **Phase 1 (`339` rows):** Re-scores `260` newly detected + `79` re-permuted rows from our refined `8D_ENS(full_lap + qsky85_lap)` detector (`98.28%` CV recall @ `0.5%` FPR, up from 6D's `91.71%`).\n"
        "  - **Phase 2 (`803` rows):** Re-scores gamma-brightened `G4_bright` test images (`bg_med > 0.165`) after 8D un-perm + inverse-gamma restoration (`x^(log(0.129)/log(bg_med))`, verified `+0.0199` on natural bright-sky OOF and `+0.0063` on synthetic gamma OOF).\n"
        "- **Result / LB:** Lifted **`final_nor89_8d_g4.csv`** to our competition-best **`0.8858`** public weighted F1.",
    ),
]


def copy_executed_with_header(dst_name: str, src_rel: str, header_md: str):
    src_path = ROOT / src_rel
    nb_orig = nbf.read(src_path, as_version=4)
    orig_code_cells = [
        (c.source, c.get("execution_count"), json.dumps(c.get("outputs", []), sort_keys=True))
        for c in nb_orig.cells
        if c.cell_type == "code"
    ]

    nb_new = nbf.read(src_path, as_version=4)
    nb_new.cells.insert(0, nbf.v4.new_markdown_cell(header_md))

    # Programmatic guarantee: EVERY code cell's source, execution_count, and outputs are 100% untouched
    new_code_cells = [
        (c.source, c.get("execution_count"), json.dumps(c.get("outputs", []), sort_keys=True))
        for c in nb_new.cells
        if c.cell_type == "code"
    ]
    assert orig_code_cells == new_code_cells, f"Code/output mutation detected in {dst_name}!"
    assert len(new_code_cells) > 0
    dst_path = PKG_DIR / dst_name
    nbf.write(nb_new, dst_path)
    print(f"[COPIED OK] {dst_name:44s} (code_cells={len(new_code_cells)}, byte-identical outputs verified)")


def build_and_execute_99():
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python"}

    cell1 = '''import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

# Locate repository root cleanly whether run from repo root or artifacts/final/submission_notebooks/
cwd = Path.cwd().resolve()
ROOT = next(p for p in [cwd, *cwd.parents] if (p / "an2dl-dec4/subs/final_nor89_8d_g4.csv").is_file())
print("Project root:", ROOT)

sample = pd.read_csv(ROOT / "artifacts/next-phase/sample_submission.csv", dtype={"id": str})
N = len(sample)
assert N == 14736 and list(sample.columns) == ["id", "label"] and sample["id"].is_unique
id_to_row = {tid: i for i, tid in enumerate(sample["id"])}

# Verify ID alignment across 6D un-perm (4,804), 8D detector (5,035), 8D delta (339), and G4_bright (803)
ids_6d_v2 = pd.read_csv(ROOT / "an2dl-dec4/out/unperm_infer/v2/unperm_ids.csv", dtype={"id": str})
ids_6d_tm = pd.read_csv(ROOT / "an2dl-dec4/out/unperm_infer/teammates/unperm_ids.csv", dtype={"id": str})
pd.testing.assert_series_equal(ids_6d_v2["id"], ids_6d_tm["id"])

ids_8d_all = pd.read_csv(ROOT / "artifacts/final/rgb_perm/rgb_perm_8d_all.csv", dtype={"id": str, "restore_perm": str})
ids_delta  = pd.read_csv(ROOT / "an2dl-dec4/out/unperm_infer/8d_g4/unperm8d_ids.csv", dtype={"id": str, "restore_perm": str})
ids_g4     = pd.read_csv(ROOT / "an2dl-dec4/out/unperm_infer/8d_g4/invgamma_ids.csv", dtype={"id": str, "restore_perm": str})
assert (ids_8d_all["id"].to_numpy() == sample["id"].to_numpy()).all()

fl6_rows   = np.array([id_to_row[tid] for tid in ids_6d_v2["id"]], dtype=np.int64)
delta_rows = np.array([id_to_row[tid] for tid in ids_delta["id"]], dtype=np.int64)
g4_rows    = np.array([id_to_row[tid] for tid in ids_g4["id"]], dtype=np.int64)

status = ids_8d_all["status"].to_numpy()
keep6_mask  = (status == "KEEP_6D")
revert_mask = (status == "REVERT_FP")
fl8_mask    = ids_8d_all["flagged_8d"].to_numpy(dtype=bool)
fl6_mask    = np.zeros(N, dtype=bool); fl6_mask[fl6_rows] = True
g4_mask     = np.zeros(N, dtype=bool); g4_mask[g4_rows] = True

keep6_in_6d = np.array([keep6_mask[r] for r in fl6_rows], dtype=bool)
keep6_global_rows = fl6_rows[keep6_in_6d]
assert len(fl6_rows) == 4804 and len(keep6_global_rows) == 4696 and len(delta_rows) == 339 and int(revert_mask.sum()) == 29 and len(g4_rows) == 803
print(f"Verified canonical test IDs ({N}): 6D={len(fl6_rows)}, 8D={int(fl8_mask.sum())} (4696 keep + 339 delta, 29 reverted), G4_bright={len(g4_rows)}")
'''

    cell2 = '''def norm(p: np.ndarray) -> np.ndarray:
    p = np.clip(p.astype(np.float64), 1e-12, None)
    return p / p.sum(axis=1, keepdims=True)

def load_arr(rel_path: str, expected_n: int) -> np.ndarray:
    arr = np.load(ROOT / rel_path, allow_pickle=False).astype(np.float64)
    assert arr.shape == (expected_n, 10) and np.isfinite(arr).all() and (arr >= 0).all()
    assert np.allclose(arr.sum(axis=1), 1.0, atol=1e-4)
    return norm(arr)

def unsharpen(rel_path: str) -> np.ndarray:
    arr = np.load(ROOT / rel_path, allow_pickle=False).astype(np.float64)
    assert arr.shape == (N, 10) and np.isfinite(arr).all() and (arr >= 0).all()
    return norm(np.sqrt(np.clip(arr, 0.0, None)))

D8 = "an2dl-dec4/out/unperm_infer/8d_g4"
MODEL_PATHS = {
    "eva02b_crop75_s42":  ("an2dl-dec4/out/big-vits/an2dl-big-eva02b-crop75/v2/an2dl-big-eva02b-crop75/test_seed42.npy", "an2dl-dec4/out/unperm_infer/v2/unperm_eva02b_crop75_s42.npy"),
    "eva02b_full_s44":    ("an2dl-dec4/out/big-vits/an2dl-big-eva02b-full-s44/v1/an2dl-big-eva02b-full-s44/test_seed44.npy", "an2dl-dec4/out/unperm_infer/v2/unperm_eva02b_full_s44.npy"),
    "eva02b_crop75_s43":  ("an2dl-dec4/out/big-vits/an2dl-big-eva02b-crop75-s43/v1/an2dl-big-eva02b-crop75-s43/test_seed43.npy", "an2dl-dec4/out/unperm_infer/v2/unperm_eva02b_crop75_s43.npy"),
    "dinov2l_crop75_s42": ("an2dl-dec4/out/big-vits/an2dl-big-dinov2l-crop75/v1/an2dl-big-dinov2l-crop75/test_seed42.npy", "an2dl-dec4/out/unperm_infer/v2/unperm_dinov2l_crop75_s42.npy"),
    "dinov2l_best_s43":   ("an2dl-dec4/out/teammates/haseeb_dinov2l/an2dl-dinov2l-best-s43/test_seed43.npy", "an2dl-dec4/out/unperm_infer/teammates/unperm_dinov2l_best_s43.npy"),
    "eva02l_best_s42":    ("an2dl-dec4/out/teammates/youserabi3_eva02l/an2dl-eva02l-best-s42/test_seed42.npy", "an2dl-dec4/out/unperm_infer/teammates/unperm_eva02l_best_s42.npy"),
    "dinov3l_best_s42":   ("an2dl-dec4/out/teammates/youserabi3_dinov3l/an2dl-dinov3l-best-s42/test_seed42.npy", "an2dl-dec4/out/unperm_infer/teammates/unperm_dinov3l_best_s42.npy"),
    "effv2m_crop_f0":     ("an2dl-dec4/out/crop-students/an2dl-r8-effv2m-crop/v1/an2dl-r8-effv2m-crop/test_fold0.npy", "an2dl-dec4/out/unperm_infer/v2/unperm_effv2m_crop_f0.npy"),
    "effv2m_crop_f1":     ("an2dl-dec4/out/crop-students/an2dl-r8-effv2m-crop/v1/an2dl-r8-effv2m-crop/test_fold1.npy", "an2dl-dec4/out/unperm_infer/v2/unperm_effv2m_crop_f1.npy"),
    "effv2m_crop_f2":     ("an2dl-dec4/out/crop-students/an2dl-r8-effv2m-crop-s23/v1/an2dl-r8-effv2m-crop-s23/test_fold2.npy", "an2dl-dec4/out/unperm_infer/v2/unperm_effv2m_crop_f2.npy"),
    "effv2m_crop_f3":     ("an2dl-dec4/out/crop-students/an2dl-r8-effv2m-crop-s23/v1/an2dl-r8-effv2m-crop-s23/test_fold3.npy", "an2dl-dec4/out/unperm_infer/v2/unperm_effv2m_crop_f3.npy"),
    "cnxs_full_f0":       ("an2dl-dec4/out/r7c0/an2dl-r7-cnxs-s01/v1/an2dl-r7-cnxs-s01/test_fold0.npy", "an2dl-dec4/out/unperm_infer/v2/unperm_cnxs_full_f0.npy"),
    "cnxs_full_f1":       ("an2dl-dec4/out/r7c0/an2dl-r7-cnxs-s01/v1/an2dl-r7-cnxs-s01/test_fold1.npy", "an2dl-dec4/out/unperm_infer/v2/unperm_cnxs_full_f1.npy"),
    "cnxs_full_f2":       ("an2dl-dec4/out/r7c0/an2dl-r7c0-cnxs-s23/v1/an2dl-r7c0-cnxs-s23/test_fold2.npy", "an2dl-dec4/out/unperm_infer/v2/unperm_cnxs_full_f2.npy"),
    "cnxs_full_f3":       ("an2dl-dec4/out/r7c0/an2dl-r7c0-cnxs-s23/v1/an2dl-r7c0-cnxs-s23/test_fold3.npy", "an2dl-dec4/out/unperm_infer/v2/unperm_cnxs_full_f3.npy"),
}

P_orig, P_6d, P_8dg = {}, {}, {}
for k, (orig_rel, unp6_rel) in MODEL_PATHS.items():
    o  = load_arr(orig_rel, N)
    u6 = load_arr(unp6_rel, 4804)
    u8 = load_arr(f"{D8}/unperm8d_{k}.npy", 339)
    ig = load_arr(f"{D8}/invgamma_{k}.npy", 803)

    p6 = o.copy(); p6[fl6_rows] = u6
    p8g = o.copy(); p8g[keep6_global_rows] = u6[keep6_in_6d]; p8g[delta_rows] = u8; p8g[g4_rows] = ig
    P_orig[k], P_6d[k], P_8dg[k] = o, p6, p8g

# Build mega_normal (unrestored r8/r9 + 10 CNNs), mega_6d (nor89 on 4,804), and mega_8dg (nor89 on 5,035 | 803 = 5,639)
r8 = unsharpen("an2dl-dec4/out/r9_meta/pseudo_r8.npy")
r9 = unsharpen("an2dl-dec4/out/r9_meta/pseudo_r9.npy")
cnxs_bal = 0.5 * load_arr("an2dl-dec4/out/crop-students/an2dl-r8-cnxs-crop-balanced/v1/an2dl-r8-cnxs-crop-balanced/test_fold0.npy", N) + \\
           0.5 * load_arr("an2dl-dec4/out/crop-students/an2dl-r8-cnxs-crop-balanced/v1/an2dl-r8-cnxs-crop-balanced/test_fold1.npy", N)

eff_orig = np.mean([P_orig[f"effv2m_crop_f{i}"] for i in range(4)], axis=0)
cnx_orig = np.mean([P_orig[f"cnxs_full_f{i}"] for i in range(4)], axis=0)
mega_normal = 0.35 * r8 + 0.35 * r9 + 0.15 * eff_orig + 0.10 * cnx_orig + 0.05 * cnxs_bal

eff_6d = np.mean([P_6d[f"effv2m_crop_f{i}"] for i in range(4)], axis=0)
cnx_6d = np.mean([P_6d[f"cnxs_full_f{i}"] for i in range(4)], axis=0)
mega_6d = mega_normal.copy()
mega_6d[fl6_rows] = 0.60 * eff_6d[fl6_rows] + 0.40 * cnx_6d[fl6_rows]

eff_8dg = np.mean([P_8dg[f"effv2m_crop_f{i}"] for i in range(4)], axis=0)
cnx_8dg = np.mean([P_8dg[f"cnxs_full_f{i}"] for i in range(4)], axis=0)
mega_8dg = mega_normal.copy()
mod_8dg = fl8_mask | g4_mask
mega_8dg[mod_8dg] = 0.60 * eff_8dg[mod_8dg] + 0.40 * cnx_8dg[mod_8dg]

print(f"Loaded and validated all 15 model pipelines + r8/r9/cnxs_bal (mega_8dg replaces r8/r9 on {int(mod_8dg.sum())} restored rows).")
'''

    cell3 = '''def share_match(probs: np.ndarray, target_c0: int = 689):
    other_max = probs[:, 1:].max(axis=1)
    p0 = probs[:, 0]
    thresholds = np.sort(np.divide(other_max, p0, out=np.full(len(p0), np.inf), where=p0 > 0))
    lo, hi = float(thresholds[target_c0 - 1]), float(thresholds[target_c0])
    assert lo < hi
    m = lo + (hi - lo) / 2.0
    labels = norm(probs * np.r_[m, np.ones(9)]).argmax(axis=1).astype(np.int64)
    assert int((labels == 0).sum()) == target_c0
    return labels, m, lo, hi

# FINAL SELECTION 1 (Best LB 0.8858): final_nor89_8d_g4.csv
eva_8dg = (P_8dg["eva02b_crop75_s42"] + P_8dg["eva02b_full_s44"] + P_8dg["eva02b_crop75_s43"]) / 3.0
p_sel1 = 0.40 * mega_8dg + 0.30 * eva_8dg + 0.30 * P_8dg["dinov2l_crop75_s42"]

# FINAL SELECTION 2 (7-ViT Diversity Hedge, LB 0.8852): final_per_run.csv
vit7_6d = np.mean([P_6d[k] for k in [
    "eva02b_crop75_s42", "eva02b_full_s44", "eva02b_crop75_s43",
    "dinov2l_crop75_s42", "dinov2l_best_s43", "eva02l_best_s42", "dinov3l_best_s42",
]], axis=0)
p_sel2 = 0.40 * mega_6d + 0.60 * vit7_6d

# MILESTONE REFERENCE (LB 0.8857): final_perm_all_nor89.csv
eva_6d = (P_6d["eva02b_crop75_s42"] + P_6d["eva02b_full_s44"] + P_6d["eva02b_crop75_s43"]) / 3.0
p_ref = 0.40 * mega_6d + 0.30 * eva_6d + 0.30 * P_6d["dinov2l_crop75_s42"]

for tag, fname, probs in [
    ("FINAL SELECTION 1 (LB 0.8858)", "final_nor89_8d_g4.csv",    p_sel1),
    ("FINAL SELECTION 2 (LB 0.8852)", "final_per_run.csv",        p_sel2),
    ("MILESTONE REF     (LB 0.8857)", "final_perm_all_nor89.csv", p_ref),
]:
    raw_c0 = int((probs.argmax(1) == 0).sum())
    labels, m, lo, hi = share_match(probs, target_c0=689)
    out_csv = Path(f"reproduced_{fname}")
    pd.DataFrame({"id": sample["id"], "label": labels}).to_csv(out_csv, index=False)

    ref_csv = ROOT / "an2dl-dec4/subs" / fname
    got_bytes = out_csv.read_bytes()
    ref_bytes = ref_csv.read_bytes()
    assert got_bytes == ref_bytes, f"Byte mismatch vs {ref_csv}!"
    sha = hashlib.sha256(got_bytes).hexdigest()
    out_csv.unlink()
    print(f"[EXACT BYTE-FOR-BYTE MATCH] {tag} | {fname:24s} | SHA-256={sha[:12]} | raw_c0={raw_c0} -> m={m:.8f} | counts={np.bincount(labels, minlength=10).tolist()}")
'''

    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# 99 — Final Ensemble Blend (`final_nor89_8d_g4.csv` LB `0.8858` & `final_per_run.csv` LB `0.8852`)\n\n"
            "- **Goal:** Deterministically reproduce **both** of our team's final Kaggle selections **byte-for-byte** from saved test probability arrays on CPU:\n"
            "  1. **Final Selection #1 (`final_nor89_8d_g4.csv`, Public LB `0.8858`, SHA-256 `accfc1d898e0`):** `40%` CNN mega (`nor89` = our 8 restored CNNs on the `5,639` RGB-8D ∪ `G4_bright` rows) + `30%` EVA-02-Base family (`v2 crop`, `full s44`, `crop s43`) + `30%` DINOv2-Large (`s42`), with both our 8D RGB-permutation restoration (`5,035` rows) and `G4_bright` inverse-gamma restoration (`803` rows), share-matched to exact `689` class-0 rows (`m = 0.98219378`).\n"
            "  2. **Final Selection #2 (`final_per_run.csv`, Public LB `0.8852`, SHA-256 `d452ca93861a`):** `40%` CNN mega (`nor89` on the `4,804` 6D-flagged rows) + `60%` split equally (`1/7` each) across all **7 un-permuted ViT runs** across **4 foundation-model families** (`EVA-02-Base` ×3, `DINOv2-Large` ×2, `EVA-02-Large`, `DINOv3-Large`), share-matched to exact `689` class-0 rows (`m = 0.99102702`)."
        ),
        nbf.v4.new_markdown_cell("### Step 1 — Setup, Canonical Test IDs & Restoration Mask Verification\nVerifies `sample_submission.csv` (`14,736` rows) and exact index alignment of the `4,804` 6D-flagged, `5,035` 8D-flagged (`4,696` kept + `339` delta, `29` FPs reverted), and `803` `G4_bright` rows."),
        nbf.v4.new_code_cell(cell1),
        nbf.v4.new_markdown_cell("### Step 2 — Load All Model Probabilities & Patch Un-Permuted / Inverse-Gamma Predictions\nLoads all saved test `.npy` matrices, unsharpens `r8`/`r9`, patches 6D and 8D+G4 restored predictions per model, and constructs `mega_6d` and `mega_8dg`."),
        nbf.v4.new_code_cell(cell2),
        nbf.v4.new_markdown_cell("### Step 3 — Blend, Share-Match Class 0 to 689 Rows & Verify Exact Byte-for-Byte SHA-256 Identity\nReproduces `final_nor89_8d_g4.csv` (`0.8858`), `final_per_run.csv` (`0.8852`), and `final_perm_all_nor89.csv` (`0.8857`) and asserts byte-for-byte identity against `an2dl-dec4/subs/`."),
        nbf.v4.new_code_cell(cell3),
    ]

    client = NotebookClient(nb, timeout=120, kernel_name="python3", resources={"metadata": {"path": str(PKG_DIR)}})
    client.execute()
    dst = PKG_DIR / "99_final_blend.ipynb"
    nbf.write(nb, dst)
    print(f"[EXECUTED OK] {dst}")
    for c in nb.cells:
        if c.cell_type == "code":
            for out in c.get("outputs", []):
                if out.get("output_type") == "stream":
                    print(" ", out.get("text", "").rstrip().replace("\n", "\n  "))


def write_readme():
    readme = """# AN2DL [2026–2027] Image Classification — Final Submission Notebooks (`0.8858` Public LB)

All **17 notebooks** in this package are **executed notebooks with full saved cell outputs** reproducing our team's complete pipeline and **both** final Kaggle submissions byte-for-byte:
- **Final Selection #1 (Primary Best LB):** `final_nor89_8d_g4.csv` — **`0.8858` public weighted F1** (14,736 rows, SHA-256 `accfc1d898e0`)
- **Final Selection #2 (7-ViT Diversity Hedge):** `final_per_run.csv` — **`0.8852` public weighted F1** (14,736 rows, SHA-256 `d452ca93861a`)

No external data and no domain-specific pretrained checkpoints were used — only official general-purpose `timm` pretrained backbones trained on the cleaned competition dataset (`3,995` labeled images) and iterative soft pseudo-labels on the `14,736` unlabeled competition test images.

## Public LB Progression (Verified)

| Submission | Key Upgrade | Public LB |
|---|---|---:|
| `avg_all_class0_x2.csv` (`r8`) | 20 full-frame CNN + ConvNeXt-DINOv3 models | `0.8787` |
| `mega_plus_AB_25.csv` | `50%` mega + `25%` EVA-02-Base + `25%` DINOv2-Large | `0.8825` |
| `final_D_30.csv` | `40%` mega + `30%` EVA-02-Base (crop + full) + `30%` DINOv2-Large | `0.8837` |
| `final_perm_all.csv` | Un-permuted `4,804` RGB-channel-permuted test images (4 ViTs + 8 CNNs, D4 TTA) | `0.8855` |
| `final_perm_all_nor89.csv` | Dropped corrupted `r8`/`r9` on the `4,804` flagged rows only | `0.8857` |
| **`final_per_run.csv`** *(Final Slot #2)* | `40%` mega (`nor89`) + `60%` split equally across **7 un-permuted ViTs** (4 families: EVA-B, DINOv2, EVA-L, DINOv3) | **`0.8852`** |
| **`final_nor89_8d_g4.csv`** *(Final Slot #1)* | `nor89` + **8D RGB detector** (`5,035` rows, `98.28%` CV recall) + **`G4_bright` inverse-gamma** (`803` rows) | **`0.8858`** |

## Notebook Inventory (17 Executed Notebooks)

| Notebook | What it does | Inputs | Outputs |
|---|---|---|---|
| `01_an2dl-r7-cnxs-s01.ipynb` | Full-frame ConvNeXt-Small (320 px, seeds 42–43, 30 ep, D8 TTA) on `r7` | `my-dataset`, `an2dl-meta` | `test_fold{0,1}.npy`, EMA weights |
| `02_an2dl-r7c0-cnxs-s23.ipynb` | Full-frame ConvNeXt-Small (320 px, seeds 44–45, 30 ep, 16-view TTA) on `r7c0` | `my-dataset`, `an2dl-meta`, `an2dl-r7c0-meta` | `test_fold{2,3}.npy`, EMA weights |
| `03_an2dl-r8-effv2m-crop.ipynb` | EfficientNetV2-M (75% crop → 320 px, seeds 42–43, 30 ep, 16-view TTA) on `r8` | `my-dataset`, `an2dl-meta` | `test_fold{0,1}.npy`, EMA weights |
| `04_an2dl-r8-effv2m-crop-s23.ipynb` | EfficientNetV2-M (75% crop → 320 px, seeds 44–45, 30 ep, 16-view TTA) on `r8` | `my-dataset`, `an2dl-meta` | `test_fold{2,3}.npy`, EMA weights |
| `05_an2dl-r8-cnxs-crop-balanced.ipynb` | Balanced ConvNeXt-Small (75% crop → 320 px, classes 0/4 ×2, seeds 42–43) on `r8` | `my-dataset`, `an2dl-meta` | `test_fold{0,1}.npy`, EMA weights |
| `06_an2dl-big-eva02b-crop75_v2.ipynb` | EVA-02-Base-448 (75% crop → 448 px, 2× T4 DDP, 24 ep, LLRD 0.80, D8 TTA, s42) | `my-dataset`, `an2dl-meta` (`r8+r9`) | `test_seed42.npy`, `model_ema_seed42.pt` |
| `07_an2dl-big-dinov2l-crop75.ipynb` | DINOv2-Large-reg4 (75% crop → 336 px, 2× T4 DDP, 17 ep, LLRD 0.82, D8 TTA, s42) | `my-dataset`, `an2dl-meta` (`r8+r9`) | `test_seed42.npy`, `model_ema_seed42.pt` |
| `08_an2dl-big-eva02b-full-s44.ipynb` | EVA-02-Base-448 **full-frame** (256 → 448 px, 2× T4 DDP, 13 ep, D8 TTA, s44) | `my-dataset`, `an2dl-meta` (`r8+r9`) | `test_seed44.npy`, `model_ema_seed44.pt` |
| `09_an2dl-big-eva02b-crop75-s43.ipynb` | EVA-02-Base-448 (75% crop → 448 px, 2× T4 DDP, 20 ep, D8 TTA, s43) | `my-dataset`, `an2dl-meta` (`r8+r9`) | `test_seed43.npy`, `model_ema_seed43.pt` |
| `10_an2dl-dinov2l-belal-s43.ipynb` | DINOv2-Large-reg4 (75% crop → 336 px, 11 ep, D8 TTA, s43, `belalhamoudasobh`) | `my-dataset`, `an2dl-meta` (`r8+r9`) | `test_seed43.npy`, `model_ema_seed43.pt` |
| `11_an2dl-dinov2l-best-s43.ipynb` | DINOv2-Large-reg4 (75% crop → 336 px, 22 ep, D8 TTA, s43, `haseeb1ali`) | `my-dataset`, `an2dl-meta`, `an2dl-teacher-ab25` | `test_seed43.npy`, `model_ema_seed43.pt` |
| `12_an2dl-eva02l-best-s42.ipynb` | **EVA-02-Large** (75% crop → 336 px, 14 ep, D8 TTA, s42, `youserabi3`) | `my-dataset`, `an2dl-meta`, `an2dl-teacher-ab25` | `test_seed42.npy`, `model_ema_seed42.pt` |
| `13_an2dl-dinov3l-best-s42.ipynb` | **DINOv3-Large** (`vit_large_patch16_dinov3.lvd1689m`, 75% crop → 384 px, 20 ep, D8 TTA, s42, `youserabi3`) | `my-dataset`, `an2dl-meta`, `an2dl-teacher-ab25` | `test_seed42.npy`, `model_ema_seed42.pt` |
| `14_an2dl-unperm-infer-4vit-10cnn.ipynb` | Un-permuted D4 TTA inference on the `4,804` 6D-flagged RGB-permuted test images (4 core ViTs + 8 CNNs) | `my-dataset`, `an2dl-teacher-ab25` v2, `01`–`09` | 12 `unperm_*.npy`, `unperm_manifest.json` |
| `15_an2dl-unperm-infer-4teammates.ipynb` | Un-permuted **D8 TTA** inference on the `4,804` flagged images for all 4 teammate ViT-Large models (`sanity32=1.0, mad=0.0` on all 4) | `my-dataset`, `an2dl-teacher-ab25` v2, `10`–`13` | 4 `unperm_*.npy`, `unperm_manifest.json` |
| `16_an2dl-unperm-8d-delta-g4-invgamma.ipynb` | Two-phase D4 TTA across all 16 models: Phase 1 = `339` NEW+RePerm 8D RGB-permuted rows; Phase 2 = `803` `G4_bright` inverse-gamma rows (`19.0 min`) | `my-dataset`, `an2dl-teacher-ab25` v3, `01`–`13` | 16 `unperm8d_*.npy` + 16 `invgamma_*.npy` |
| `99_final_blend.ipynb` | Reproduces **`final_nor89_8d_g4.csv` (`0.8858`)**, **`final_per_run.csv` (`0.8852`)**, and `final_perm_all_nor89.csv` (`0.8857`) byte-for-byte on CPU | Saved `.npy` arrays, ID tables, `sample_submission.csv` | Byte-for-byte SHA-256 verified |

## Test-Time Data Forensics & Restorations

1. **RGB Channel-Permutation Restoration (`~1/3` of test):**
   - Galaxy/core chromaticity + quiet-sky border noise (`z`-band Red has highest border std in `96.58%` of clean train) + per-channel Laplacian variance (`R` max in `97.76%`, `R > B > G` in `89.7%`, `B > G > R` in `0.0%`) revealed that **`~34%` of test images** have uniformly random non-identity RGB channel permutations (`RBG`, `GRB`, `GBR`, `BRG`, `BGR`).
   - Our 6D detector flagged `4,804` rows (`91.7%` CV recall @ `0.5%` FPR); our refined `8D_ENS(full_lap + qsky85_lap)` detector increased honest 5-fold CV recall to **`98.28%` (`97.19%` exact-perm @ `0.5%` FPR)**, flagging `5,035` rows (`260` NEW + `79` RePerm + `4,696` kept, reverting `29` 6D FPs). Restoring `restore_perm` + dropping unrestored `r8`/`r9` on flagged rows lifted public LB by **`+0.0029`** (`0.8828 → 0.8857`).
2. **`G4_bright` Inverse-Gamma Restoration (`803` rows, `bg_med > 0.165`):**
   - Forensic scan identified `803` gamma-brightened test images (`x^0.78` signature across `bg_med`, `bg_qstd`, `core_raw`, `gam50/95`). Restoring `x^(log(0.129)/log(bg_med))` gained **`+0.0199` wF1** on natural bright-sky OOF and **`+0.0063`** on synthetic gamma OOF, lifting our best LB to **`0.8858`** (`final_nor89_8d_g4.csv`).

## Teammate Artifacts Attribution

- **Mohab Ahmed Bahnassy (`mohabahmedbahnassy/an2dl-meta`):** `train_list.csv` (3,995 cleaned, source-grouped rows), `pseudo_r7.npy`, `pseudo_r8.npy` (20 full-frame models, LB `0.8787`), and `pseudo_r9.npy` (14 crop models, LB `0.8781`).
- **Haseeb Ali (`haseeb1ali/an2dl-youssef`):** Notebook `11` (DINOv2-Large 22 ep on `AB_25`).
- **Belal Hamouda Sobh (`belalhamoudasobh/yo-final`):** Notebook `10` (DINOv2-Large 11 ep).
- **`youserabi3`:** Notebooks `12` (EVA-02-Large 14 ep), `13` (DINOv3-Large 20 ep), `15` (D8 TTA un-perm for 4 teammate ViTs), and `16` (8D delta + G4 inverse-gamma across all 16 models).
"""
    (PKG_DIR / "README.md").write_text(readme)
    print(f"[README OK] {PKG_DIR / 'README.md'}")


def rebuild_zip():
    files = sorted(p for p in PKG_DIR.iterdir() if p.is_file() and (p.suffix == ".ipynb" or p.name == "README.md"))
    assert len(files) == 18, f"Expected 17 notebooks + README.md = 18 files, got {len(files)}: {[f.name for f in files]}"
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in files:
            zf.write(p, arcname=f"submission_notebooks/{p.name}")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        names = zf.namelist()
        assert len(names) == 18
        for n in names:
            assert n.endswith((".ipynb", "README.md")), f"Unexpected file in zip: {n}"
            content = zf.read(n).decode("utf-8", errors="ignore")
            assert "KGAT_" not in content, f"Token pattern found in {n}!"
    size_kb = ZIP_PATH.stat().st_size / 1024
    sha = hashlib.sha256(ZIP_PATH.read_bytes()).hexdigest()
    print(f"\n[ZIP OK] {ZIP_PATH} ({len(names)} files, {size_kb:.1f} KB, SHA-256={sha[:12]})")
    for n in names:
        print(f"  - {n}")


def main():
    for dst_name, src_rel, header_md in NEW_EXECUTED:
        copy_executed_with_header(dst_name, src_rel, header_md)
    build_and_execute_99()
    write_readme()
    rebuild_zip()


if __name__ == "__main__":
    main()
