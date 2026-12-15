#!/usr/bin/env python3
"""Build and execute artifacts/final/submission_notebooks/00d_rgb_perm_and_g4_oof_benchmark.ipynb
showing ALL local CV/OOF validation results in visible output cells:
  1. Supervised 5-fold OOF summary (E1 ConvNeXt-S, E2 EffNetV2-S, E1+E2) & D1-A/D1-B aug CV
  2. Honest 5-fold synthetic permutation CV for 6D vs 8D RGB-permutation detectors
  3. Honest D1-A OOF RGB-permutation restoration benchmark (Part A, n=1,199 leak-free rows)
  4. Honest D1-A OOF G4_bright inverse-gamma vs sky-pedestal benchmark (natural + synthetic)
"""
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(".").resolve()
PKG_DIR = ROOT / "artifacts/final/submission_notebooks"
PKG_DIR.mkdir(parents=True, exist_ok=True)

CELL_1 = '''# Step 1: Locate project root and load canonical training manifest (3,995 cleaned, source-grouped rows)
import io
import itertools
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import gaussian_kde
from sklearn.metrics import f1_score
import torch
import torch.nn.functional as F
import timm

cwd = Path.cwd().resolve()
ROOT = next(p for p in [cwd, *cwd.parents] if (p / "an2dl-dec4/meta/train_list.csv").is_file())
ZIP_PATH = Path("/Users/yousefrabia/.gemini/antigravity/brain/bf675d63-c014-4766-8d3f-6c54fe9b375c/scratch/an2dl_data/an2dl2627.zip")
D1A_DIR = ROOT / "an2dl-dec4/out/d1-dec5/an2dl-d1-augmentation-cv/v1/d1-a-original-aug-cv01"

# Load cleaned manifest: 3,995 rows across 3,038 unique source galaxy groups (5 leak-free folds)
tl = pd.read_csv(ROOT / "an2dl-dec4/meta/train_list.csv", dtype={"id": str})
y_all = tl["label"].to_numpy(dtype=np.int64)
is_eval = tl["is_eval"].to_numpy(dtype=bool) if "is_eval" in tl.columns else ~tl.duplicated("group").to_numpy()
clean_mask = ~tl["is_high"].to_numpy(dtype=bool) if "is_high" in tl.columns and (~tl["is_high"].to_numpy(dtype=bool)).sum() == tl["group"].nunique() else ~tl.duplicated("group").to_numpy()
print(f"Manifest loaded: {len(tl)} rows | {tl['group'].nunique()} unique source groups | {int(is_eval.sum())} clean is_eval rows")
'''

CELL_2 = '''# Step 2: Summarize supervised 5-fold OOF (E1, E2, E1+E2) and 2-fold augmentation CV (D1-A vs D1-B)
def eval_wf1(y_true: np.ndarray, probs: np.ndarray):
    """Compute competition metric (support-weighted F1) and rare class-0 F1."""
    pred = probs.argmax(axis=1)
    wf1 = float(f1_score(y_true, pred, average="weighted"))
    c0_f1 = float(f1_score(y_true, pred, average=None, labels=list(range(10)))[0])
    return wf1, c0_f1

# Load saved out-of-fold probability arrays from E1 (ConvNeXt-S) and E2 (EffNetV2-S)
oof_e1 = np.load(ROOT / "an2dl-dec4/an2dl-x-e1-cnxs/output/e1-cnxs/oof.npy")
oof_e2 = np.load(ROOT / "an2dl-dec4/an2dl-x-e2-effv2s/output/e2-effv2s/oof.npy")
oof_e12 = 0.5 * oof_e1 + 0.5 * oof_e2

print("=== 1. SUPERVISED 5-FOLD SOURCE-GROUPED OOF RESULTS (ZERO PSEUDO-LABELS) ===")
for name, oof in [("E1 ConvNeXt-Small (5-fold)", oof_e1), ("E2 EffNetV2-Small (5-fold)", oof_e2), ("E1 + E2 50/50 Blend", oof_e12)]:
    w_all, c0_all = eval_wf1(y_all, oof)
    w_ev, c0_ev = eval_wf1(y_all[is_eval], oof[is_eval])
    print(f"  {name:28s} | all(3995) wF1={w_all:.5f} (c0={c0_all:.4f}) | clean is_eval(2998) wF1={w_ev:.5f} (c0={c0_ev:.4f})")

# Load 2-fold augmentation ablation metrics (D1-A original aug vs D1-B proposed aug)
d1_metrics = json.loads((ROOT / "an2dl-dec4/out/d1-dec5/an2dl-d1-augmentation-cv/v1/d1_cv_metrics.json").read_text())
print("\\n=== 2. AUGMENTATION ABLATION CV (FOLDS 0 & 1 POOLED, n=1,199 CLEAN is_eval) ===")
for run_key in ["d1-a-original-aug-cv01", "d1-b-proposed-aug-cv01"]:
    f0 = d1_metrics[run_key]["0"]["weighted_f1"]
    f1 = d1_metrics[run_key]["1"]["weighted_f1"]
    pl = d1_metrics[run_key]["pooled"]["weighted_f1"]
    c0 = d1_metrics[run_key]["pooled"]["per_class_f1"][0]
    print(f"  {run_key:26s} | fold0={f0:.5f} | fold1={f1:.5f} | pooled={pl:.5f} (c0 F1={c0:.4f})")
'''

CELL_3 = '''# Step 3: Honest 5-fold synthetic RGB-permutation detector CV (6D baseline vs 8D ENS(full_lap + qsky85_lap))
PERMS = list(itertools.permutations([0, 1, 2]))
PERM_NAMES = ["".join("RGB"[i] for i in p) for p in PERMS]
INV_PERMS = [tuple(p.index(i) for i in range(3)) for p in PERMS]

def log_ratios(rgb: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Convert positive 3-channel stats into 2D gain-invariant log-ratios [log(R/G), log(B/G)]."""
    r = np.clip(rgb[:, 0], eps, None)
    g = np.clip(rgb[:, 1], eps, None)
    b = np.clip(rgb[:, 2], eps, None)
    return np.stack([np.log(r / g), np.log(b / g)], axis=1)

# Load pre-extracted galaxy/core/quiet-sky stats and full/qsky85 Laplacian variance for clean train (3,038)
v2 = np.load(ROOT / "artifacts/final/rgb_perm/channel_stats_v2_cache.npz")
tr_v2_c = v2["tr_stats"][clean_mask]
tr_q = np.load(ROOT / "artifacts/final/forensic/qsky_lap_raw_cache.npz")["tr_q"]

rng = np.random.RandomState(42)
n_tr = len(tr_v2_c)
folds = np.arange(n_tr) % 5
rng.shuffle(folds)

def eval_kde_cv(tr_blocks: list[np.ndarray]):
    """Run strictly out-of-fold 5-fold KDE log-likelihood scoring on clean and all 5 synthetic permutations."""
    pack = np.hstack(tr_blocks)
    n_bl = len(tr_blocks)
    def build_feat(arr, perm):
        p = list(perm)
        return np.hstack([log_ratios(arr[:, 3*b:3*b+3][:, p]) for b in range(n_bl)])
    oof_c = np.zeros((n_tr, 6), dtype=np.float64)
    oof_s = np.zeros((n_tr, 5, 6), dtype=np.float64)
    for f in range(5):
        Xf = build_feat(pack[folds != f], (0, 1, 2))
        mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
        kde = gaussian_kde(((Xf - mu) / sd).T, bw_method="scott")
        va = pack[folds == f]
        for k, inv_p in enumerate(INV_PERMS):
            oof_c[folds == f, k] = kde.logpdf(((build_feat(va, inv_p) - mu) / sd).T)
        for p_idx in range(1, 6):
            p_obs = PERMS[p_idx]
            for k, inv_p in enumerate(INV_PERMS):
                comp = tuple(p_obs[j] for j in inv_p)
                oof_s[folds == f, p_idx - 1, k] = kde.logpdf(((build_feat(va, comp) - mu) / sd).T)
    return oof_c, oof_s

# Evaluate 6D (gal+core+qstd), 8D_full, 8D_qsky85, and our final 8D ensemble
oc6, os6 = eval_kde_cv([tr_v2_c[:, 3:6], tr_v2_c[:, 9:12], tr_v2_c[:, 18:21]])
oc_f, os_f = eval_kde_cv([tr_v2_c[:, 3:6], tr_v2_c[:, 9:12], tr_v2_c[:, 18:21], tr_q[:, 0:3]])
oc_q, os_q = eval_kde_cv([tr_v2_c[:, 3:6], tr_v2_c[:, 9:12], tr_v2_c[:, 18:21], tr_q[:, 3:6]])
oc_ens, os_ens = 0.5 * oc_f + 0.5 * oc_q, 0.5 * os_f + 0.5 * os_q

true_k = np.repeat(np.arange(1, 6), n_tr)
print("=== 3. HONEST 5-FOLD SYNTHETIC RGB-PERMUTATION DETECTOR CV (n=3,038 clean x 5 perms = 15,190) ===")
for name, oc, os_ in [("6D (gal+core+qstd)", oc6, os6), ("8D_ENS (full_lap + qsky85_lap)", oc_ens, os_ens)]:
    dll_c = oc[:, 1:].max(1) - oc[:, 0]
    syn = os_.transpose(1, 0, 2).reshape(-1, 6)
    best_s, dll_s = syn[:, 1:].argmax(1) + 1, syn[:, 1:].max(1) - syn[:, 0]
    thr = float(np.quantile(dll_c, 0.995))  # 0.5% OOF FPR threshold
    rec = float((dll_s > thr).mean())
    ex = float(((dll_s > thr) & (best_s == true_k)).mean())
    print(f"  {name:32s} @ FPR=0.5% (thr={thr:5.2f}) | Recall={rec:.4f} | Exact-Perm={ex:.4f}")
'''

CELL_4 = '''# Step 4: Honest D1-A OOF benchmark for BOTH RGB-permutation restoration AND G4_bright inverse-gamma restoration
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
idx0 = np.load(D1A_DIR / "oof_idx_fold0.npy")
idx1 = np.load(D1A_DIR / "oof_idx_fold1.npy")
all_idx = np.concatenate([idx0, idx1])
fold_tag = np.concatenate([np.zeros(len(idx0), dtype=int), np.ones(len(idx1), dtype=int)])
y_d1 = tl["label"].to_numpy(dtype=np.int64)[all_idx]
ev_d1 = tl["is_eval"].to_numpy(dtype=bool)[all_idx]

def bg_med_rgb(u8: np.ndarray) -> np.ndarray:
    """Compute outer 20px border median RGB background intensity in [0, 1]."""
    arr = u8.astype(np.float32) / 255.0
    b = np.concatenate([arr[:20, :].reshape(-1, 3), arr[-20:, :].reshape(-1, 3),
                        arr[20:-20, :20].reshape(-1, 3), arr[20:-20, -20:].reshape(-1, 3)], axis=0)
    return np.median(b, axis=0)

def pedestal_sub(u8: np.ndarray, target_bg: float = 0.129) -> np.ndarray:
    """Subtract excess sky pedestal above target_bg."""
    arr = u8.astype(np.float32) / 255.0
    shift = np.maximum(bg_med_rgb(u8) - target_bg, 0.0)
    return np.round(np.clip(arr - shift[None, None, :], 0.0, 1.0) * 255.0).astype(np.uint8)

def inverse_gamma(u8: np.ndarray, target_bg: float = 0.129) -> np.ndarray:
    """Restore gamma-brightened images via x^(log(target_bg)/log(bg_med)) when bg_med > target_bg."""
    arr = u8.astype(np.float32) / 255.0
    bm = float(bg_med_rgb(u8).mean())
    if bm <= target_bg:
        return u8
    g = float(np.clip(np.log(target_bg) / np.log(max(bm, 1e-4)), 1.0, 2.5))
    return np.round(np.clip(np.power(np.clip(arr, 1e-6, 1.0), g), 0.0, 1.0) * 255.0).astype(np.uint8)

def infer_d1a_oof(imgs_u8: np.ndarray, ftag: np.ndarray) -> np.ndarray:
    """Run held-out D1-A ConvNeXt-S fold models strictly on their own validation folds (zero leakage)."""
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    probs = np.zeros((len(imgs_u8), 10), dtype=np.float32)
    for fid, ckpt in [(0, "model_fold0.pt"), (1, "model_fold1.pt")]:
        sel = np.where(ftag == fid)[0]
        if len(sel) == 0:
            continue
        model = timm.create_model("convnext_small.fb_in22k_ft_in1k", pretrained=False, num_classes=10)
        model.load_state_dict(torch.load(D1A_DIR / ckpt, map_location="cpu", weights_only=True))
        model.to(dev).eval()
        with torch.inference_mode():
            for s in range(0, len(sel), 64):
                xb = torch.from_numpy(imgs_u8[sel[s:s + 64]]).to(dev).permute(0, 3, 1, 2).float() / 255.0
                xb = F.interpolate(xb, size=(320, 320), mode="bicubic", align_corners=False).clamp(0, 1)
                probs[sel[s:s + 64]] = model((xb - mean) / std).softmax(dim=1).cpu().numpy()
        del model
    return probs

# Load held-out fold-0 + fold-1 PNGs once from competition zip
with zipfile.ZipFile(ZIP_PATH, "r") as zf:
    znames = set(zf.namelist())
    pref = "an2dl2627/" if f"an2dl2627/train/{tl['id'].iloc[0]}.png" in znames else ""
    imgs_d1 = np.empty((len(all_idx), 256, 256, 3), dtype=np.uint8)
    bms_d1 = np.zeros(len(all_idx), dtype=np.float32)
    for j, ri in enumerate(all_idx):
        with Image.open(io.BytesIO(zf.read(f"{pref}train/{tl['id'].iloc[ri]}.png"))) as im:
            u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)
        imgs_d1[j] = u8
        bms_d1[j] = float(bg_med_rgb(u8).mean())

# --- Benchmark 4A: RGB-permutation restoration on 1,199 clean is_eval OOF rows (1/3 randomly permuted) ---
ev_imgs = imgs_d1[ev_d1]
ev_ftag = fold_tag[ev_d1]
ev_y = y_d1[ev_d1]
ev_rows_global = all_idx[ev_d1]
tr_stats_all = v2["tr_stats"]

# Fit 6D detector strictly out-of-fold (excluding each image's own group!) on clean train
rng_p = np.random.RandomState(42)
perm_assign = np.zeros(len(ev_y), dtype=int)
chosen = rng_p.choice(len(ev_y), size=400, replace=False)  # 1/3 = 400 / 1,199
perm_assign[chosen] = rng_p.randint(1, 6, size=len(chosen))

imgs_perm = np.stack([ev_imgs[i][:, :, list(PERMS[perm_assign[i]])] for i in range(len(ev_y))])
# Restore using out-of-fold 6D detector trained on non-held-out clean groups
ev_groups = set(tl["group"].iloc[ev_rows_global].tolist())
fit_stats = tr_stats_all[clean_mask & (~tl["group"].isin(ev_groups).to_numpy())]
def f6_arr(st, perm):
    p = list(perm)
    return np.hstack([log_ratios(st[:, 3:6][:, p]), log_ratios(st[:, 9:12][:, p]), log_ratios(st[:, 18:21][:, p])])
Xf6 = f6_arr(fit_stats, (0, 1, 2))
mu6, sd6 = Xf6.mean(0), Xf6.std(0) + 1e-6
kde6 = gaussian_kde(((Xf6 - mu6) / sd6).T, bw_method="scott")

# Permute cached stats identically to imgs_perm and score all 6 inverse perms
ev_st_perm = tr_stats_all[ev_rows_global].copy()
for i, pk in enumerate(perm_assign):
    if pk > 0:
        fp = list(PERMS[pk])
        for sl in (slice(3, 6), slice(9, 12), slice(18, 21)):
            ev_st_perm[i, sl] = ev_st_perm[i, sl][fp]
ll6 = np.column_stack([kde6.logpdf(((f6_arr(ev_st_perm, inv_p) - mu6) / sd6).T) for inv_p in INV_PERMS])
pred_k = np.where((ll6[:, 1:].max(1) - ll6[:, 0]) > 5.3669, ll6[:, 1:].argmax(1) + 1, 0)
imgs_rest = np.stack([imgs_perm[i][:, :, list(INV_PERMS[pred_k[i]])] for i in range(len(ev_y))])

p_clean = infer_d1a_oof(ev_imgs, ev_ftag)
p_perm  = infer_d1a_oof(imgs_perm, ev_ftag)
p_rest  = infer_d1a_oof(imgs_rest, ev_ftag)

print(f"=== 4A. HONEST D1-A OOF RGB-PERMUTATION BENCHMARK (n={len(ev_y)}, 1/3=400 permuted, single view) ===")
for tag, pr in [("(a) All clean baseline", p_clean), ("(b) 1/3 RGB-permuted", p_perm), ("(c) Restored w/ OOF detector", p_rest)]:
    w, c0 = eval_wf1(ev_y, pr)
    print(f"  {tag:30s} | wF1={w:.5f} | c0 F1={c0:.4f}")
print(f"  Expected OOF gain (c) - (b)    = {eval_wf1(ev_y, p_rest)[0] - eval_wf1(ev_y, p_perm)[0]:+.5f} wF1")

# --- Benchmark 4B: G4_bright inverse-gamma vs sky-pedestal subtraction on honest D1-A OOF ---
bright_nat = bms_d1 > 0.165
imgs_bn = imgs_d1[bright_nat]
p_bn_raw = infer_d1a_oof(imgs_bn, fold_tag[bright_nat])
p_bn_ped = infer_d1a_oof(np.stack([pedestal_sub(im) for im in imgs_bn]), fold_tag[bright_nat])
p_bn_ig  = infer_d1a_oof(np.stack([inverse_gamma(im) for im in imgs_bn]), fold_tag[bright_nat])

clean_g4 = ev_d1 & (bms_d1 <= 0.165)
imgs_cg = imgs_d1[clean_g4]
y_cg, ft_cg = y_d1[clean_g4], fold_tag[clean_g4]
imgs_syn_g = np.round(np.clip(np.power(np.clip(imgs_cg.astype(np.float32) / 255.0, 1e-6, 1.0), 0.78), 0.0, 1.0) * 255.0).astype(np.uint8)
p_sg_raw = infer_d1a_oof(imgs_syn_g, ft_cg)
p_sg_ig  = infer_d1a_oof(np.stack([inverse_gamma(im) for im in imgs_syn_g]), ft_cg)

print(f"\\n=== 4B. HONEST D1-A OOF G4_BRIGHT RESTORATION BENCHMARK ===")
print(f"  Natural bright-sky OOF (n={int(bright_nat.sum())}, bg>0.165): raw={eval_wf1(y_d1[bright_nat], p_bn_raw)[0]:.5f} | pedestal_sub={eval_wf1(y_d1[bright_nat], p_bn_ped)[0]:.5f} ({eval_wf1(y_d1[bright_nat], p_bn_ped)[0]-eval_wf1(y_d1[bright_nat], p_bn_raw)[0]:+.5f}) | inv_gamma={eval_wf1(y_d1[bright_nat], p_bn_ig)[0]:.5f} ({eval_wf1(y_d1[bright_nat], p_bn_ig)[0]-eval_wf1(y_d1[bright_nat], p_bn_raw)[0]:+.5f})")
print(f"  Synthetic gamma x^0.78 (n={len(y_cg)}):          raw={eval_wf1(y_cg, p_sg_raw)[0]:.5f} | inv_gamma={eval_wf1(y_cg, p_sg_ig)[0]:.5f} ({eval_wf1(y_cg, p_sg_ig)[0]-eval_wf1(y_cg, p_sg_raw)[0]:+.5f})")
'''

def main():
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# 00d — Local CV/OOF Validation Summary, RGB-Permutation & `G4_bright` Benchmarks\n\n"
            "- **Goal:** Consolidate and execute all leak-free local validation checks on CPU/MPS with visible cell outputs:\n"
            "  1. 5-fold source-grouped supervised OOF (`E1` ConvNeXt-S, `E2` EffNetV2-S, `E1+E2`) and 2-fold augmentation CV (`D1-A` vs `D1-B`).\n"
            "  2. 5-fold synthetic permutation CV comparing our **6D** vs **8D `ENS(full_lap + qsky85_lap)`** RGB-channel permutation detectors.\n"
            "  3. Honest `D1-A` OOF benchmark of RGB-permutation degradation and restoration (`n = 1,199` clean rows).\n"
            "  4. Honest `D1-A` OOF benchmark of `G4_bright` inverse-gamma restoration vs sky-pedestal subtraction."
        ),
        nbf.v4.new_markdown_cell("### Step 1 — Load Canonical Cleaned Manifest & Leak-Free Source Groups"),
        nbf.v4.new_code_cell(CELL_1),
        nbf.v4.new_markdown_cell("### Step 2 — Supervised 5-Fold OOF (`E1`, `E2`, `E1+E2`) & Augmentation Ablation (`D1-A` vs `D1-B`)"),
        nbf.v4.new_code_cell(CELL_2),
        nbf.v4.new_markdown_cell("### Step 3 — Honest 5-Fold RGB-Permutation Detector CV (`6D` vs `8D` Ensemble)"),
        nbf.v4.new_code_cell(CELL_3),
        nbf.v4.new_markdown_cell("### Step 4 — Honest `D1-A` OOF Benchmarks: RGB Permutation Restoration & `G4_bright` Inverse-Gamma"),
        nbf.v4.new_code_cell(CELL_4),
    ]
    client = NotebookClient(nb, timeout=360, kernel_name="python3", resources={"metadata": {"path": str(PKG_DIR)}})
    client.execute()
    dst = PKG_DIR / "00d_rgb_perm_and_g4_oof_benchmark.ipynb"
    nbf.write(nb, dst)
    print(f"[EXECUTED OK] {dst}")
    for c in nb.cells:
        if c.cell_type == "code":
            for out in c.get("outputs", []):
                if out.get("output_type") == "stream":
                    print(out.get("text", "").rstrip())


if __name__ == "__main__":
    main()
