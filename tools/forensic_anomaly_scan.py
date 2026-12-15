#!/usr/bin/env python3
"""Comprehensive CPU forensic scan of AN2DL train (3,995) vs test (14,736):
1. Broad test-vs-train anomaly scan (after restoring the 4,804 known RGB-permuted test images),
   checking both test_normal vs train AND test_restored vs test_normal/train for ANY discrete
   corruption groups (>= 100 images).
2. RGB permutation detector recall analysis: lower thresholds + enhanced multi-feature detector
   evaluated via honest 5-fold synthetic permutation CV on clean train.
3. Train-side audit: list and plot all clean train images flagged as permuted (~0.5%).
"""
import io
import itertools
import json
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import gaussian_kde, ks_2samp

ROOT = Path(".").resolve()
ZIP_PATH = Path("/Users/yousefrabia/.gemini/antigravity/brain/bf675d63-c014-4766-8d3f-6c54fe9b375c/scratch/an2dl_data/an2dl2627.zip")
OUT_DIR = ROOT / "artifacts/final/forensic"
OUT_DIR.mkdir(parents=True, exist_ok=True)
EDA_DIR = ROOT / "eda"
EDA_DIR.mkdir(exist_ok=True)

PERMS = list(itertools.permutations([0, 1, 2]))
PERM_NAMES = ["".join("RGB"[i] for i in p) for p in PERMS]
INV_PERMS = []
for p in PERMS:
    inv = [0, 0, 0]
    for new_i, old_i in enumerate(p):
        inv[old_i] = new_i
    INV_PERMS.append(tuple(inv))

FEAT_NAMES = [
    "png_bytes",
    # Global stats per channel (R, G, B)
    "mean_r", "mean_g", "mean_b",
    "std_r", "std_g", "std_b",
    "p01_r", "p01_g", "p01_b",
    "p50_r", "p50_g", "p50_b",
    "p99_r", "p99_g", "p99_b",
    # Clipping & quantization
    "frac_zero_r", "frac_zero_g", "frac_zero_b",
    "frac_255_r", "frac_255_g", "frac_255_b",
    "n_uniq_r", "n_uniq_g", "n_uniq_b",
    # Quiet sky border (outer 20px)
    "bg_med_r", "bg_med_g", "bg_med_b",
    "bg_qstd_r", "bg_qstd_g", "bg_qstd_b",
    "bg_dx_r", "bg_dx_g", "bg_dx_b",
    "bg_dy_r", "bg_dy_g", "bg_dy_b",
    # Galaxy & core bg-subtracted
    "gal_sub_r", "gal_sub_g", "gal_sub_b",
    "core_sub_r", "core_sub_g", "core_sub_b",
    "core_raw_r", "core_raw_g", "core_raw_b",
    # Color / saturation / hue / inversion / gain
    "max_ch_diff_mean", "corr_rg", "corr_rb", "corr_gb",
    "gal_sat_mean", "gal_sat_p90", "gal_hue_deg",
    "gal_log_rg", "gal_log_bg", "core_log_rg", "core_log_bg",
    "qstd_log_rg", "qstd_log_bg", "dx_log_rg", "dx_log_bg",
    "min_core_minus_bg",  # negative => inverted channel!
    # Tone curve / gamma / contrast
    "gamma_ratio_50_95", "gamma_ratio_90_99",
    # Spatial / sharpness / blur / JPEG / corners / geometry
    "lap_var_r", "lap_var_g", "lap_var_b", "lap_var_gal",
    "bg_dx_over_qstd", "bg_dx_over_dy",
    "jpeg_block8_h", "jpeg_block8_v",
    "corner_min_std", "corner_min_mean", "border_zero_frac",
    "gal_area_frac", "gal_r50", "gal_com_dist",
    "outlier_3x3_frac",
]


def _extract_one(args):
    raw_bytes, perm = args
    with Image.open(io.BytesIO(raw_bytes)) as im:
        u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)
    if perm is not None:
        u8 = u8[:, :, perm]
    arr = u8.astype(np.float32) / 255.0
    H, W, _ = arr.shape

    png_bytes = float(len(raw_bytes))
    mean_c = arr.mean(axis=(0, 1))
    std_c = arr.std(axis=(0, 1))
    # Fast quantiles on 2x subsampled grid (128x128 = 16,384 px) for speed + precision
    sub = arr[::2, ::2, :].reshape(-1, 3)
    p01, p50, p99 = np.percentile(sub, [1, 50, 99], axis=0)

    frac_zero = (u8 == 0).mean(axis=(0, 1))
    frac_255 = (u8 == 255).mean(axis=(0, 1))
    n_uniq = np.array([
        np.count_nonzero(np.bincount(u8[:, :, c].ravel(), minlength=256))
        for c in range(3)
    ], dtype=np.float32)

    # Quiet sky border (outer 20px)
    border = np.concatenate([
        arr[:20, :, :].reshape(-1, 3),
        arr[-20:, :, :].reshape(-1, 3),
        arr[20:-20, :20, :].reshape(-1, 3),
        arr[20:-20, -20:, :].reshape(-1, 3),
    ], axis=0)
    bg_med = np.median(border, axis=0)
    b_lum = border.mean(axis=1)
    quiet = border[b_lum <= np.percentile(b_lum, 90)]
    bg_qstd = quiet.std(axis=0)
    bg_std_scalar = float(bg_qstd.mean())

    # High-freq pixel-to-pixel diff std on top+bottom 20px strips (clipped to quiet diffs)
    top_bot = np.concatenate([arr[:20, :, :], arr[-20:, :, :]], axis=0)  # (40, 256, 3)
    dx = np.diff(top_bot, axis=1)
    dy = np.diff(top_bot, axis=0)
    # Robust MAD-based std (immune to stars): 1.4826 * median(|d|) / sqrt(2)
    bg_dx = 1.4826 * np.median(np.abs(dx), axis=(0, 1)) / np.sqrt(2.0)
    bg_dy = 1.4826 * np.median(np.abs(dy), axis=(0, 1)) / np.sqrt(2.0)

    # Central galaxy crop (central 50% = 128x128)
    c = arr[64:192, 64:192, :]
    c_sub = np.clip(c - bg_med[None, None, :], 0.0, None)
    lum = c_sub.mean(axis=2)
    thr = max(3.0 * bg_std_scalar, float(np.percentile(lum, 90)))
    mask_gal = lum >= thr
    if mask_gal.sum() < 20:
        mask_gal = lum >= np.percentile(lum, 90)
    gal_sub = c_sub[mask_gal].mean(axis=0)

    # Bright core (top 3% in central 96x96)
    core = arr[80:176, 80:176, :]
    core_sub = np.clip(core - bg_med[None, None, :], 0.0, None)
    core_lum = core_sub.mean(axis=2)
    mask_core = core_lum >= np.percentile(core_lum, 97)
    core_raw = core[mask_core].mean(axis=0)
    core_sub_m = core_sub[mask_core].mean(axis=0)
    min_core_minus_bg = float((core_raw - bg_med).min())

    # Channel correlation & grayscale check
    max_ch_diff_mean = float(np.maximum(np.abs(arr[:, :, 0] - arr[:, :, 1]),
                                        np.abs(arr[:, :, 0] - arr[:, :, 2])).mean())
    def safe_corr(a, b):
        sa, sb = a.std(), b.std()
        if sa < 1e-6 or sb < 1e-6:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])
    corr_rg = safe_corr(sub[:, 0], sub[:, 1])
    corr_rb = safe_corr(sub[:, 0], sub[:, 2])
    corr_gb = safe_corr(sub[:, 1], sub[:, 2])

    # HSV saturation & hue on galaxy pixels
    gp = c[mask_gal]
    mx = gp.max(axis=1)
    mn = gp.min(axis=1)
    df = mx - mn
    sat = np.where(mx > 1e-4, df / np.maximum(mx, 1e-4), 0.0)
    gal_sat_mean = float(sat.mean())
    gal_sat_p90 = float(np.percentile(sat, 90))
    # Circular mean hue on galaxy mean bg-sub color
    gs = np.clip(gal_sub, 1e-6, None)
    r_, g_, b_ = gs[0], gs[1], gs[2]
    mxg, mng = max(r_, g_, b_), min(r_, g_, b_)
    dg = mxg - mng
    if dg < 1e-6:
        hue_deg = 0.0
    elif mxg == r_:
        hue_deg = (60.0 * ((g_ - b_) / dg)) % 360.0
    elif mxg == g_:
        hue_deg = (60.0 * ((b_ - r_) / dg) + 120.0) % 360.0
    else:
        hue_deg = (60.0 * ((r_ - g_) / dg) + 240.0) % 360.0

    eps = 1e-4
    gal_log_rg = float(np.log(max(gal_sub[0], eps) / max(gal_sub[1], eps)))
    gal_log_bg = float(np.log(max(gal_sub[2], eps) / max(gal_sub[1], eps)))
    core_log_rg = float(np.log(max(core_sub_m[0], eps) / max(core_sub_m[1], eps)))
    core_log_bg = float(np.log(max(core_sub_m[2], eps) / max(core_sub_m[1], eps)))
    qstd_log_rg = float(np.log(max(bg_qstd[0], eps) / max(bg_qstd[1], eps)))
    qstd_log_bg = float(np.log(max(bg_qstd[2], eps) / max(bg_qstd[1], eps)))
    dx_log_rg = float(np.log(max(bg_dx[0], eps) / max(bg_dx[1], eps)))
    dx_log_bg = float(np.log(max(bg_dx[2], eps) / max(bg_dx[1], eps)))

    # Gamma / tone curve shape on galaxy luminance
    lum_gal = lum[mask_gal]
    lp50, lp90, lp95, lp99 = np.percentile(lum_gal, [50, 90, 95, 99])
    gamma_50_95 = float(lp50 / max(lp95, 1e-4))
    gamma_90_99 = float(lp90 / max(lp99, 1e-4))

    # Sharpness: Laplacian variance per channel & on galaxy crop
    lap = (-4.0 * arr[1:-1, 1:-1, :] + arr[:-2, 1:-1, :] + arr[2:, 1:-1, :]
           + arr[1:-1, :-2, :] + arr[1:-1, 2:, :])
    lap_var = lap.var(axis=(0, 1))
    lap_gal = lap[63:191, 63:191, :].mean(axis=2)
    lap_var_gal = float(lap_gal.var())

    bg_dx_over_qstd = float(bg_dx.mean() / max(bg_qstd.mean(), 1e-5))
    bg_dx_over_dy = float(bg_dx.mean() / max(bg_dy.mean(), 1e-5))

    # JPEG 8x8 blockiness metric (boundary diffs at 7,15,23,... vs interior diffs)
    gray = arr.mean(axis=2)
    hd = np.abs(np.diff(gray, axis=1))  # (256, 255)
    vd = np.abs(np.diff(gray, axis=0))  # (255, 256)
    b_idx = np.arange(7, 255, 8)
    in_mask = np.ones(255, dtype=bool)
    in_mask[b_idx] = False
    jpeg_h = float(hd[:, b_idx].mean() / max(hd[:, in_mask].mean(), 1e-6))
    jpeg_v = float(vd[b_idx, :].mean() / max(vd[in_mask, :].mean(), 1e-6))

    # Corners (rotation padding / dead corners)
    corners = [arr[:12, :12], arr[:12, -12:], arr[-12:, :12], arr[-12:, -12:]]
    corner_min_std = float(min(cn.std() for cn in corners))
    corner_min_mean = float(min(cn.mean() for cn in corners))
    border_zero_frac = float((border.max(axis=1) == 0.0).mean())

    # Galaxy size, half-light radius r50, center of mass offset
    full_sub = np.clip(arr - bg_med[None, None, :], 0.0, None).mean(axis=2)
    gal_area_frac = float((full_sub > max(5.0 * bg_std_scalar, 0.05)).mean())
    yy, xx = np.mgrid[0:128, 0:128]
    w = np.clip(lum - 2.0 * bg_std_scalar, 0.0, None)
    w_sum = float(w.sum())
    if w_sum > 1e-5:
        cy = float((w * yy).sum() / w_sum)
        cx = float((w * xx).sum() / w_sum)
        com_dist = float(np.hypot(cx - 63.5, cy - 63.5))
        rr = np.hypot(xx - cx, yy - cy).ravel()
        order = np.argsort(rr)
        csum = np.cumsum(w.ravel()[order])
        r50 = float(rr[order[np.searchsorted(csum, 0.5 * w_sum)]])
    else:
        com_dist = 0.0
        r50 = 0.0

    # Salt & pepper / impulse noise: pixel differs from 4-neighbor average by > 0.15
    nb4 = 0.25 * (gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:])
    outlier_frac = float((np.abs(gray[1:-1, 1:-1] - nb4) > 0.15).mean())

    return np.array([
        png_bytes,
        *mean_c, *std_c, *p01, *p50, *p99,
        *frac_zero, *frac_255, *n_uniq,
        *bg_med, *bg_qstd, *bg_dx, *bg_dy,
        *gal_sub, *core_sub_m, *core_raw,
        max_ch_diff_mean, corr_rg, corr_rb, corr_gb,
        gal_sat_mean, gal_sat_p90, hue_deg,
        gal_log_rg, gal_log_bg, core_log_rg, core_log_bg,
        qstd_log_rg, qstd_log_bg, dx_log_rg, dx_log_bg,
        min_core_minus_bg,
        gamma_50_95, gamma_90_99,
        *lap_var, lap_var_gal,
        bg_dx_over_qstd, bg_dx_over_dy,
        jpeg_h, jpeg_v,
        corner_min_std, corner_min_mean, border_zero_frac,
        gal_area_frac, r50, com_dist,
        outlier_frac,
    ], dtype=np.float64)


def extract_split(zip_path: Path, members: list[str], perms: list):
    t0 = time.time()
    with zipfile.ZipFile(zip_path, "r") as zf:
        blobs = [zf.read(m) for m in members]
    tasks = list(zip(blobs, perms))
    with ProcessPoolExecutor(max_workers=10) as ex:
        rows = list(ex.map(_extract_one, tasks, chunksize=64))
    arr = np.asarray(rows, dtype=np.float64)
    print(f"  Extracted {arr.shape} in {time.time()-t0:.1f}s", flush=True)
    return arr


def main():
    tl = pd.read_csv(ROOT / "an2dl-dec4/meta/train_list.csv", dtype={"id": str})
    sample = pd.read_csv(ROOT / "artifacts/next-phase/sample_submission.csv", dtype={"id": str})
    fl_df = pd.read_csv(ROOT / "artifacts/final/rgb_perm/final_D_30_rgb_perm_flagged.csv", dtype={"id": str, "restore_perm": str})
    fl_map = {r["id"]: tuple(int(c) for c in str(r["restore_perm"]).strip()) for _, r in fl_df.iterrows()}

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        znames = set(zf.namelist())
    prefix = "an2dl2627/" if f"an2dl2627/train/{tl['id'].iloc[0]}.png" in znames else ""
    tr_members = [f"{prefix}train/{i}.png" for i in tl["id"]]
    te_members = [f"{prefix}test/{i}.png" for i in sample["id"]]
    te_perms = [fl_map.get(tid, None) for tid in sample["id"]]
    fl_mask = np.array([p is not None for p in te_perms], dtype=bool)
    assert fl_mask.sum() == 4804

    cache_path = OUT_DIR / "forensic_features_v1.npz"
    if cache_path.exists():
        d = np.load(cache_path)
        tr_X, te_X = d["tr_X"], d["te_X"]
        print(f"Loaded cached forensic features: train={tr_X.shape}, test={te_X.shape}")
    else:
        print(f"Extracting {len(FEAT_NAMES)} forensic features on {len(tr_members)} train + {len(te_members)} test (with 4,804 restored)...")
        tr_X = extract_split(ZIP_PATH, tr_members, [None] * len(tr_members))
        te_X = extract_split(ZIP_PATH, te_members, te_perms)
        np.savez_compressed(cache_path, tr_X=tr_X, te_X=te_X, feat_names=np.array(FEAT_NAMES))
        print(f"Saved {cache_path}")

    assert tr_X.shape[1] == len(FEAT_NAMES)
    clean_mask = (~tl["is_high"].to_numpy(dtype=bool)) if "is_high" in tl.columns else ~tl.duplicated("group").to_numpy()
    if clean_mask.sum() != tl["group"].nunique():
        clean_mask = ~tl.duplicated("group").to_numpy()
    tr_clean = tr_X[clean_mask]
    tr_high = tr_X[~clean_mask]
    te_norm = te_X[~fl_mask]
    te_rest = te_X[fl_mask]

    print(f"\nCounts: train_clean={len(tr_clean)}, train_high={len(tr_high)}, test_normal={len(te_norm)}, test_restored={len(te_rest)}")

    # === 1A. Univariate KS + extreme-tail scan: test_normal vs train_clean, AND test_restored vs test_normal ===
    print("\n=== 1A. TOP DISTRIBUTION SHIFTS: test_normal (9,932) vs train_clean (3,038) ===")
    rows_a = []
    for j, name in enumerate(FEAT_NAMES):
        a, b = tr_clean[:, j], te_norm[:, j]
        ks = ks_2samp(a, b).statistic
        lo1, hi1 = np.percentile(a, [0.5, 99.5])
        lo0, hi0 = np.min(a), np.max(a)
        te_below = int((b < lo1).sum())
        te_above = int((b > hi1).sum())
        te_out_hard = int(((b < lo0) | (b > hi0)).sum())
        excess_lo = te_below - int(0.005 * len(b))
        excess_hi = te_above - int(0.005 * len(b))
        rows_a.append((ks, max(excess_lo, excess_hi), te_out_hard, name, np.median(a), np.median(b), lo1, hi1, te_below, te_above))
    rows_a.sort(reverse=True)
    print(f"{'Feature':20s} | {'KS':>6s} | {'tr_med':>9s} | {'te_med':>9s} | {'<tr0.5%':>7s} | {'>tr99.5%':>8s} | {'outside_tr_minmax':>17s}")
    for ks, ex, hard, name, med_a, med_b, lo1, hi1, tb, ta in rows_a[:25]:
        print(f"{name:20s} | {ks:6.4f} | {med_a:9.4f} | {med_b:9.4f} | {tb:7d} | {ta:8d} | {hard:17d}")

    print("\n=== 1B. RESIDUAL CHECK ON 4,804 RESTORED IMAGES: test_restored (4,804) vs test_normal (9,932) ===")
    rows_b = []
    for j, name in enumerate(FEAT_NAMES):
        a, b = te_norm[:, j], te_rest[:, j]
        ks = ks_2samp(a, b).statistic
        lo1, hi1 = np.percentile(a, [0.5, 99.5])
        tb, ta = int((b < lo1).sum()), int((b > hi1).sum())
        rows_b.append((ks, name, np.median(a), np.median(b), tb, ta))
    rows_b.sort(reverse=True)
    print(f"{'Feature':20s} | {'KS':>6s} | {'norm_med':>9s} | {'rest_med':>9s} | {'<nm0.5%':>7s} | {'>nm99.5%':>8s}")
    for ks, name, med_a, med_b, tb, ta in rows_b[:20]:
        print(f"{name:20s} | {ks:6.4f} | {med_a:9.4f} | {med_b:9.4f} | {tb:7d} | {ta:8d}")

    print("\n=== 1C. EXCESS TAIL SCAN (test_normal > 100 excess images outside train_clean [0.5%, 99.5%]) ===")
    rows_tail = sorted(rows_a, key=lambda x: -x[1])
    for ks, ex, hard, name, med_a, med_b, lo1, hi1, tb, ta in rows_tail[:20]:
        if ex >= 50 or hard >= 50:
            print(f"  {name:20s} | max_excess={ex:5d} | <p0.5%={tb:5d} (exp {int(0.005*len(te_norm))}) | >p99.5%={ta:5d} | outside_minmax={hard:5d}")

    # === 1D. SPECIFIC KNOWN-CORRUPTION CHECKS across ALL 14,736 test (restored) vs train_clean ===
    print("\n=== 1D. SPECIFIC DISCRETE CORRUPTION CHECKS (test_normal | test_restored | train_clean | train_high) ===")
    idx = {n: i for i, n in enumerate(FEAT_NAMES)}
    checks = [
        ("Inverted sky (bg_med_mean > 0.35)", lambda X: X[:, [idx['bg_med_r'], idx['bg_med_g'], idx['bg_med_b']]].mean(1) > 0.35),
        ("Inverted channel (min_core_minus_bg < -0.02)", lambda X: X[:, idx['min_core_minus_bg']] < -0.02),
        ("Grayscale (max_ch_diff_mean < 0.005)", lambda X: X[:, idx['max_ch_diff_mean']] < 0.005),
        ("Low-sat (gal_sat_mean < 0.08)", lambda X: X[:, idx['gal_sat_mean']] < 0.08),
        ("High-sat (gal_sat_mean > 0.65)", lambda X: X[:, idx['gal_sat_mean']] > 0.65),
        ("Dead/zero channel (frac_zero > 0.90)", lambda X: X[:, [idx['frac_zero_r'], idx['frac_zero_g'], idx['frac_zero_b']]].max(1) > 0.90),
        ("Heavy zero clip (frac_zero > 0.50)", lambda X: X[:, [idx['frac_zero_r'], idx['frac_zero_g'], idx['frac_zero_b']]].max(1) > 0.50),
        ("Heavy 255 clip (frac_255 > 0.05)", lambda X: X[:, [idx['frac_255_r'], idx['frac_255_g'], idx['frac_255_b']]].max(1) > 0.05),
        ("Posterized (min n_uniq < 100)", lambda X: X[:, [idx['n_uniq_r'], idx['n_uniq_g'], idx['n_uniq_b']]].min(1) < 100),
        ("JPEG 8x8 blocky (max jpeg_block8 > 1.10)", lambda X: np.maximum(X[:, idx['jpeg_block8_h']], X[:, idx['jpeg_block8_v']]) > 1.10),
        ("Blurred/resized sky (bg_dx/qstd < 0.70)", lambda X: X[:, idx['bg_dx_over_qstd']] < 0.70),
        ("Ultra-sharp/noisy sky (bg_dx/qstd > 1.15)", lambda X: X[:, idx['bg_dx_over_qstd']] > 1.15),
        ("Anisotropic (|log(dx/dy)| > 0.15)", lambda X: np.abs(np.log(np.clip(X[:, idx['bg_dx_over_dy']], 1e-4, None))) > 0.15),
        ("Black/const corner (corner_min_std < 0.002)", lambda X: X[:, idx['corner_min_std']] < 0.002),
        ("Border zeros (border_zero_frac > 0.05)", lambda X: X[:, idx['border_zero_frac']] > 0.05),
        ("High bg noise (bg_qstd_mean > 0.07)", lambda X: X[:, [idx['bg_qstd_r'], idx['bg_qstd_g'], idx['bg_qstd_b']]].mean(1) > 0.07),
        ("Very low bg noise (bg_qstd_mean < 0.008)", lambda X: X[:, [idx['bg_qstd_r'], idx['bg_qstd_g'], idx['bg_qstd_b']]].mean(1) < 0.008),
        ("Salt&pepper (outlier_3x3_frac > 0.02)", lambda X: X[:, idx['outlier_3x3_frac']] > 0.02),
        ("Off-center galaxy (com_dist > 15 px)", lambda X: X[:, idx['gal_com_dist']] > 15.0),
        ("Small PNG (< 40 KB)", lambda X: X[:, idx['png_bytes']] < 40000),
        ("Huge PNG (> 140 KB)", lambda X: X[:, idx['png_bytes']] > 140000),
    ]
    for label, fn in checks:
        c_nm = int(fn(te_norm).sum())
        c_rs = int(fn(te_rest).sum())
        c_tc = int(fn(tr_clean).sum())
        c_th = int(fn(tr_high).sum())
        print(f"  {label:46s} | nm={c_nm:4d} ({c_nm/len(te_norm)*100:5.2f}%) | rs={c_rs:4d} ({c_rs/len(te_rest)*100:5.2f}%) | tr_c={c_tc:4d} ({c_tc/len(tr_clean)*100:5.2f}%) | tr_h={c_th:4d} ({c_th/len(tr_high)*100:5.2f}%)")

    # === 1E. HISTOGRAM EXCESS BIN SCAN: look for ANY localized discrete spike/peak in test_normal vs train_clean ===
    print("\n=== 1E. DISCRETE LOCALIZED PEAK SCAN (40-bin histogram excess >= 100 imgs in test_normal vs train_clean) ===")
    peak_hits = []
    for j, name in enumerate(FEAT_NAMES):
        a, b = tr_clean[:, j], te_norm[:, j]
        lo, hi = np.percentile(np.concatenate([a, b]), [0.1, 99.9])
        if hi <= lo + 1e-9:
            continue
        ha, edges = np.histogram(a, bins=40, range=(lo, hi))
        hb, _ = np.histogram(b, bins=40, range=(lo, hi))
        pa = ha / len(a)
        pb = hb / len(b)
        excess_cnt = hb - pa * len(b)
        best_bin = int(np.argmax(excess_cnt))
        # Also look for bins where train has <= 0.3% density but test has >= 100 images!
        novel_bins = np.where((pa < 0.003) & (hb >= 80))[0]
        if excess_cnt[best_bin] >= 120 or len(novel_bins) > 0:
            peak_hits.append((
                float(excess_cnt[best_bin]),
                len(novel_bins),
                name,
                best_bin,
                float(edges[best_bin]), float(edges[best_bin+1]),
                int(hb[best_bin]), int(ha[best_bin]),
                [(float(edges[k]), float(edges[k+1]), int(hb[k]), int(ha[k])) for k in novel_bins[:3]]
            ))
    peak_hits.sort(reverse=True)
    for ex, nnov, name, bb, e0, e1, chb, cha, nov in peak_hits[:20]:
        print(f"  {name:20s} | max_bin_excess={ex:6.1f} @ [{e0:.4f},{e1:.4f}] (te={chb}, tr={cha}) | novel_bins={nnov} {nov}")


if __name__ == "__main__":
    main()
