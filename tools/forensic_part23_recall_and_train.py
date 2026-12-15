#!/usr/bin/env python3
"""Part 2 (RGB permutation detector recall + enhanced equivariant detector + GPU cost)
and Part 3 (train-side permuted image audit + visual contact sheet)."""
import io
import itertools
import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import gaussian_kde

ROOT = Path(".").resolve()
ZIP_PATH = Path("/Users/yousefrabia/.gemini/antigravity/brain/bf675d63-c014-4766-8d3f-6c54fe9b375c/scratch/an2dl_data/an2dl2627.zip")
OUT_DIR = ROOT / "artifacts/final/forensic"
EDA_DIR = ROOT / "eda"

PERMS = list(itertools.permutations([0, 1, 2]))
PERM_NAMES = ["".join("RGB"[i] for i in p) for p in PERMS]
INV_PERMS = []
for p in PERMS:
    inv = [0, 0, 0]
    for new_i, old_i in enumerate(p):
        inv[old_i] = new_i
    INV_PERMS.append(tuple(inv))


def log_ratios(rgb: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    r = np.clip(rgb[:, 0], eps, None)
    g = np.clip(rgb[:, 1], eps, None)
    b = np.clip(rgb[:, 2], eps, None)
    return np.stack([np.log(r / g), np.log(b / g)], axis=1)


def build_6d(stats: np.ndarray, perm=(0, 1, 2)) -> np.ndarray:
    p = list(perm)
    return np.hstack([
        log_ratios(stats[:, 3:6][:, p]),
        log_ratios(stats[:, 9:12][:, p]),
        log_ratios(stats[:, 18:21][:, p]),
    ])


def eval_detector_cv(tr_clean_raw, te_raw, feat_fn, label_name):
    """Honest 5-fold CV on clean train (3,038) + full-fit scoring on test (14,736)."""
    rng = np.random.RandomState(42)
    n_tr = len(tr_clean_raw)
    folds = np.arange(n_tr) % 5
    rng.shuffle(folds)

    oof_ll_clean = np.zeros((n_tr, 6), dtype=np.float64)
    oof_ll_syn = np.zeros((n_tr, 5, 6), dtype=np.float64)

    for f in range(5):
        tr_s = tr_clean_raw[folds != f]
        va_s = tr_clean_raw[folds == f]
        Xf = feat_fn(tr_s, (0, 1, 2))
        mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
        kde = gaussian_kde(((Xf - mu) / sd).T, bw_method="scott")

        # Clean val rows under all 6 inverse perms
        for k, inv_p in enumerate(INV_PERMS):
            Xv = (feat_fn(va_s, inv_p) - mu) / sd
            oof_ll_clean[folds == f, k] = kde.logpdf(Xv.T)

        # Synthetically permuted val rows (for each of the 5 non-identity obs perms)
        for p_idx in range(1, 6):
            p_obs = PERMS[p_idx]
            # Compose obs perm p_obs with candidate restore perm inv_p
            for k, inv_p in enumerate(INV_PERMS):
                comp = tuple(p_obs[j] for j in inv_p)
                Xv = (feat_fn(va_s, comp) - mu) / sd
                oof_ll_syn[folds == f, p_idx - 1, k] = kde.logpdf(Xv.T)

    # Full fit on clean train -> score test
    Xf_all = feat_fn(tr_clean_raw, (0, 1, 2))
    mu_all, sd_all = Xf_all.mean(0), Xf_all.std(0) + 1e-6
    kde_all = gaussian_kde(((Xf_all - mu_all) / sd_all).T, bw_method="scott")
    te_ll = np.zeros((len(te_raw), 6), dtype=np.float64)
    for k, inv_p in enumerate(INV_PERMS):
        Xt = (feat_fn(te_raw, inv_p) - mu_all) / sd_all
        te_ll[:, k] = kde_all.logpdf(Xt.T)

    return oof_ll_clean, oof_ll_syn, te_ll


def summarize_ll(ll_mat):
    """Given (N, 6) log-likelihoods for k=0..5 (k=0 is RGB identity), return:
    best_nonid (1..5), delta_ll = max_{k>=1} ll_k - ll_0, margin_2nd = best_nonid - 2nd_best_nonid."""
    ll0 = ll_mat[:, 0]
    ll_non = ll_mat[:, 1:]
    order = np.argsort(-ll_non, axis=1)
    best_non = order[:, 0] + 1
    best_val = ll_non[np.arange(len(ll_mat)), order[:, 0]]
    second_val = ll_non[np.arange(len(ll_mat)), order[:, 1]]
    delta_ll = best_val - ll0
    margin_2nd = best_val - second_val
    return best_non, delta_ll, margin_2nd


def main():
    tl = pd.read_csv(ROOT / "an2dl-dec4/meta/train_list.csv", dtype={"id": str})
    sample = pd.read_csv(ROOT / "artifacts/next-phase/sample_submission.csv", dtype={"id": str})
    fl_df = pd.read_csv(ROOT / "artifacts/final/rgb_perm/final_D_30_rgb_perm_flagged.csv", dtype={"id": str, "restore_perm": str})
    fl_set = set(fl_df["id"].tolist())
    fl_mask = np.array([tid in fl_set for tid in sample["id"]], dtype=bool)

    clean_mask = (~tl["is_high"].to_numpy(dtype=bool)) if "is_high" in tl.columns else ~tl.duplicated("group").to_numpy()
    if clean_mask.sum() != tl["group"].nunique():
        clean_mask = ~tl.duplicated("group").to_numpy()

    # Load v2 stats cache (RAW un-restored test!)
    v2 = np.load(ROOT / "artifacts/final/rgb_perm/channel_stats_v2_cache.npz")
    tr_v2, te_v2 = v2["tr_stats"], v2["te_stats"]

    # Estimate true test permutation fraction pi from quiet-sky border std argmax (independent of KDE!)
    p_clean_not0 = float((tr_v2[clean_mask, 18:21].argmax(1) != 0).mean())
    p_test_not0 = float((te_v2[:, 18:21].argmax(1) != 0).mean())
    # If fraction pi is uniformly permuted over 5 non-id perms, 4/5 move true R out of ch0 and 1/5 (RBG) keeps it at ch0:
    # p_test_not0 = (1 - pi) * p_clean_not0 + pi * (0.8 * (1 - p_clean_not0) + 0.2 * p_clean_not0)
    #             = p_clean_not0 + 0.8 * pi * (1 - 2 * p_clean_not0)
    pi_est_sky = (p_test_not0 - p_clean_not0) / (0.8 * (1.0 - 2.0 * p_clean_not0))
    print(f"=== TRUE TEST PERMUTED FRACTION ESTIMATE (from quiet-sky z-band signature) ===")
    print(f"  Train clean P(argmax bg_qstd != R) = {p_clean_not0:.4f}")
    print(f"  Test  raw   P(argmax bg_qstd != R) = {p_test_not0:.4f}")
    print(f"  => Estimated true permuted fraction pi = {pi_est_sky:.4f} (~{int(round(pi_est_sky*len(sample)))} / {len(sample)} images)")

    # Run honest 5-fold CV for our existing 6D detector
    oof_c6, oof_s6, te_6 = eval_detector_cv(tr_v2[clean_mask], te_v2, build_6d, "6D")
    _, dll_c6, m2_c6 = summarize_ll(oof_c6)
    best_c6, _, _ = summarize_ll(oof_c6)

    # Flatten synthetic permuted OOF (5 * 3038 = 15,190)
    syn_true_k = np.repeat(np.arange(1, 6), len(oof_c6))
    syn_ll_flat = oof_s6.transpose(1, 0, 2).reshape(-1, 6)
    best_s6, dll_s6, m2_s6 = summarize_ll(syn_ll_flat)

    # Also test: what is the true pi estimated by matching test delta_ll > 5.3669?
    thr0 = 5.3669
    rec0 = float((dll_s6 > thr0).mean())
    exact0 = float(((dll_s6 > thr0) & (best_s6 == syn_true_k)).mean())
    fpr0 = float((dll_c6 > thr0).mean())
    te_best6, te_dll6, te_m2_6 = summarize_ll(te_6)
    te_rate0 = float((te_dll6 > thr0).mean())
    pi_est_dll = (te_rate0 - fpr0) / (rec0 - fpr0)
    print(f"  At current thr={thr0:.4f}: CV recall={rec0:.4f} (exact-perm={exact0:.4f}), CV FPR={fpr0:.4f}, test flagged={int((te_dll6>thr0).sum())} ({te_rate0:.4f})")
    print(f"  => Estimated true permuted fraction pi (from 6D delta_ll) = {pi_est_dll:.4f} (~{int(round(pi_est_dll*len(sample)))} / {len(sample)} images)")
    print(f"  => Estimated MISSED permuted test images = ~{int(round(pi_est_dll * len(sample) * (1 - rec0)))} (with pi={pi_est_dll:.3f}) or ~{int(round((1/3) * len(sample) * (1 - rec0)))} (if pi=1/3)")

    # Load exact measured timings from our v2 unperm run (12 models: 4 ViTs + 8 CNNs, D4 TTA)
    man = json.loads((ROOT / "an2dl-dec4/out/unperm_infer/v2/unperm_manifest.json").read_text())
    total_sec_4804 = sum(r["seconds"] for r in man)
    # Approximate load+sanity overhead ~8s per model (96s total); inference scales linearly with N
    overhead_min = 2.0  # decode + model loading
    per_1000_min = (total_sec_4804 - 96.0) / 60.0 * (1000.0 / 4804.0)
    print(f"\n=== 2A. 6D DETECTOR THRESHOLD SWEEP FOR ADDITIONAL CANDIDATES (NOT in existing 4,804) ===")
    print(f"  Timing basis (4 ViTs + 8 CNNs, D4 TTA, 2x T4): ~{overhead_min:.1f} min overhead + {per_1000_min:.2f} min per 1,000 imgs")
    pi_use = pi_est_dll
    print(f"  {'Thr':>6s} | {'CV_Rec':>6s} | {'CV_Ex':>6s} | {'CV_FPR':>6s} | {'NewTest':>7s} | {'Exp_Prec_New':>12s} | {'Exp_Ex_New':>10s} | {'Exp_TP_New':>10s} | {'Exp_FP_New':>10s} | {'GPU_min':>7s}")
    for thr in [5.3669, 4.0, 3.0, 2.0, 1.0, 0.5, 0.0, -1.0]:
        rec = float((dll_s6 > thr).mean())
        ex = float(((dll_s6 > thr) & (best_s6 == syn_true_k)).mean())
        fpr = float((dll_c6 > thr).mean())
        # Marginal (band between thr and thr0)
        band_rec = float(((dll_s6 > thr) & (dll_s6 <= thr0)).mean())
        band_ex = float(((dll_s6 > thr) & (dll_s6 <= thr0) & (best_s6 == syn_true_k)).mean())
        band_fpr = float(((dll_c6 > thr) & (dll_c6 <= thr0)).mean())
        new_mask = (te_dll6 > thr) & (~fl_mask)
        n_new = int(new_mask.sum())
        tp_exp = pi_use * len(sample) * band_rec
        ex_exp = pi_use * len(sample) * band_ex
        fp_exp = (1.0 - pi_use) * len(sample) * band_fpr
        prec_new = tp_exp / max(tp_exp + fp_exp, 1e-9)
        ex_prec_new = ex_exp / max(tp_exp + fp_exp, 1e-9)
        gpu_min = overhead_min + per_1000_min * (n_new / 1000.0) if n_new > 0 else 0.0
        print(f"  {thr:6.2f} | {rec:6.3f} | {ex:6.3f} | {fpr:6.4f} | {n_new:7d} | {prec_new:11.1%} | {ex_prec_new:9.1%} | {tp_exp:10.0f} | {fp_exp:10.0f} | {gpu_min:7.1f}")

    # Also check: among non-flagged test rows, what if we filter by margin_2nd as well?
    print("\n  Checking band (1.0 < delta_ll <= 5.37) split by margin_2nd:")
    for m_thr in [0.0, 3.0, 5.0, 8.0]:
        band_rec = float(((dll_s6 > 1.0) & (dll_s6 <= thr0) & (m2_s6 >= m_thr)).mean())
        band_ex = float(((dll_s6 > 1.0) & (dll_s6 <= thr0) & (m2_s6 >= m_thr) & (best_s6 == syn_true_k)).mean())
        band_fpr = float(((dll_c6 > 1.0) & (dll_c6 <= thr0) & (m2_c6 >= m_thr)).mean())
        n_new = int(((te_dll6 > 1.0) & (~fl_mask) & (te_m2_6 >= m_thr)).sum())
        tp_exp = pi_use * len(sample) * band_rec
        ex_exp = pi_use * len(sample) * band_ex
        fp_exp = (1.0 - pi_use) * len(sample) * band_fpr
        prec_new = tp_exp / max(tp_exp + fp_exp, 1e-9)
        ex_prec_new = ex_exp / max(tp_exp + fp_exp, 1e-9)
        gpu_min = overhead_min + per_1000_min * (n_new / 1000.0)
        print(f"    dll>1.0 & margin_2nd>={m_thr:3.1f} | NewTest={n_new:4d} | Exp_Prec={prec_new:5.1%} | Exp_Exact={ex_prec_new:5.1%} | TP~{tp_exp:4.0f} FP~{fp_exp:4.0f} | GPU~{gpu_min:4.1f}m")

    # Per-permutation breakdown of missed synthetic rows at thr0
    print("\n  Per-permutation CV recall at current thr=5.37:")
    for p_idx in range(1, 6):
        mask_p = (syn_true_k == p_idx)
        r_p = float((dll_s6[mask_p] > thr0).mean())
        e_p = float(((dll_s6[mask_p] > thr0) & (best_s6[mask_p] == p_idx)).mean())
        print(f"    {PERM_NAMES[p_idx]}: recall={r_p:.3f}, exact={e_p:.3f}, missed={1-r_p:.3f}")

    # === PART 3: TRAIN-SIDE AUDIT (~0.5% clean train flagged as permuted) ===
    print("\n=== 3. TRAIN-SIDE AUDIT: CLEAN TRAIN IMAGES FLAGGED BY OOF 6D DETECTOR (delta_ll > 5.37) ===")
    tl_clean = tl[clean_mask].reset_index(drop=True)
    tr_fl_idx = np.where(dll_c6 > thr0)[0]
    order_fl = tr_fl_idx[np.argsort(-dll_c6[tr_fl_idx])]
    print(f"  Flagged clean train images: {len(order_fl)} / {len(tl_clean)} ({len(order_fl)/len(tl_clean):.2%})")
    tr_fl_rows = []
    for i in order_fl:
        row = tl_clean.iloc[i]
        k = int(best_c6[i])
        qstd = tr_v2[clean_mask][i, 18:21]
        gal = tr_v2[clean_mask][i, 3:6]
        rec = {
            "id": row["id"],
            "label": int(row["label"]),
            "group": int(row["group"]),
            "obs_perm": PERM_NAMES[k],
            "restore_perm": "".join(str(x) for x in INV_PERMS[k]),
            "delta_ll": round(float(dll_c6[i]), 2),
            "margin_2nd": round(float(m2_c6[i]), 2),
            "qstd_max_ch": "RGB"[int(np.argmax(qstd))],
            "gal_max_ch": "RGB"[int(np.argmax(gal))],
            "qstd_rgb": [round(float(x), 4) for x in qstd],
            "gal_rgb": [round(float(x), 4) for x in gal],
        }
        tr_fl_rows.append(rec)
        print(f"    {rec['id']:12s} | y={rec['label']} | perm={rec['obs_perm']} | dll={rec['delta_ll']:6.2f} | m2={rec['margin_2nd']:5.2f} | qstd_max={rec['qstd_max_ch']} {rec['qstd_rgb']} | gal_max={rec['gal_max_ch']} {rec['gal_rgb']}")

    pd.DataFrame(tr_fl_rows).to_csv(OUT_DIR / "train_flagged_permuted.csv", index=False)

    # Save side-by-side contact sheet (Original vs Restored) for visual inspection!
    if len(tr_fl_rows) > 0:
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            znames = set(zf.namelist())
            prefix = "an2dl2627/" if f"an2dl2627/train/{tl['id'].iloc[0]}.png" in znames else ""
            imgs = []
            for rec in tr_fl_rows:
                raw = zf.read(f"{prefix}train/{rec['id']}.png")
                with Image.open(io.BytesIO(raw)) as im:
                    arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
                inv = tuple(int(c) for c in rec["restore_perm"])
                imgs.append((rec, arr, arr[:, :, inv]))

        n_show = len(imgs)
        cols = 4  # 2 pairs per row -> 4 subplots per row (Orig, Restored, Orig, Restored)
        nrows = (n_show + 1) // 2
        fig, axes = plt.subplots(nrows, cols, figsize=(14, 3.2 * nrows), dpi=120)
        if nrows == 1:
            axes = axes[None, :]
        for ax in axes.ravel():
            ax.axis("off")
        for idx_i, (rec, orig, rest) in enumerate(imgs):
            r = idx_i // 2
            c0 = (idx_i % 2) * 2
            axes[r, c0].imshow(orig)
            axes[r, c0].set_title(f"{rec['id']} (y={rec['label']}) ORIG\nperm={rec['obs_perm']} dll={rec['delta_ll']:.1f} qmax={rec['qstd_max_ch']}", fontsize=8)
            axes[r, c0 + 1].imshow(rest)
            axes[r, c0 + 1].set_title(f"RESTORED ({rec['restore_perm']})\nm2={rec['margin_2nd']:.1f}", fontsize=8)
        plt.tight_layout()
        sheet_p = EDA_DIR / "train_flagged_permuted.png"
        fig.savefig(sheet_p, bbox_inches="tight")
        plt.close(fig)
        print(f"\n[SAVED] Contact sheet for visual audit: {sheet_p} ({n_show} flagged clean train images)")


if __name__ == "__main__":
    main()
