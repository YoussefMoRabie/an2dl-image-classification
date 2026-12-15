#!/usr/bin/env python3
"""Full RGB channel permutation detector & validator on clean train (3,038 unique groups)
and test (14,736 images) using BOTH galaxy-pixel color (gal_sub, core_sub) AND quiet-sky
border noise MAD (z-band Red channel has ~25% higher sky noise than G/B).

Validates 6-way permutation recovery on clean train via 5-fold synthetic permutation CV,
reports counts & overlap with hue tails, compares final_D_30 confidence/entropy/disagreement,
saves 3 visual example figures per permutation to eda/, and exports diagnostic CSVs."""
import io
import itertools
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

ROOT = Path(".").resolve()
ZIP_PATH = Path("/Users/yousefrabia/.gemini/antigravity/brain/bf675d63-c014-4766-8d3f-6c54fe9b375c/scratch/an2dl_data/an2dl2627.zip")
EDA_DIR = ROOT / "eda"
EDA_DIR.mkdir(exist_ok=True)
OUT_DIR = ROOT / "artifacts/final/rgb_perm"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Convention:
#   `obs_perm` = PERM_NAMES[k] describes which true channels sit in observed (ch0, ch1, ch2).
#   `inv_p = INV_PERMS[k]` restores true RGB via `img_restored = img_obs[..., inv_p]`.
PERMS = list(itertools.permutations([0, 1, 2]))
PERM_NAMES = ["".join("RGB"[i] for i in p) for p in PERMS]
INV_PERMS = []
for p in PERMS:
    inv = [0, 0, 0]
    for new_i, old_i in enumerate(p):
        inv[old_i] = new_i
    INV_PERMS.append(tuple(inv))


def extract_stats_from_bytes(raw_bytes: bytes):
    from PIL import Image
    with Image.open(io.BytesIO(raw_bytes)) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0

    # Quiet sky border (outer 20px ring) -> median & robust MAD + clipped std (immune to stars)
    border = np.concatenate([
        arr[:20, :, :].reshape(-1, 3),
        arr[-20:, :, :].reshape(-1, 3),
        arr[20:-20, :20, :].reshape(-1, 3),
        arr[20:-20, -20:, :].reshape(-1, 3),
    ], axis=0)
    bg_med = np.median(border, axis=0)
    bg_mad = np.median(np.abs(border - bg_med[None, :]), axis=0)
    # Clipped sky std: keep pixels below 90th percentile of border luminance
    b_lum = border.mean(axis=1)
    quiet = border[b_lum <= np.percentile(b_lum, 90)]
    bg_qstd = quiet.std(axis=0)
    bg_std_scalar = float(bg_qstd.mean())

    # Central galaxy crop (central 50% = 128x128)
    c = arr[64:192, 64:192, :]
    c_sub = np.clip(c - bg_med[None, None, :], 0.0, None)
    lum = c_sub.mean(axis=2)
    thr = max(3.0 * bg_std_scalar, float(np.percentile(lum, 90)))
    mask_gal = lum >= thr
    if mask_gal.sum() < 20:
        mask_gal = lum >= np.percentile(lum, 90)
    gal_raw = c[mask_gal].mean(axis=0)
    gal_sub = c_sub[mask_gal].mean(axis=0)

    # Bright galaxy core (top 3% brightest in central 96x96)
    core = arr[80:176, 80:176, :]
    core_sub = np.clip(core - bg_med[None, None, :], 0.0, None)
    core_lum = core_sub.mean(axis=2)
    mask_core = core_lum >= np.percentile(core_lum, 97)
    core_raw = core[mask_core].mean(axis=0)
    core_sub_m = core_sub[mask_core].mean(axis=0)

    return np.concatenate([gal_raw, gal_sub, core_raw, core_sub_m, bg_med, bg_mad, bg_qstd])


def extract_all(zip_path: Path, member_names: list[str]) -> np.ndarray:
    with zipfile.ZipFile(zip_path, "r") as zf:
        blobs = [zf.read(name) for name in member_names]
    with ThreadPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(extract_stats_from_bytes, blobs, chunksize=64))
    return np.asarray(rows, dtype=np.float64)


def log_ratios(rgb: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    r = np.clip(rgb[:, 0], eps, None)
    g = np.clip(rgb[:, 1], eps, None)
    b = np.clip(rgb[:, 2], eps, None)
    return np.stack([np.log(r / g), np.log(b / g)], axis=1)


def build_features(stats: np.ndarray, perm_idx=(0, 1, 2)) -> np.ndarray:
    """6D gain-invariant feature vector after applying perm_idx:
    [gal_log(R/G), gal_log(B/G), core_log(R/G), core_log(B/G), qstd_log(R/G), qstd_log(B/G)].
    """
    p = list(perm_idx)
    gal_sub = stats[:, 3:6][:, p]
    core_sub = stats[:, 9:12][:, p]
    bg_qstd = stats[:, 18:21][:, p]
    return np.hstack([log_ratios(gal_sub), log_ratios(core_sub), log_ratios(bg_qstd, eps=1e-4)])


def order_code(rgb: np.ndarray) -> np.ndarray:
    names = np.array(["R", "G", "B"])
    idx = np.argsort(-rgb, axis=1)
    return np.array([f"{names[r[0]]}>{names[r[1]]}>{names[r[2]]}" for r in idx])


def main():
    assert ZIP_PATH.is_file(), f"Missing {ZIP_PATH}"
    tl = pd.read_csv(ROOT / "an2dl-dec4/meta/train_list.csv", dtype={"id": str})
    sample = pd.read_csv(ROOT / "artifacts/next-phase/sample_submission.csv", dtype={"id": str})
    te_sh = pd.read_csv(ROOT / "artifacts/next-phase/test_shift_cleaned.csv", dtype={"id": str})
    assert (te_sh["id"].to_numpy() == sample["id"].to_numpy()).all()

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        znames = set(zf.namelist())
    prefix = "an2dl2627/" if f"an2dl2627/train/{tl['id'].iloc[0]}.png" in znames else ""
    tr_members = [f"{prefix}train/{i}.png" for i in tl["id"]]
    te_members = [f"{prefix}test/{i}.png" for i in sample["id"]]

    stats_cache = OUT_DIR / "channel_stats_v2_cache.npz"
    if stats_cache.exists():
        d = np.load(stats_cache)
        tr_stats, te_stats = d["tr_stats"], d["te_stats"]
        print(f"Loaded cached v2 channel stats: train={tr_stats.shape}, test={te_stats.shape}")
    else:
        print(f"Extracting RGB galaxy+sky stats from {ZIP_PATH.name} ({len(tr_members)} train + {len(te_members)} test)...")
        tr_stats = extract_all(ZIP_PATH, tr_members)
        te_stats = extract_all(ZIP_PATH, te_members)
        np.savez_compressed(stats_cache, tr_stats=tr_stats, te_stats=te_stats)
        print(f"Saved stats cache: {stats_cache}")

    clean_mask = (~tl["is_high"].to_numpy(dtype=bool)) if "is_high" in tl.columns else ~tl.duplicated("group").to_numpy()
    if clean_mask.sum() != tl["group"].nunique():
        clean_mask = ~tl.duplicated("group").to_numpy()
    tr_clean = tr_stats[clean_mask]

    # 1. Channel-order stats (galaxy pixels + quiet sky std)
    print("\n=== 1. CHANNEL ORDER ON GALAXY PIXELS (bg-subtracted) ===")
    tr_ord = pd.Series(order_code(tr_clean[:, 3:6])).value_counts()
    te_ord = pd.Series(order_code(te_stats[:, 3:6])).value_counts()
    print(f"{'Order':8s} | {'Train clean':>12s} | {'Train %':>8s} | {'Test cnt':>10s} | {'Test %':>8s} | {'Excess Test':>11s}")
    for o in ["R>G>B", "G>R>B", "R>B>G", "G>B>R", "B>R>G", "B>G>R"]:
        tc, ec = int(tr_ord.get(o, 0)), int(te_ord.get(o, 0))
        tp, ep = tc / len(tr_clean), ec / len(te_stats)
        print(f"{o:8s} | {tc:12d} | {tp*100:7.2f}% | {ec:10d} | {ep*100:7.2f}% | {(ep-tp)*100:+10.2f}%")

    print("\n=== 1b. QUIET-SKY BORDER NOISE STD ARGMAX CHANNEL (z-band Red signature) ===")
    tr_r_ch = np.bincount(tr_clean[:, 18:21].argmax(1), minlength=3)
    te_r_ch = np.bincount(te_stats[:, 18:21].argmax(1), minlength=3)
    print(f"  Train clean max-std channel (ch0, ch1, ch2): {tr_r_ch.tolist()} ({(tr_r_ch/len(tr_clean)*100).round(2).tolist()}%)")
    print(f"  Test        max-std channel (ch0, ch1, ch2): {te_r_ch.tolist()} ({(te_r_ch/len(te_stats)*100).round(2).tolist()}%)")

    # 2. Honest 5-fold synthetic permutation CV on clean train (zero LB!) using 6D KDE
    # Note: we standardize the 6D features using clean train mean/std so KDE bandwidth is balanced
    rng = np.random.RandomState(42)
    n_tr = len(tr_clean)
    fold_ids = np.arange(n_tr) % 5
    rng.shuffle(fold_ids)

    oof_ll_id = np.zeros((n_tr, 6), dtype=np.float64)
    oof_ll_syn = np.zeros((n_tr, 5, 6), dtype=np.float64)  # for each of the 5 non-id perms applied synthetically
    for f in range(5):
        fit_s = tr_clean[fold_ids != f]
        val_s = tr_clean[fold_ids == f]
        X_fit = build_features(fit_s, (0, 1, 2))
        mu, sd = X_fit.mean(0), X_fit.std(0) + 1e-6
        kde = gaussian_kde(((X_fit - mu) / sd).T, bw_method="scott")
        # Evaluate on unpermuted val_s (true RGB)
        for k, inv_p in enumerate(INV_PERMS):
            Xv = (build_features(val_s, inv_p) - mu) / sd
            oof_ll_id[fold_ids == f, k] = np.log(np.clip(kde(Xv.T), 1e-300, None))
        # Evaluate on synthetically permuted val_s for each non-id perm j=1..5
        for j in range(1, 6):
            fwd_p = list(PERMS[j])
            val_perm = val_s.copy()
            for sl in (slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12), slice(12, 15), slice(15, 18), slice(18, 21)):
                val_perm[:, sl] = val_s[:, sl][:, fwd_p]
            for k, inv_p in enumerate(INV_PERMS):
                Xv = (build_features(val_perm, inv_p) - mu) / sd
                oof_ll_syn[fold_ids == f, j - 1, k] = np.log(np.clip(kde(Xv.T), 1e-300, None))

    oof_delta_id = oof_ll_id[:, 1:].max(1) - oof_ll_id[:, 0]
    print("\n=== 2. 5-FOLD SYNTHETIC PERMUTATION CV ON CLEAN TRAIN (6D gal+core+sky KDE) ===")
    for fpr_target in (0.002, 0.005, 0.01, 0.02):
        thr = float(np.quantile(oof_delta_id, 1.0 - fpr_target))
        fp = (oof_delta_id > thr).mean()
        # Exact recovery accuracy on synthetically permuted train images (must pick EXACT true perm j AND delta > thr)
        rec_per = []
        wrong_perm = []
        for j in range(1, 6):
            ll_j = oof_ll_syn[:, j - 1, :]
            best_k = 1 + np.argmax(ll_j[:, 1:], axis=1)
            delta_j = ll_j[np.arange(n_tr), best_k] - ll_j[:, 0]
            flag_j = delta_j > thr
            rec_per.append((flag_j & (best_k == j)).mean())
            wrong_perm.append((flag_j & (best_k != j)).mean())
        print(
            f"  FPR={fp*100:4.2f}% (thr={thr:5.2f}): exact perm recall={np.mean(rec_per)*100:5.2f}% "
            f"[RBG={rec_per[0]*100:.1f}%, GRB={rec_per[1]*100:.1f}%, GBR={rec_per[2]*100:.1f}%, BRG={rec_per[3]*100:.1f}%, BGR={rec_per[4]*100:.1f}%] "
            f"| wrong-perm rate={np.mean(wrong_perm)*100:4.2f}%"
        )

    # Fit full clean-train 6D KDE and score test!
    X_tr_all = build_features(tr_clean, (0, 1, 2))
    mu_all, sd_all = X_tr_all.mean(0), X_tr_all.std(0) + 1e-6
    kde_all = gaussian_kde(((X_tr_all - mu_all) / sd_all).T, bw_method="scott")

    te_ll = np.zeros((len(te_stats), 6), dtype=np.float64)
    for k, inv_p in enumerate(INV_PERMS):
        Xt = (build_features(te_stats, inv_p) - mu_all) / sd_all
        te_ll[:, k] = np.log(np.clip(kde_all(Xt.T), 1e-300, None))

    te_best_nonid = 1 + np.argmax(te_ll[:, 1:], axis=1)
    te_delta = te_ll[np.arange(len(te_ll)), te_best_nonid] - te_ll[:, 0]
    sorted_nonid = np.sort(te_ll[:, 1:], axis=1)
    te_margin = sorted_nonid[:, -1] - sorted_nonid[:, -2]

    # Calibrate at OOF FPR = 0.5% (ultra-high precision ~99.5%, ~95%+ recall, wrong-perm < 1%!)
    thr_05 = float(np.quantile(oof_delta_id, 0.995))
    flagged = te_delta > thr_05
    # Also check strict-margin count (margin to 2nd best perm > 1.0)
    flagged_strict = flagged & (te_margin > 1.0)

    center = -37.60608684407276
    te_rel_hue = (te_sh["hue_angle"].to_numpy() - center + 180.0) % 360.0 - 180.0
    tail_120_140 = (te_rel_hue >= 120.0) & (te_rel_hue < 140.0)
    tail_70_80 = (te_rel_hue >= 70.0) & (te_rel_hue < 80.0)
    hue_out = te_sh["hue_outside"].to_numpy(dtype=bool)

    print(f"\n=== 3. TEST PER-PERMUTATION COUNTS AT OOF FPR=0.5% (thr={thr_05:.2f}) ===")
    print(f"Total flagged test images: {flagged.sum()} / {len(sample)} ({flagged.mean():.2%}) | strict(margin>1): {flagged_strict.sum()} ({flagged_strict.mean():.2%})")
    print(f"{'ObsPerm':8s} | {'RestoreIdx':10s} | {'Count':>6s} | {'%Test':>6s} | {'+120..140':>9s} | {'+70..80':>7s} | {'hue_out':>7s} | {'med dLL':>8s} | {'med marg':>8s}")
    perm_summary = {}
    for k in range(1, 6):
        m = flagged & (te_best_nonid == k)
        cnt = int(m.sum())
        c120 = int((m & tail_120_140).sum())
        c70 = int((m & tail_70_80).sum())
        cout = int((m & hue_out).sum())
        med_d = float(np.median(te_delta[m])) if cnt else 0.0
        med_mg = float(np.median(te_margin[m])) if cnt else 0.0
        print(f"{PERM_NAMES[k]:8s} | {str(INV_PERMS[k]):10s} | {cnt:6d} | {cnt/len(sample)*100:5.2f}% | {c120:9d} | {c70:7d} | {cout:7d} | {med_d:8.2f} | {med_mg:8.2f}")
        perm_summary[PERM_NAMES[k]] = {
            "restore_perm": list(INV_PERMS[k]),
            "count": cnt,
            "in_tail_120_140": c120,
            "in_tail_70_80": c70,
            "in_hue_outside": cout,
            "median_delta_ll": round(med_d, 2),
            "median_margin_2nd": round(med_mg, 2),
        }

    print(f"Hue tail coverage:")
    print(f"  +120..+140 deg ({tail_120_140.sum()} imgs): {(flagged & tail_120_140).sum()} flagged ({(flagged & tail_120_140).sum()/max(1,tail_120_140.sum()):.1%})")
    print(f"  +70..+80 deg   ({tail_70_80.sum()} imgs): {(flagged & tail_70_80).sum()} flagged ({(flagged & tail_70_80).sum()/max(1,tail_70_80.sum()):.1%})")
    print(f"  hue_outside    ({hue_out.sum()} imgs): {(flagged & hue_out).sum()} flagged ({(flagged & hue_out).sum()/max(1,hue_out.sum()):.1%})")

    # 4. final_D_30 confidence, entropy & 3-family disagreement on flagged vs rest
    def norm(p):
        p = np.clip(p.astype(np.float64), 1e-12, None)
        return p / p.sum(axis=1, keepdims=True)
    def load_p(rel): return norm(np.load(ROOT / rel, allow_pickle=False))
    def unsh(rel): return norm(np.sqrt(np.clip(np.load(ROOT / rel, allow_pickle=False).astype(np.float64), 0, None)))

    r8 = unsh("an2dl-dec4/out/r9_meta/pseudo_r8.npy")
    r9 = unsh("an2dl-dec4/out/r9_meta/pseudo_r9.npy")
    s01 = 0.5*(load_p("an2dl-dec4/out/r7c0/an2dl-r7-cnxs-s01/v1/an2dl-r7-cnxs-s01/test_fold0.npy")+load_p("an2dl-dec4/out/r7c0/an2dl-r7-cnxs-s01/v1/an2dl-r7-cnxs-s01/test_fold1.npy"))
    s23 = 0.5*(load_p("an2dl-dec4/out/r7c0/an2dl-r7c0-cnxs-s23/v1/an2dl-r7c0-cnxs-s23/test_fold2.npy")+load_p("an2dl-dec4/out/r7c0/an2dl-r7c0-cnxs-s23/v1/an2dl-r7c0-cnxs-s23/test_fold3.npy"))
    eff = 0.25*(load_p("an2dl-dec4/out/crop-students/an2dl-r8-effv2m-crop/v1/an2dl-r8-effv2m-crop/test_fold0.npy")+load_p("an2dl-dec4/out/crop-students/an2dl-r8-effv2m-crop/v1/an2dl-r8-effv2m-crop/test_fold1.npy")+load_p("an2dl-dec4/out/crop-students/an2dl-r8-effv2m-crop-s23/v1/an2dl-r8-effv2m-crop-s23/test_fold2.npy")+load_p("an2dl-dec4/out/crop-students/an2dl-r8-effv2m-crop-s23/v1/an2dl-r8-effv2m-crop-s23/test_fold3.npy"))
    bal = 0.5*(load_p("an2dl-dec4/out/crop-students/an2dl-r8-cnxs-crop-balanced/v1/an2dl-r8-cnxs-crop-balanced/test_fold0.npy")+load_p("an2dl-dec4/out/crop-students/an2dl-r8-cnxs-crop-balanced/v1/an2dl-r8-cnxs-crop-balanced/test_fold1.npy"))
    mega = norm(0.35*r8 + 0.35*r9 + 0.15*eff + 0.10*(0.5*(s01+s23)) + 0.05*bal)
    eva = 0.5*(load_p("an2dl-dec4/out/big-vits/an2dl-big-eva02b-crop75/v2/an2dl-big-eva02b-crop75/test_seed42.npy")+load_p("an2dl-dec4/out/big-vits/an2dl-big-eva02b-full-s44/v1/an2dl-big-eva02b-full-s44/test_seed44.npy"))
    dino = load_p("an2dl-dec4/out/big-vits/an2dl-big-dinov2l-crop75/v1/an2dl-big-dinov2l-crop75/test_seed42.npy")
    p30 = 0.40*mega + 0.30*eva + 0.30*dino
    d30_csv = pd.read_csv(ROOT / "an2dl-dec4/subs/final_D_30.csv", dtype={"id": str})

    maxp = p30.max(1)
    ent = -(p30 * np.log(p30)).sum(1)
    dis_any = ~((mega.argmax(1) == eva.argmax(1)) & (eva.argmax(1) == dino.argmax(1)))
    dis_mv = (mega.argmax(1) != (0.5*eva + 0.5*dino).argmax(1))

    print("\n=== 4. final_D_30 CONFIDENCE, ENTROPY & DISAGREEMENT (FLAGGED vs REST) ===")
    for name, m in [
        ("Normal (unflagged)", ~flagged),
        ("ALL Flagged (permuted)", flagged),
        *[(f"  Perm {PERM_NAMES[k]}", flagged & (te_best_nonid == k)) for k in range(1, 6)],
    ]:
        if m.sum() == 0:
            continue
        print(
            f"  {name:24s} (n={m.sum():5d}) | max_p={maxp[m].mean():.4f} | H={ent[m].mean():.4f} "
            f"| 3fam_dis={dis_any[m].mean()*100:5.2f}% | mega_vs_vit={dis_mv[m].mean()*100:5.2f}% "
            f"| c0={(d30_csv['label'].to_numpy()[m]==0).mean()*100:5.2f}%"
        )

    # 5. Save 3 example figures per permutation to eda/ (using improved 6D detector!)
    from PIL import Image
    print("\n=== 5. SAVING 3 EXAMPLE FIGURES PER PERMUTATION TO eda/ ===")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for k in range(1, 6):
            pname = PERM_NAMES[k]
            inv_p = INV_PERMS[k]
            idx_k = np.where(flagged & (te_best_nonid == k) & (te_margin > 2.0))[0]
            if len(idx_k) < 3:
                idx_k = np.where(flagged & (te_best_nonid == k))[0]
            order = idx_k[np.argsort(-te_delta[idx_k])]
            picks = [order[min(len(order)-1, int(q * len(order)))] for q in (0.05, 0.25, 0.50)]
            seen = []
            for p_i in picks:
                if p_i not in seen:
                    seen.append(p_i)
            for p_i in order:
                if len(seen) >= min(3, len(order)):
                    break
                if p_i not in seen:
                    seen.append(p_i)
            for ex_num, row_i in enumerate(seen, 1):
                tid = sample["id"].iloc[row_i]
                raw = zf.read(te_members[row_i])
                with Image.open(io.BytesIO(raw)) as im:
                    img = np.asarray(im.convert("RGB"))
                img_fix = img[:, :, list(inv_p)]
                fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.9))
                g_o = te_stats[row_i, 3:6]
                g_f = g_o[list(inv_p)]
                s_o = te_stats[row_i, 18:21]
                axes[0].imshow(img)
                axes[0].set_title(
                    f"Original {tid} (obs={pname})\n"
                    f"gal=({g_o[0]:.2f},{g_o[1]:.2f},{g_o[2]:.2f}) sky_sd=({s_o[0]:.3f},{s_o[1]:.3f},{s_o[2]:.3f})"
                )
                axes[0].axis("off")
                axes[1].imshow(img_fix)
                axes[1].set_title(
                    f"Un-permuted x[...,{list(inv_p)}]\n"
                    f"gal=({g_f[0]:.2f},{g_f[1]:.2f},{g_f[2]:.2f}) | dLL={te_delta[row_i]:.1f}, marg={te_margin[row_i]:.1f}"
                )
                axes[1].axis("off")
                fig.suptitle(
                    f"Perm {pname} Example {ex_num} | rel_hue={te_rel_hue[row_i]:+.0f}° | "
                    f"final_D_30 pred={d30_csv['label'].iloc[row_i]} (p={maxp[row_i]:.2f}, H={ent[row_i]:.2f})",
                    fontsize=9.5,
                )
                fig.tight_layout()
                fig.savefig(EDA_DIR / f"rgb_perm_{pname}_ex{ex_num}.png", dpi=120)
                plt.close(fig)
            print(f"  Saved {len(seen)} figures for {pname}: eda/rgb_perm_{pname}_ex1..{len(seen)}.png")

    # Summary chromaticity scatter plot (Train vs Test original vs Test un-permuted)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    tr_xy = X_tr_all[:, :2]
    te_xy = log_ratios(te_stats[:, 3:6])
    te_xy_fix = te_xy.copy()
    for row_i in np.where(flagged)[0]:
        inv_p = INV_PERMS[te_best_nonid[row_i]]
        te_xy_fix[row_i] = log_ratios(te_stats[row_i:row_i+1, 3:6][:, list(inv_p)])[0]
    axes[0].scatter(tr_xy[:, 0], tr_xy[:, 1], s=3, alpha=0.35, c="tab:blue")
    axes[0].set_title(f"Clean Train (n={len(tr_xy)})")
    axes[1].scatter(te_xy[~flagged, 0], te_xy[~flagged, 1], s=2, alpha=0.15, c="gray", label="normal")
    colors = ["tab:red", "tab:orange", "tab:green", "tab:purple", "tab:cyan"]
    for k in range(1, 6):
        m = flagged & (te_best_nonid == k)
        if m.sum():
            axes[1].scatter(te_xy[m, 0], te_xy[m, 1], s=4, alpha=0.5, c=colors[k-1], label=f"{PERM_NAMES[k]} ({m.sum()})")
    axes[1].set_title(f"Test Original (6D flagged={flagged.sum()})")
    axes[1].legend(fontsize=7, loc="best")
    axes[2].scatter(te_xy_fix[~flagged, 0], te_xy_fix[~flagged, 1], s=2, alpha=0.15, c="gray")
    axes[2].scatter(te_xy_fix[flagged, 0], te_xy_fix[flagged, 1], s=4, alpha=0.4, c="tab:green", label="un-permuted")
    axes[2].set_title("Test After Un-Permuting Flagged")
    axes[2].legend(fontsize=7, loc="best")
    for ax in axes:
        ax.set_xlabel("log(dR / dG)")
        ax.set_ylabel("log(dB / dG)")
        ax.set_xlim(-2.5, 2.5)
        ax.set_ylim(-2.5, 2.5)
        ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(EDA_DIR / "rgb_perm_chromaticity.png", dpi=140)
    plt.close(fig)

    # 6. Export diagnostic CSV (all flagged IDs + permutation + final_D_30 label unchanged)
    diag = pd.DataFrame({
        "id": sample["id"],
        "label": d30_csv["label"].astype(int),
        "flagged_permuted": flagged,
        "obs_perm": [PERM_NAMES[te_best_nonid[i]] if flagged[i] else "RGB" for i in range(len(sample))],
        "restore_perm": ["".join(str(x) for x in INV_PERMS[te_best_nonid[i]]) if flagged[i] else "012" for i in range(len(sample))],
        "delta_ll": np.round(te_delta, 3),
        "margin_2nd": np.round(te_margin, 3),
        "rel_hue_deg": np.round(te_rel_hue, 2),
        "hue_outside": hue_out,
        "final_D_30_maxp": np.round(maxp, 4),
        "final_D_30_entropy": np.round(ent, 4),
        "three_fam_disagree": dis_any,
    })
    diag_flagged = diag[diag["flagged_permuted"]].reset_index(drop=True)
    diag_flagged.to_csv(OUT_DIR / "final_D_30_rgb_perm_flagged.csv", index=False)
    diag.to_csv(OUT_DIR / "final_D_30_rgb_perm_all.csv", index=False)
    # Also export a clean ID+label diagnostic CSV in an2dl-dec4/subs/ with final_D_30 labels unchanged
    sub_diag_path = ROOT / "an2dl-dec4/subs/final_D_30_rgb_perm_diag.csv"
    diag_flagged[["id", "label", "obs_perm", "restore_perm", "delta_ll", "margin_2nd"]].to_csv(sub_diag_path, index=False)
    (OUT_DIR / "summary.json").write_text(json.dumps({
        "train_clean_groups": int(len(tr_clean)),
        "test_rows": int(len(sample)),
        "thr_oof_fpr_0p5": round(thr_05, 4),
        "test_flagged_count": int(flagged.sum()),
        "test_flagged_share": round(float(flagged.mean()), 5),
        "per_permutation": perm_summary,
    }, indent=2) + "\n")
    print(f"\nExported diagnostic CSV: {sub_diag_path} ({len(diag_flagged)} flagged rows, final_D_30 labels unchanged)")


if __name__ == "__main__":
    main()
