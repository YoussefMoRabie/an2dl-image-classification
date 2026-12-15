#!/usr/bin/env python3
"""Test full-image quiet-sky lap_var (excluding bright galaxy pixels: lum <= p75 / p85)
vs full-image lap_var and border-only lap_var on honest 5-fold synthetic CV."""
import io
import itertools
import json
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import gaussian_kde

ROOT = Path(".").resolve()
ZIP_PATH = Path("/Users/yousefrabia/.gemini/antigravity/brain/bf675d63-c014-4766-8d3f-6c54fe9b375c/scratch/an2dl_data/an2dl2627.zip")
FOR_DIR = ROOT / "artifacts/final/forensic"
RGB_DIR = ROOT / "artifacts/final/rgb_perm"

PERMS = list(itertools.permutations([0, 1, 2]))
PERM_NAMES = ["".join("RGB"[i] for i in p) for p in PERMS]
INV_PERMS = [tuple(p.index(i) for i in range(3)) for p in PERMS]
INV_TO_K = {inv: k for k, inv in enumerate(INV_PERMS)}


def _qsky_lap_one(raw_bytes: bytes):
    with Image.open(io.BytesIO(raw_bytes)) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    lap = (-4.0 * arr[1:-1, 1:-1, :] + arr[:-2, 1:-1, :] + arr[2:, 1:-1, :]
           + arr[1:-1, :-2, :] + arr[1:-1, 2:, :])  # (254, 254, 3)
    lum = arr[1:-1, 1:-1, :].mean(axis=2)
    q75 = lum <= np.percentile(lum, 75)
    q85 = lum <= np.percentile(lum, 85)
    # Also outer-box mask: everything outside central 96x96 core
    outer = np.ones((254, 254), dtype=bool)
    outer[79:175, 79:175] = False
    oq85 = outer & (lum <= np.percentile(lum[outer], 85))
    return np.concatenate([
        lap.var(axis=(0, 1)),
        lap[q85].var(axis=0),
        lap[q75].var(axis=0),
        lap[oq85].var(axis=0),
    ])


def log_ratios(rgb: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    r = np.clip(rgb[:, 0], eps, None)
    g = np.clip(rgb[:, 1], eps, None)
    b = np.clip(rgb[:, 2], eps, None)
    return np.stack([np.log(r / g), np.log(b / g)], axis=1)


def main():
    tl = pd.read_csv(ROOT / "an2dl-dec4/meta/train_list.csv", dtype={"id": str})
    sample = pd.read_csv(ROOT / "artifacts/next-phase/sample_submission.csv", dtype={"id": str})
    clean_mask = ~tl.duplicated("group").to_numpy()
    if "is_high" in tl.columns and (~tl["is_high"].to_numpy(dtype=bool)).sum() == tl["group"].nunique():
        clean_mask = ~tl["is_high"].to_numpy(dtype=bool)

    cache_p = FOR_DIR / "qsky_lap_raw_cache.npz"
    if cache_p.exists():
        d = np.load(cache_p)
        tr_q, te_q = d["tr_q"], d["te_q"]
    else:
        t0 = time.time()
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            znames = set(zf.namelist())
            prefix = "an2dl2627/" if f"an2dl2627/train/{tl['id'].iloc[0]}.png" in znames else ""
            tr_blobs = [zf.read(f"{prefix}train/{i}.png") for i in tl.loc[clean_mask, "id"]]
            te_blobs = [zf.read(f"{prefix}test/{i}.png") for i in sample["id"]]
        with ProcessPoolExecutor(max_workers=10) as ex:
            tr_q = np.asarray(list(ex.map(_qsky_lap_one, tr_blobs, chunksize=64)), dtype=np.float64)
            te_q = np.asarray(list(ex.map(_qsky_lap_one, te_blobs, chunksize=64)), dtype=np.float64)
        np.savez_compressed(cache_p, tr_q=tr_q, te_q=te_q)
        print(f"Extracted qsky_lap in {time.time()-t0:.1f}s")

    v2 = np.load(RGB_DIR / "channel_stats_v2_cache.npz")
    tr_v2_c, te_v2 = v2["tr_stats"][clean_mask], v2["te_stats"]
    fl_df = pd.read_csv(RGB_DIR / "final_D_30_rgb_perm_flagged.csv", dtype={"id": str, "restore_perm": str})
    fl_map = {r["id"]: tuple(int(c) for c in str(r["restore_perm"]).strip()) for _, r in fl_df.iterrows()}
    fl_mask = np.array([tid in fl_map for tid in sample["id"]], dtype=bool)
    old_k = np.array([INV_TO_K[fl_map[tid]] if tid in fl_map else 0 for tid in sample["id"]])

    rng = np.random.RandomState(42)
    n_tr = len(tr_v2_c)
    folds = np.arange(n_tr) % 5
    rng.shuffle(folds)

    best = None
    for label, sl in [
        ("8D_full_lap", slice(0, 3)),
        ("8D_qsky85_lap", slice(3, 6)),
        ("8D_qsky75_lap", slice(6, 9)),
        ("8D_outer_q85_lap", slice(9, 12)),
    ]:
        tr_p = np.hstack([tr_v2_c[:, 3:6], tr_v2_c[:, 9:12], tr_v2_c[:, 18:21], tr_q[:, sl]])
        te_p = np.hstack([te_v2[:, 3:6], te_v2[:, 9:12], te_v2[:, 18:21], te_q[:, sl]])

        def f8(pack, perm):
            p = list(perm)
            return np.hstack([log_ratios(pack[:, s][:, p]) for s in [slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12)]])

        oof_c, oof_s = np.zeros((n_tr, 6)), np.zeros((n_tr, 5, 6))
        for f in range(5):
            Xfi = f8(tr_p[folds != f], (0, 1, 2))
            mui, sdi = Xfi.mean(0), Xfi.std(0) + 1e-6
            kdei = gaussian_kde(((Xfi - mui) / sdi).T, bw_method="scott")
            va = tr_p[folds == f]
            for k, inv_p in enumerate(INV_PERMS):
                oof_c[folds == f, k] = kdei.logpdf(((f8(va, inv_p) - mui) / sdi).T)
            for p_idx in range(1, 6):
                p_obs = PERMS[p_idx]
                for k, inv_p in enumerate(INV_PERMS):
                    comp = tuple(p_obs[j] for j in inv_p)
                    oof_s[folds == f, p_idx - 1, k] = kdei.logpdf(((f8(va, comp) - mui) / sdi).T)

        dll_c = oof_c[:, 1:].max(1) - oof_c[:, 0]
        syn = oof_s.transpose(1, 0, 2).reshape(-1, 6)
        true_k = np.repeat(np.arange(1, 6), n_tr)
        best_s = syn[:, 1:].argmax(1) + 1
        dll_s = syn[:, 1:].max(1) - syn[:, 0]

        Xf = f8(tr_p, (0, 1, 2))
        mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
        kde = gaussian_kde(((Xf - mu) / sd).T, bw_method="scott")
        te_ll = np.zeros((len(te_p), 6))
        for k, inv_p in enumerate(INV_PERMS):
            te_ll[:, k] = kde.logpdf(((f8(te_p, inv_p) - mu) / sd).T)
        ord_non = np.argsort(-te_ll[:, 1:], axis=1)
        te_best = ord_non[:, 0] + 1
        te_dll = te_ll[np.arange(len(te_p)), te_best] - te_ll[:, 0]
        te_m2 = te_ll[np.arange(len(te_p)), te_best] - te_ll[np.arange(len(te_p)), ord_non[:, 1] + 1]

        thr = float(np.quantile(dll_c, 0.995))
        rec = float((dll_s > thr).mean())
        ex = float(((dll_s > thr) & (best_s == true_k)).mean())
        fl8 = te_dll > thr
        n_new = int((fl8 & (~fl_mask)).sum())
        n_rep = int((fl8 & fl_mask & (te_best != old_k)).sum())
        n_drp = int(((~fl8) & fl_mask).sum())
        pc = {PERM_NAMES[k]: int((fl8 & (te_best == k)).sum()) for k in range(1, 6)}
        idx_10445 = int(np.where(sample["id"].to_numpy() == "test_10445")[0][0])
        print(
            f"{label:18s} @ FPR=0.5% (thr={thr:5.2f}) | Rec={rec:.4f} Ex={ex:.4f} | "
            f"Tot={fl8.sum():4d} NEW={n_new:3d} RePerm={n_rep:3d} Drop={n_drp:2d} | "
            f"test_10445={PERM_NAMES[te_best[idx_10445]]} (dll={te_dll[idx_10445]:.1f}, fl={bool(fl8[idx_10445])}) | {pc}"
        )
        # Prefer quiet-sky masked variants (excluding galaxy core) when >= 98% recall
        if label != "8D_full_lap" and (best is None or ex > best["ex"]):
            best = {
                "label": label, "thr": thr, "rec": rec, "ex": ex,
                "fl8": fl8, "te_best": te_best, "te_dll": te_dll, "te_m2": te_m2, "pc": pc,
            }

    bv = best
    print(f"\n>>> SELECTED WINNER (galaxy-masked sky lap_var): {bv['label']} (CV Rec={bv['rec']:.4f}, Exact={bv['ex']:.4f} @ FPR=0.5%, thr={bv['thr']:.4f})")
    assert bv["rec"] >= 0.98, f"CV recall {bv['rec']:.4f} < 0.98!"

    fl8, te_best, te_dll, te_m2 = bv["fl8"], bv["te_best"], bv["te_dll"], bv["te_m2"]
    rows_all = []
    for i, tid in enumerate(sample["id"]):
        k = int(te_best[i]) if fl8[i] else 0
        inv = INV_PERMS[k]
        old_fl = bool(fl_mask[i])
        old_ki = int(old_k[i])
        if fl8[i] and not old_fl:
            status = "NEW"
        elif fl8[i] and old_fl and k != old_ki:
            status = "REPERM"
        elif (not fl8[i]) and old_fl:
            status = "REVERT_FP"
        elif fl8[i] and old_fl:
            status = "KEEP_6D"
        else:
            status = "CLEAN"
        rows_all.append({
            "id": tid,
            "flagged_8d": bool(fl8[i]),
            "status": status,
            "obs_perm": PERM_NAMES[k],
            "restore_perm": "".join(str(x) for x in inv),
            "p0": inv[0], "p1": inv[1], "p2": inv[2],
            "old_6d_perm": PERM_NAMES[old_ki],
            "delta_ll": round(float(te_dll[i]), 4),
            "margin_2nd": round(float(te_m2[i]), 4),
        })
    df_all = pd.DataFrame(rows_all)
    df_all.to_csv(RGB_DIR / "rgb_perm_8d_all.csv", index=False)
    df_fl = df_all[df_all["flagged_8d"]].reset_index(drop=True)
    df_fl.to_csv(RGB_DIR / "rgb_perm_8d_flagged.csv", index=False)
    df_delta = df_all[df_all["status"].isin(["NEW", "REPERM"])].reset_index(drop=True)
    df_delta.to_csv(RGB_DIR / "rgb_perm_8d_delta.csv", index=False)
    df_rev = df_all[df_all["status"] == "REVERT_FP"].reset_index(drop=True)
    df_rev.to_csv(RGB_DIR / "rgb_perm_8d_reverted.csv", index=False)

    summary = {
        "variant": bv["label"],
        "thr_fpr_0p5": round(bv["thr"], 4),
        "cv_recall": round(bv["rec"], 4),
        "cv_exact_perm": round(bv["ex"], 4),
        "status_counts": df_all["status"].value_counts().to_dict(),
        "total_flagged_8d": int(len(df_fl)),
        "delta_need_infer": int(len(df_delta)),
        "reverted_6d_fp": int(len(df_rev)),
        "per_permutation_8d": bv["pc"],
    }
    (RGB_DIR / "summary_8d.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Status breakdown:", summary["status_counts"])
    print(f"Saved rgb_perm_8d_delta.csv ({len(df_delta)} rows) & rgb_perm_8d_reverted.csv ({len(df_rev)} rows)")


if __name__ == "__main__":
    main()
