#!/usr/bin/env python3
"""Step 1 — Honest OOF check of G4_bright sky-pedestal subtraction (and inverse gamma)
on D1-A (ConvNeXt-S 320, folds 0 & 1, zero leakage)."""
import io
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import f1_score
import torch
import torch.nn.functional as F
import timm

ROOT = Path(".").resolve()
ZIP_PATH = Path("/Users/yousefrabia/.gemini/antigravity/brain/bf675d63-c014-4766-8d3f-6c54fe9b375c/scratch/an2dl_data/an2dl2627.zip")
D1A_DIR = ROOT / "an2dl-dec4/out/d1-dec5/an2dl-d1-augmentation-cv/v1/d1-a-original-aug-cv01"


def bg_med_rgb(u8: np.ndarray) -> np.ndarray:
    arr = u8.astype(np.float32) / 255.0
    b = np.concatenate([arr[:20, :].reshape(-1, 3), arr[-20:, :].reshape(-1, 3),
                        arr[20:-20, :20].reshape(-1, 3), arr[20:-20, -20:].reshape(-1, 3)], axis=0)
    return np.median(b, axis=0)


def pedestal_sub(u8: np.ndarray, target_bg: float = 0.129) -> np.ndarray:
    arr = u8.astype(np.float32) / 255.0
    bm = bg_med_rgb(u8)
    shift = np.maximum(bm - target_bg, 0.0)
    out = np.clip(arr - shift[None, None, :], 0.0, 1.0)
    return np.round(out * 255.0).astype(np.uint8)


def gamma_restore(u8: np.ndarray, target_bg: float = 0.129) -> np.ndarray:
    arr = u8.astype(np.float32) / 255.0
    bm = float(bg_med_rgb(u8).mean())
    if bm <= target_bg:
        return u8
    # Solve bm^g = target_bg -> g = log(target_bg) / log(bm)
    g = float(np.clip(np.log(target_bg) / np.log(max(bm, 1e-4)), 1.0, 2.5))
    out = np.clip(np.power(np.clip(arr, 1e-6, 1.0), g), 0.0, 1.0)
    return np.round(out * 255.0).astype(np.uint8)


def run_d1a(imgs_u8: np.ndarray, fold_tag: np.ndarray, dev) -> np.ndarray:
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    probs = np.zeros((len(imgs_u8), 10), dtype=np.float32)
    for f_id, ckpt in [(0, "model_fold0.pt"), (1, "model_fold1.pt")]:
        sel = np.where(fold_tag == f_id)[0]
        if len(sel) == 0:
            continue
        model = timm.create_model("convnext_small.fb_in22k_ft_in1k", pretrained=False, num_classes=10)
        model.load_state_dict(torch.load(D1A_DIR / ckpt, map_location="cpu", weights_only=True))
        model.to(dev).eval()
        with torch.inference_mode():
            for s in range(0, len(sel), 64):
                xb = torch.from_numpy(imgs_u8[sel[s:s + 64]]).to(dev).permute(0, 3, 1, 2).float() / 255.0
                xb = F.interpolate(xb, size=(320, 320), mode="bicubic", align_corners=False).clamp(0, 1)
                xb = (xb - mean) / std
                probs[sel[s:s + 64]] = model(xb).softmax(dim=1).cpu().numpy()
        del model
    return probs


def wf1(y, p):
    return float(f1_score(y, p.argmax(1), average="weighted"))


def main():
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {dev}")
    tl = pd.read_csv(ROOT / "an2dl-dec4/meta/train_list.csv", dtype={"id": str})
    idx0_all = np.load(D1A_DIR / "oof_idx_fold0.npy")
    idx1_all = np.load(D1A_DIR / "oof_idx_fold1.npy")
    all_idx = np.concatenate([idx0_all, idx1_all])
    fold_tag = np.concatenate([np.zeros(len(idx0_all), dtype=int), np.ones(len(idx1_all), dtype=int)])
    y_all = tl["label"].to_numpy(dtype=np.int64)[all_idx]
    is_eval = tl["is_eval"].to_numpy(dtype=bool)[all_idx] if "is_eval" in tl.columns else np.ones(len(all_idx), dtype=bool)

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        znames = set(zf.namelist())
        pref = "an2dl2627/" if f"an2dl2627/train/{tl['id'].iloc[0]}.png" in znames else ""
        imgs = np.empty((len(all_idx), 256, 256, 3), dtype=np.uint8)
        bms = np.zeros(len(all_idx), dtype=np.float32)
        for j, ri in enumerate(all_idx):
            with Image.open(io.BytesIO(zf.read(f"{pref}train/{tl['id'].iloc[ri]}.png"))) as im:
                u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)
            imgs[j] = u8
            bms[j] = float(bg_med_rgb(u8).mean())

    # Test A: Natural bright-sky OOF rows (bg_med > 0.165, held-out folds 0 & 1)
    bright_nat = bms > 0.165
    print(f"\n=== TEST A: NATURAL BRIGHT-SKY OOF ROWS (bg_med > 0.165, n={bright_nat.sum()}, median bg={np.median(bms[bright_nat]):.3f}) ===")
    imgs_b = imgs[bright_nat]
    ft_b = fold_tag[bright_nat]
    y_b = y_all[bright_nat]
    imgs_b_ped = np.stack([pedestal_sub(im, 0.129) for im in imgs_b])
    imgs_b_gam = np.stack([gamma_restore(im, 0.129) for im in imgs_b])

    p_raw = run_d1a(imgs_b, ft_b, dev)
    p_ped = run_d1a(imgs_b_ped, ft_b, dev)
    p_gam = run_d1a(imgs_b_gam, ft_b, dev)
    print(f"  Raw bright-sky OOF       wF1 = {wf1(y_b, p_raw):.5f}")
    print(f"  Sky-pedestal subtracted  wF1 = {wf1(y_b, p_ped):.5f} (delta = {wf1(y_b, p_ped)-wf1(y_b, p_raw):+.5f})")
    print(f"  Inverse-gamma restored   wF1 = {wf1(y_b, p_gam):.5f} (delta = {wf1(y_b, p_gam)-wf1(y_b, p_raw):+.5f})")

    # Test B: Synthetic G4_bright on the 1,199 clean is_eval OOF rows!
    clean_sel = is_eval & (bms <= 0.165)
    imgs_c = imgs[clean_sel]
    ft_c = fold_tag[clean_sel]
    y_c = y_all[clean_sel]
    print(f"\n=== TEST B: SYNTHETIC G4_BRIGHT ON CLEAN is_eval OOF (n={len(imgs_c)}) ===")
    p_clean = run_d1a(imgs_c, ft_c, dev)
    w_clean = wf1(y_c, p_clean)
    print(f"  (0) Clean OOF baseline                 wF1 = {w_clean:.5f}")

    # B1: Additive pedestal +0.068 (matches G4_bright median bg_med 0.129 -> 0.197)
    imgs_syn_ped = np.clip(imgs_c.astype(np.float32) + 0.068 * 255.0, 0, 255).round().astype(np.uint8)
    imgs_syn_ped_fix = np.stack([pedestal_sub(im, 0.129) for im in imgs_syn_ped])
    p_sp = run_d1a(imgs_syn_ped, ft_c, dev)
    p_sp_fix = run_d1a(imgs_syn_ped_fix, ft_c, dev)
    print(f"  (B1) Syn additive +0.068               wF1 = {wf1(y_c, p_sp):.5f} (drop vs clean = {wf1(y_c, p_sp)-w_clean:+.5f})")
    print(f"  (B1) + Sky-pedestal subtraction fix    wF1 = {wf1(y_c, p_sp_fix):.5f} (gain vs syn   = {wf1(y_c, p_sp_fix)-wf1(y_c, p_sp):+.5f})")

    # B2: Gamma brightening x^0.78 (matches G4_bright median bg_med 0.129^0.78=0.203, gam50/95 0.60->0.67!)
    imgs_syn_gam = np.clip(np.power(np.clip(imgs_c.astype(np.float32) / 255.0, 1e-6, 1.0), 0.78) * 255.0, 0, 255).round().astype(np.uint8)
    imgs_syn_gam_ped = np.stack([pedestal_sub(im, 0.129) for im in imgs_syn_gam])
    imgs_syn_gam_inv = np.stack([gamma_restore(im, 0.129) for im in imgs_syn_gam])
    p_sg = run_d1a(imgs_syn_gam, ft_c, dev)
    p_sg_ped = run_d1a(imgs_syn_gam_ped, ft_c, dev)
    p_sg_inv = run_d1a(imgs_syn_gam_inv, ft_c, dev)
    print(f"  (B2) Syn gamma x^0.78                  wF1 = {wf1(y_c, p_sg):.5f} (drop vs clean = {wf1(y_c, p_sg)-w_clean:+.5f})")
    print(f"  (B2) + Sky-pedestal subtraction fix    wF1 = {wf1(y_c, p_sg_ped):.5f} (gain vs syn   = {wf1(y_c, p_sg_ped)-wf1(y_c, p_sg):+.5f})")
    print(f"  (B2) + Inverse-gamma fix               wF1 = {wf1(y_c, p_sg_inv):.5f} (gain vs syn   = {wf1(y_c, p_sg_inv)-wf1(y_c, p_sg):+.5f})")

    # B3: Multiplicative brightness x1.50 (matches G4_bright bg_med 0.129*1.5=0.194, bg_qstd 0.045->0.068)
    imgs_syn_mul = np.clip(imgs_c.astype(np.float32) * 1.50, 0, 255).round().astype(np.uint8)
    imgs_syn_mul_ped = np.stack([pedestal_sub(im, 0.129) for im in imgs_syn_mul])
    p_sm = run_d1a(imgs_syn_mul, ft_c, dev)
    p_sm_ped = run_d1a(imgs_syn_mul_ped, ft_c, dev)
    print(f"  (B3) Syn brightness x1.50              wF1 = {wf1(y_c, p_sm):.5f} (drop vs clean = {wf1(y_c, p_sm)-w_clean:+.5f})")
    print(f"  (B3) + Sky-pedestal subtraction fix    wF1 = {wf1(y_c, p_sm_ped):.5f} (gain vs syn   = {wf1(y_c, p_sm_ped)-wf1(y_c, p_sm):+.5f})")


if __name__ == "__main__":
    main()
