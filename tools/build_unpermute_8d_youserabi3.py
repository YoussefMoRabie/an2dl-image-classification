#!/usr/bin/env python3
"""Build artifacts/final/teammate/unpermute-8d-delta-youserabi3.ipynb for youserabi3:
- Phase 1 (~5.5 min): D4 TTA on the 339 NEW + RePerm 8D RGB-permuted rows (rgb_perm_8d_delta.csv)
  across ALL 16 models (4 core ViTs -> 4 teammate ViTs -> 8 CNNs), saving unperm8d_<key>.npy immediately.
- Phase 2 (~9.5 min, optional toggle RUN_G4_INVERSE_GAMMA=True): D4 TTA on the 803 G4_bright rows
  (g4_bright_rows.csv, bg_med > 0.165) after 8D un-perm + inverse-gamma restoration (target_bg=0.129),
  saving invgamma_<key>.npy immediately.
- Hard wall-time guard = 0.30 h (18 min), Internet OFF, auto-skip unattached notebooks."""
import ast
from pathlib import Path
import nbformat as nbf

OUT_DIR = Path("artifacts/final/teammate")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_CELL = '''# === EDIT THESE SETTINGS ===
HARD_GUARD_HOURS = 0.30         # Hard wall-time guard (hours; 0.30 h = 18 min)
TTA_VIEWS = 4                   # D4 TTA (4 rotations)
RUN_G4_INVERSE_GAMMA = True     # Phase 2: also score 803 G4_bright rows w/ inverse-gamma (runs AFTER all 16 models finish Phase 1!)

# Priority order: 4 core ViTs -> 4 teammate ViTs -> 8 CNNs (16 models total).
# Any notebook not attached under /kaggle/input is automatically skipped.
MODELS = [
    # --- 4 Core ViTs (youssefrabie22) ---
    {"key": "eva02b_crop75_s42", "path_hints": ["an2dl-big-eva02b-crop75", "big_eva02b_crop75"], "exclude_hints": ["s43"], "ckpt": "model_ema_seed42.pt", "orig_npy": "test_seed42.npy",
     "backbone": "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k", "img_size": 448, "crop_fraction": 0.75, "dynamic_img_size": False, "norm": "timm", "bs": 16, "est_min_1k": 0.90},
    {"key": "eva02b_full_s44",   "path_hints": ["an2dl-big-eva02b-full-s44", "big_eva02b_full_s44"], "ckpt": "model_ema_seed44.pt", "orig_npy": "test_seed44.npy",
     "backbone": "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k", "img_size": 448, "crop_fraction": 1.0,  "dynamic_img_size": False, "norm": "timm", "bs": 16, "est_min_1k": 0.92},
    {"key": "eva02b_crop75_s43", "path_hints": ["an2dl-big-eva02b-crop75-s43", "big_eva02b_crop75_s43"], "ckpt": "model_ema_seed43.pt", "orig_npy": "test_seed43.npy",
     "backbone": "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k", "img_size": 448, "crop_fraction": 0.75, "dynamic_img_size": False, "norm": "timm", "bs": 16, "est_min_1k": 0.92},
    {"key": "dinov2l_crop75_s42","path_hints": ["an2dl-big-dinov2l-crop75", "big_dinov2l_crop75"], "ckpt": "model_ema_seed42.pt", "orig_npy": "test_seed42.npy",
     "backbone": "vit_large_patch14_reg4_dinov2.lvd142m", "img_size": 336, "crop_fraction": 0.75, "dynamic_img_size": True,  "norm": "timm", "bs": 16, "est_min_1k": 1.04},

    # --- 4 Teammate ViT-Large models (youserabi3, haseeb1ali, belalhamoudasobh) ---
    {"key": "dinov3l_best_s42",  "path_hints": ["an2dl-dinov3l-best-s42", "notebookef6a65ed45"], "ckpt": "model_ema_seed42.pt", "orig_npy": "test_seed42.npy",
     "backbone": "vit_large_patch16_dinov3.lvd1689m", "img_size": 384, "crop_fraction": 0.75, "set_img_size": True, "dynamic_img_size": False, "norm": "timm", "bs": 16, "est_min_1k": 1.18},
    {"key": "eva02l_best_s42",   "path_hints": ["an2dl-eva02l-best-s42", "notebook7c1939e7e8"], "ckpt": "model_ema_seed42.pt", "orig_npy": "test_seed42.npy",
     "backbone": "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k", "img_size": 336, "crop_fraction": 0.75, "set_img_size": True, "dynamic_img_size": False, "norm": "timm", "bs": 16, "est_min_1k": 1.52},
    {"key": "dinov2l_best_s43",  "path_hints": ["an2dl-dinov2l-best-s43", "an2dl-youssef"], "ckpt": "model_ema_seed43.pt", "orig_npy": "test_seed43.npy",
     "backbone": "vit_large_patch14_reg4_dinov2.lvd142m", "img_size": 336, "crop_fraction": 0.75, "dynamic_img_size": True, "norm": "timm", "bs": 16, "est_min_1k": 1.00},
    {"key": "dinov2l_belal_s43", "path_hints": ["an2dl-dinov2l-s43", "yo-final"], "exclude_hints": ["best", "an2dl-youssef"], "ckpt": "model_ema_seed43.pt", "orig_npy": "test_seed43.npy",
     "backbone": "vit_large_patch14_reg4_dinov2.lvd142m", "img_size": 336, "crop_fraction": 0.75, "dynamic_img_size": True, "norm": "timm", "bs": 16, "est_min_1k": 1.07},

    # --- 8 CNN Checkpoints (youssefrabie22; exact ImageNet mean/std, 320px) ---
    {"key": "effv2m_crop_f0",    "path_hints": ["an2dl-r8-effv2m-crop"], "exclude_hints": ["s23"], "ckpt": "model_fold0.pt", "orig_npy": "test_fold0.npy",
     "backbone": "tf_efficientnetv2_m.in21k_ft_in1k", "img_size": 320, "crop_fraction": 0.75, "dynamic_img_size": False, "norm": "imagenet", "bs": 32, "est_min_1k": 0.24},
    {"key": "effv2m_crop_f1",    "path_hints": ["an2dl-r8-effv2m-crop"], "exclude_hints": ["s23"], "ckpt": "model_fold1.pt", "orig_npy": "test_fold1.npy",
     "backbone": "tf_efficientnetv2_m.in21k_ft_in1k", "img_size": 320, "crop_fraction": 0.75, "dynamic_img_size": False, "norm": "imagenet", "bs": 32, "est_min_1k": 0.24},
    {"key": "effv2m_crop_f2",    "path_hints": ["an2dl-r8-effv2m-crop-s23"], "ckpt": "model_fold2.pt", "orig_npy": "test_fold2.npy",
     "backbone": "tf_efficientnetv2_m.in21k_ft_in1k", "img_size": 320, "crop_fraction": 0.75, "dynamic_img_size": False, "norm": "imagenet", "bs": 32, "est_min_1k": 0.24},
    {"key": "effv2m_crop_f3",    "path_hints": ["an2dl-r8-effv2m-crop-s23"], "ckpt": "model_fold3.pt", "orig_npy": "test_fold3.npy",
     "backbone": "tf_efficientnetv2_m.in21k_ft_in1k", "img_size": 320, "crop_fraction": 0.75, "dynamic_img_size": False, "norm": "imagenet", "bs": 32, "est_min_1k": 0.24},
    {"key": "cnxs_full_f0",      "path_hints": ["an2dl-r7-cnxs-s01"], "ckpt": "model_fold0.pt", "orig_npy": "test_fold0.npy",
     "backbone": "convnext_small.fb_in22k_ft_in1k", "img_size": 320, "crop_fraction": 1.0,  "dynamic_img_size": False, "norm": "imagenet", "bs": 32, "est_min_1k": 0.22},
    {"key": "cnxs_full_f1",      "path_hints": ["an2dl-r7-cnxs-s01"], "ckpt": "model_fold1.pt", "orig_npy": "test_fold1.npy",
     "backbone": "convnext_small.fb_in22k_ft_in1k", "img_size": 320, "crop_fraction": 1.0,  "dynamic_img_size": False, "norm": "imagenet", "bs": 32, "est_min_1k": 0.22},
    {"key": "cnxs_full_f2",      "path_hints": ["an2dl-r7c0-cnxs-s23"], "ckpt": "model_fold2.pt", "orig_npy": "test_fold2.npy",
     "backbone": "convnext_small.fb_in22k_ft_in1k", "img_size": 320, "crop_fraction": 1.0,  "dynamic_img_size": False, "norm": "imagenet", "bs": 32, "est_min_1k": 0.22},
    {"key": "cnxs_full_f3",      "path_hints": ["an2dl-r7c0-cnxs-s23"], "ckpt": "model_fold3.pt", "orig_npy": "test_fold3.npy",
     "backbone": "convnext_small.fb_in22k_ft_in1k", "img_size": 320, "crop_fraction": 1.0,  "dynamic_img_size": False, "norm": "imagenet", "bs": 32, "est_min_1k": 0.22},
]

assert 0.05 <= HARD_GUARD_HOURS <= 11.5 and TTA_VIEWS in (4, 8)
print(f"Configured HARD_GUARD_HOURS={HARD_GUARD_HOURS:.2f} h ({HARD_GUARD_HOURS*60:.1f} min) | TTA_VIEWS={TTA_VIEWS} | RUN_G4_INVERSE_GAMMA={RUN_G4_INVERSE_GAMMA}")
'''

PREFLIGHT_CELL = '''from pathlib import Path
import pandas as pd
import timm
import torch

errors = []
n_gpu = torch.cuda.device_count()
if n_gpu < 1:
    errors.append("Need at least 1 GPU (select Settings -> Accelerator -> GPU T4 x2).")
else:
    names = [torch.cuda.get_device_name(i) for i in range(n_gpu)]
    print(f"[OK] GPUs ({n_gpu}): {names} | timm={timm.__version__}")

def find_one(filename):
    hits = sorted(Path("/kaggle/input").rglob(filename))
    return hits[0] if hits else None

delta_csv = find_one("rgb_perm_8d_delta.csv")
g4_csv = find_one("g4_bright_rows.csv")
sample_csv = find_one("sample_submission.csv")

if delta_csv is None:
    errors.append("Missing rgb_perm_8d_delta.csv under /kaggle/input. Fix: Add Input -> youssefrabie22/an2dl-teacher-ab25 (latest v3).")
else:
    delta_df = pd.read_csv(delta_csv, dtype={"id": str, "restore_perm": str})
    print(f"[OK] Found rgb_perm_8d_delta.csv: {delta_csv} ({len(delta_df)} NEW+RePerm rows)")

if RUN_G4_INVERSE_GAMMA:
    if g4_csv is None:
        print("[WARN] g4_bright_rows.csv not found; Phase 2 (G4 inverse-gamma) will be skipped.")
        RUN_G4_INVERSE_GAMMA = False
    else:
        g4_df = pd.read_csv(g4_csv, dtype={"id": str, "restore_perm": str})
        print(f"[OK] Found g4_bright_rows.csv: {g4_csv} ({len(g4_df)} G4_bright rows)")

if sample_csv is None:
    errors.append("Missing sample_submission.csv under /kaggle/input. Fix: Add Input -> mohabahmedbahnassy/my-dataset.")
else:
    sample_df = pd.read_csv(sample_csv, dtype={"id": str})
    test_dir = sample_csv.parent / "test"
    if not (test_dir / f"{sample_df['id'].iloc[0]}.png").is_file():
        errors.append(f"Missing test PNGs under {test_dir}.")
    else:
        print(f"[OK] Found test PNG folder: {test_dir} ({len(sample_df)} total test rows)")

all_pts = sorted(Path("/kaggle/input").rglob("*.pt"))
RESOLVED = []
for spec in MODELS:
    matches = []
    for p in all_pts:
        if p.name != spec["ckpt"]:
            continue
        ps = str(p).lower()
        if any(h.lower() in ps for h in spec["path_hints"]):
            if any(ex.lower() in ps for ex in spec.get("exclude_hints", [])):
                continue
            matches.append(p)
    if matches:
        ckpt_p = matches[0]
        orig_p = ckpt_p.parent / spec["orig_npy"]
        if not orig_p.is_file():
            alt_p = ckpt_p.parent.parent / spec["orig_npy"]
            if alt_p.is_file():
                orig_p = alt_p
        entry = dict(spec, ckpt_path=str(ckpt_p), orig_npy_path=str(orig_p) if orig_p.is_file() else None)
        RESOLVED.append(entry)
        print(f"  [FOUND] {spec['key']:18s} -> {ckpt_p}")
    else:
        print(f"  [SKIP ] {spec['key']:18s} (not attached)")

if not RESOLVED:
    errors.append("No matching checkpoints (.pt) found under /kaggle/input! Attach the training notebooks.")

if errors:
    raise RuntimeError("PREFLIGHT FAILED:\\n" + "\\n".join(f"  - {e}" for e in errors))

scale = (TTA_VIEWS / 4.0) * (2.0 / max(1, n_gpu))
n_delta = len(delta_df)
n_g4 = len(g4_df) if RUN_G4_INVERSE_GAMMA else 0
est_p1 = 0.5 + sum(0.08 + m["est_min_1k"] * (n_delta / 1000.0) * scale for m in RESOLVED)
est_p2 = sum(0.08 + m["est_min_1k"] * (n_g4 / 1000.0) * scale for m in RESOLVED) if RUN_G4_INVERSE_GAMMA else 0.0
print(f"\\n[OK] Preflight passed: {len(RESOLVED)}/16 models ready | Phase 1 (8D delta, {n_delta} imgs) ~{est_p1:.1f} min | Phase 2 (G4 inv-gamma, {n_g4} imgs) ~{est_p2:.1f} min | Total ~{est_p1+est_p2:.1f} min | guard {HARD_GUARD_HOURS*60:.1f} min")
'''

INFER_SCRIPT = '''"""Two-phase multi-GPU D4 TTA inference:
Phase 1: 339 NEW + RePerm 8D RGB-permuted test images -> unperm8d_<key>.npy (ALL models first!).
Phase 2 (optional): 803 G4_bright images (8D un-perm + inverse-gamma to bg_med=0.129) -> invgamma_<key>.npy.
Enforces synchronized hard wall-time guard (0.30 h) and saves each .npy immediately."""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.distributed as dist
import torch.nn.functional as F
import timm
from timm.data import resolve_model_data_config


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def center_crop(images, fraction):
    if fraction >= 0.999:
        return images
    side = images.shape[-1]
    crop = 2 * round(side * fraction / 2)
    start = (side - crop) // 2
    return images[..., start:start + crop, start:start + crop]


def build_model(spec):
    name = spec["backbone"]
    kwargs = {"pretrained": False, "num_classes": 10}
    if spec.get("dynamic_img_size"):
        kwargs["img_size"] = spec["img_size"]
        kwargs["dynamic_img_size"] = True
    elif spec.get("set_img_size"):
        kwargs["img_size"] = spec["img_size"]
    try:
        return timm.create_model(name, **kwargs)
    except TypeError:
        kwargs.pop("dynamic_img_size", None)
        return timm.create_model(name, **kwargs)


def inverse_gamma_u8(u8: np.ndarray, target_bg: float = 0.129) -> np.ndarray:
    arr = u8.astype(np.float32) / 255.0
    b = np.concatenate([
        arr[:20, :].reshape(-1, 3), arr[-20:, :].reshape(-1, 3),
        arr[20:-20, :20].reshape(-1, 3), arr[20:-20, -20:].reshape(-1, 3),
    ], axis=0)
    bm = float(np.median(b, axis=0).mean())
    if bm <= target_bg:
        return u8
    g = float(np.clip(np.log(target_bg) / np.log(max(bm, 1e-4)), 1.0, 2.5))
    out = np.clip(np.power(np.clip(arr, 1e-6, 1.0), g), 0.0, 1.0)
    return np.round(out * 255.0).astype(np.uint8)


def decode_batch(test_dir: Path, ids, perms=None, apply_inv_gamma=False):
    out = np.empty((len(ids), 256, 256, 3), dtype=np.uint8)
    def rd(i):
        with Image.open(test_dir / f"{ids[i]}.png") as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        if perms is not None:
            arr = arr[:, :, perms[i]]
        if apply_inv_gamma:
            arr = inverse_gamma_u8(arr, target_bg=0.129)
        out[i] = arr
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(rd, range(len(ids)), chunksize=32))
    return out


def run_phase(phase_name, prefix, X_mmap, X_clean, target_rows, clean_rows, cfg, rank, world_size, dev, out_dir, t_nb_start, hard_guard_sec, views, do_sanity=True):
    n_tot = len(X_mmap)
    half = n_tot // world_size
    start_i = rank * half
    end_i = n_tot if rank == world_size - 1 else (rank + 1) * half
    my_idx = np.arange(start_i, end_i)

    manifest = []
    for spec in cfg["models"]:
        elapsed = time.time() - t_nb_start
        est_sec = (0.08 + float(spec["est_min_1k"]) * (n_tot / 1000.0) * (len(views) / 4.0) * (2.0 / max(1, world_size))) * 60.0
        stop_flag = 1 if (elapsed >= hard_guard_sec or (elapsed + est_sec * 0.85 > hard_guard_sec and (len(manifest) > 0 or phase_name != "PHASE1"))) else 0
        stop_t = torch.tensor([stop_flag], device=dev)
        if world_size > 1:
            dist.broadcast(stop_t, src=0)
        if int(stop_t.item()) == 1:
            if rank == 0:
                log(f"[rank0] [{phase_name}] HARD GUARD HIT ({elapsed/60:.1f}m / {hard_guard_sec/60:.1f}m) before {spec['key']}; stopping cleanly ({len(manifest)} saved).")
            break

        t_m = time.time()
        model = build_model(spec)
        sd = torch.load(spec["ckpt_path"], map_location="cpu", weights_only=True)
        model.load_state_dict(sd, strict=True)
        model.to(dev).eval()

        if spec["norm"] == "imagenet":
            m_vals, s_vals = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        else:
            dc = resolve_model_data_config(model)
            m_vals, s_vals = dc["mean"], dc["std"]
        mean = torch.tensor(m_vals, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(s_vals, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
        S = int(spec["img_size"])
        crop_frac = float(spec["crop_fraction"])
        bs = int(spec["bs"])

        def prep_norm(x):
            if x.shape[-1] != S:
                x = F.interpolate(x, size=(S, S), mode="bicubic", align_corners=False).clamp(0, 1)
            return (x - mean) / std

        def predict_subset(arr_mmap, idx_arr):
            part = np.zeros((len(idx_arr), 10), dtype=np.float32)
            with torch.inference_mode():
                for s in range(0, len(idx_arr), bs):
                    xb_np = np.array(arr_mmap[idx_arr[s:s + bs]], copy=True)
                    xb = torch.from_numpy(xb_np).to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
                    xb = center_crop(xb, crop_frac)
                    acc = 0
                    for k, fl in views:
                        v = torch.rot90(xb, k, dims=(2, 3))
                        if fl:
                            v = torch.flip(v, dims=(3,))
                        with torch.autocast("cuda", dtype=torch.float16):
                            acc = acc + model(prep_norm(v)).float().softmax(dim=1)
                    part[s:s + len(xb)] = (acc / len(views)).cpu().numpy()
            return part

        sanity_agree, sanity_mad = None, None
        if do_sanity and rank == 0 and spec.get("orig_npy_path"):
            p_cl = predict_subset(X_clean, np.arange(len(clean_rows)))
            p_orig_cl = np.load(spec["orig_npy_path"], allow_pickle=False)[clean_rows]
            sanity_agree = float((p_cl.argmax(1) == p_orig_cl.argmax(1)).mean())
            sanity_mad = float(np.abs(p_cl - p_orig_cl).mean())

        part = predict_subset(X_mmap, my_idx)
        part_p = out_dir / f"_part_{prefix}_{spec['key']}_r{rank}.npy"
        np.save(part_p, part)
        if world_size > 1:
            dist.barrier()

        if rank == 0:
            preds = np.concatenate([np.load(out_dir / f"_part_{prefix}_{spec['key']}_r{r}.npy") for r in range(world_size)], axis=0)
            for r in range(world_size):
                (out_dir / f"_part_{prefix}_{spec['key']}_r{r}.npy").unlink(missing_ok=True)
            assert preds.shape == (n_tot, 10) and np.isfinite(preds).all() and (preds >= 0).all()
            preds = (preds / preds.sum(axis=1, keepdims=True)).astype(np.float32)
            out_npy = out_dir / f"{prefix}_{spec['key']}.npy"
            np.save(out_npy, preds)

            flip_rate = None
            if spec.get("orig_npy_path"):
                p_orig_t = np.load(spec["orig_npy_path"], allow_pickle=False)[target_rows]
                flip_rate = float((preds.argmax(1) != p_orig_t.argmax(1)).mean())

            rec = {
                "key": spec["key"],
                "phase": phase_name,
                "n_rows": n_tot,
                "tta_views": len(views),
                "seconds": round(time.time() - t_m, 1),
                "elapsed_min": round((time.time() - t_nb_start) / 60.0, 2),
                "c0_share": round(float((preds.argmax(1) == 0).mean()), 4),
                "mean_maxp": round(float(preds.max(1).mean()), 4),
                "sanity32_agree": None if sanity_agree is None else round(sanity_agree, 4),
                "sanity32_mad": None if sanity_mad is None else round(sanity_mad, 4),
                "flip_rate_vs_orig": None if flip_rate is None else round(flip_rate, 4),
                "file": out_npy.name,
            }
            manifest.append(rec)
            (out_dir / f"{prefix}_manifest.json").write_text(json.dumps(manifest, indent=2) + "\\n")
            log(
                f"[rank0] [{phase_name}] SAVED {out_npy.name} in {rec['seconds']}s (elapsed={rec['elapsed_min']}m) | "
                f"c0={rec['c0_share']:.2%} maxp={rec['mean_maxp']:.4f} | "
                f"sanity32={rec['sanity32_agree']} (mad={rec['sanity32_mad']}) | flips={rec['flip_rate_vs_orig']}"
            )

        del model, sd
        torch.cuda.empty_cache()
    return manifest


def main():
    cfg = json.loads(os.environ["INFER_CFG"])
    t_nb_start = float(cfg["t_nb_start"])
    hard_guard_sec = float(cfg["hard_guard_hours"]) * 3600.0
    tta_views = int(cfg["tta_views"])
    views = [(k, f) for f in (False, True) for k in range(4)][:tta_views]

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(local_rank)
    dev = torch.device(f"cuda:{local_rank}")
    if world_size > 1:
        dist.init_process_group(backend="nccl")

    out_dir = Path("/kaggle/working")
    sample_df = pd.read_csv(cfg["sample_csv"], dtype={"id": str})
    id_to_row = {tid: i for i, tid in enumerate(sample_df["id"])}

    delta_df = pd.read_csv(cfg["delta_csv"], dtype={"id": str, "restore_perm": str})
    delta_rows = np.array([id_to_row[tid] for tid in delta_df["id"]], dtype=np.int64)
    delta_set = set(delta_rows.tolist())

    g4_df = pd.read_csv(cfg["g4_csv"], dtype={"id": str, "restore_perm": str}) if cfg.get("g4_csv") else None
    g4_rows = np.array([id_to_row[tid] for tid in g4_df["id"]], dtype=np.int64) if g4_df is not None else np.array([], dtype=np.int64)
    clean_rows = np.array([i for i in range(len(sample_df)) if i not in delta_set][:32], dtype=np.int64)

    p1_cache = Path("/kaggle/tmp_p1_delta.npy")
    p2_cache = Path("/kaggle/tmp_p2_g4.npy")
    cl_cache = Path("/kaggle/tmp_clean32.npy")

    if rank == 0:
        t0 = time.time()
        test_dir = Path(cfg["sample_csv"]).parent / "test"
        perms_p1 = delta_df[["p0", "p1", "p2"]].to_numpy(dtype=np.int64)
        X_p1 = decode_batch(test_dir, delta_df["id"].tolist(), perms=perms_p1, apply_inv_gamma=False)
        X_cl = decode_batch(test_dir, sample_df["id"].iloc[clean_rows].tolist(), perms=None, apply_inv_gamma=False)
        np.save(p1_cache, X_p1)
        np.save(cl_cache, X_cl)
        delta_df.to_csv(out_dir / "unperm8d_ids.csv", index=False)
        msg = f"[rank0] Decoded Phase 1 ({len(X_p1)} 8D delta + 32 clean)"
        if g4_df is not None:
            perms_p2 = g4_df[["p0", "p1", "p2"]].to_numpy(dtype=np.int64)
            X_p2 = decode_batch(test_dir, g4_df["id"].tolist(), perms=perms_p2, apply_inv_gamma=True)
            np.save(p2_cache, X_p2)
            g4_df.to_csv(out_dir / "invgamma_ids.csv", index=False)
            msg += f" + Phase 2 ({len(X_p2)} G4 inv-gamma)"
        log(f"{msg} in {time.time()-t0:.1f}s")
    if world_size > 1:
        dist.barrier()

    X_p1 = np.load(p1_cache, mmap_mode="r")
    X_cl = np.load(cl_cache, mmap_mode="r")
    m1 = run_phase("PHASE1", "unperm8d", X_p1, X_cl, delta_rows, clean_rows, cfg, rank, world_size, dev, out_dir, t_nb_start, hard_guard_sec, views, do_sanity=True)

    m2 = []
    if g4_df is not None:
        X_p2 = np.load(p2_cache, mmap_mode="r")
        m2 = run_phase("PHASE2", "invgamma", X_p2, X_cl, g4_rows, clean_rows, cfg, rank, world_size, dev, out_dir, t_nb_start, hard_guard_sec, views, do_sanity=False)

    if rank == 0:
        log(f"[rank0] ALL DONE: Phase1={len(m1)}/{len(cfg['models'])}, Phase2={len(m2)}/{len(cfg['models']) if g4_df is not None else 0} in {(time.time()-t_nb_start)/60:.1f} min | exit=0")
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
'''

RUNNER_CELL = '''import json, os, subprocess, sys, time

T_NB_START = time.time()
INFER_CFG = {
    "t_nb_start": T_NB_START,
    "hard_guard_hours": HARD_GUARD_HOURS,
    "tta_views": TTA_VIEWS,
    "delta_csv": str(delta_csv),
    "g4_csv": str(g4_csv) if RUN_G4_INVERSE_GAMMA else None,
    "sample_csv": str(sample_csv),
    "models": RESOLVED,
}
cmd = [
    sys.executable, "-m", "torch.distributed.run",
    "--standalone", f"--nproc_per_node={max(1, n_gpu)}",
    "infer_8d_delta.py",
]
env = dict(os.environ, INFER_CFG=json.dumps(INFER_CFG), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
subprocess.run(cmd, env=env, check=True)
'''


def test_path_matching():
    ns = {}
    exec(CONFIG_CELL, ns)
    models = ns["MODELS"]
    mock_paths = [
        Path("/kaggle/input/notebooks/youssefrabie22/an2dl-big-eva02b-crop75/an2dl-big-eva02b-crop75/model_ema_seed42.pt"),
        Path("/kaggle/input/notebooks/youssefrabie22/an2dl-big-eva02b-full-s44/an2dl-big-eva02b-full-s44/model_ema_seed44.pt"),
        Path("/kaggle/input/notebooks/youssefrabie22/an2dl-big-eva02b-crop75-s43/an2dl-big-eva02b-crop75-s43/model_ema_seed43.pt"),
        Path("/kaggle/input/notebooks/youssefrabie22/an2dl-big-dinov2l-crop75/an2dl-big-dinov2l-crop75/model_ema_seed42.pt"),
        Path("/kaggle/input/notebooks/youserabi3/notebookef6a65ed45/an2dl-dinov3l-best-s42/model_ema_seed42.pt"),
        Path("/kaggle/input/notebooks/youserabi3/notebook7c1939e7e8/an2dl-eva02l-best-s42/model_ema_seed42.pt"),
        Path("/kaggle/input/notebooks/haseeb1ali/an2dl-youssef/an2dl-dinov2l-best-s43/model_ema_seed43.pt"),
        Path("/kaggle/input/notebooks/belalhamoudasobh/yo-final/an2dl-dinov2l-s43/model_ema_seed43.pt"),
        Path("/kaggle/input/notebooks/youssefrabie22/an2dl-r8-effv2m-crop/an2dl-r8-effv2m-crop/model_fold0.pt"),
        Path("/kaggle/input/notebooks/youssefrabie22/an2dl-r8-effv2m-crop/an2dl-r8-effv2m-crop/model_fold1.pt"),
        Path("/kaggle/input/notebooks/youssefrabie22/an2dl-r8-effv2m-crop-s23/an2dl-r8-effv2m-crop-s23/model_fold2.pt"),
        Path("/kaggle/input/notebooks/youssefrabie22/an2dl-r8-effv2m-crop-s23/an2dl-r8-effv2m-crop-s23/model_fold3.pt"),
        Path("/kaggle/input/notebooks/youssefrabie22/an2dl-r7-cnxs-s01/an2dl-r7-cnxs-s01/model_fold0.pt"),
        Path("/kaggle/input/notebooks/youssefrabie22/an2dl-r7-cnxs-s01/an2dl-r7-cnxs-s01/model_fold1.pt"),
        Path("/kaggle/input/notebooks/youssefrabie22/an2dl-r7c0-cnxs-s23/an2dl-r7c0-cnxs-s23/model_fold2.pt"),
        Path("/kaggle/input/notebooks/youssefrabie22/an2dl-r7c0-cnxs-s23/an2dl-r7c0-cnxs-s23/model_fold3.pt"),
    ]
    assert len(models) == len(mock_paths) == 16
    seen = set()
    for spec, expected in zip(models, mock_paths):
        hits = [
            p for p in mock_paths
            if p.name == spec["ckpt"]
            and any(h.lower() in str(p).lower() for h in spec["path_hints"])
            and not any(ex.lower() in str(p).lower() for ex in spec.get("exclude_hints", []))
        ]
        assert len(hits) == 1 and hits[0] == expected, f"Mismatch for {spec['key']}: {hits}"
        seen.add(hits[0])
    assert len(seen) == 16
    print("[MATCH OK] All 16/16 models uniquely matched in exact priority order (8 ViTs -> 8 CNNs)")


def main():
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python"}
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# AN2DL — 8D RGB-Permutation Delta (+ Optional G4 Inverse-Gamma) Inference Across All 16 Models (`youserabi3`)\n\n"
            "- **Phase 1 (~5.5 min, runs FIRST across all 16 models):** D4 TTA on the **`339` NEW + RePerm** test images from our refined 8D detector (`rgb_perm_8d_delta.csv`, `98.28%` CV recall @ `0.5%` FPR) → saves `unperm8d_<key>.npy` immediately after each model.\n"
            "- **Phase 2 (~9.5 min, optional `RUN_G4_INVERSE_GAMMA = True`):** D4 TTA on the **`803` `G4_bright`** test images (`g4_bright_rows.csv`, `bg_med > 0.165`) after 8D un-perm + inverse-gamma (`target_bg = 0.129`, verified `+0.0199` on natural bright-sky OOF & `+0.0063` on synthetic gamma OOF) → saves `invgamma_<key>.npy`.\n"
            "- **Priority order:** 4 Core ViTs → 4 Teammate ViT-Large → 8 CNNs. **Hard guard:** `0.30 h` (`18 min`). **No Internet needed.** Auto-skips any unattached notebook."
        ),
        nbf.v4.new_markdown_cell("### Step 1 — Configure Guard (`0.30 h`), TTA Views (`4`) & 16-Model Registry"),
        nbf.v4.new_code_cell(CONFIG_CELL),
        nbf.v4.new_markdown_cell("### Step 2 — Preflight Check (GPUs, `rgb_perm_8d_delta.csv`, `g4_bright_rows.csv`, PNGs & Attached Checkpoints)"),
        nbf.v4.new_code_cell(PREFLIGHT_CELL),
        nbf.v4.new_markdown_cell("### Step 3 — Write Two-Phase Multi-GPU Inference Engine (`infer_8d_delta.py`)"),
        nbf.v4.new_code_cell("%%writefile infer_8d_delta.py\n" + INFER_SCRIPT),
        nbf.v4.new_markdown_cell("### Step 4 — Launch Parallel Inference (Phase 1: 339 8D Delta → Phase 2: 803 G4 Inverse-Gamma)"),
        nbf.v4.new_code_cell(RUNNER_CELL),
    ]
    out_path = OUT_DIR / "unpermute-8d-delta-youserabi3.ipynb"
    nbf.write(nb, out_path)

    nb_chk = nbf.read(out_path, as_version=4)
    code_cells = 0
    for idx, cell in enumerate(nb_chk.cells):
        if cell.cell_type != "code":
            continue
        code_cells += 1
        lines = cell.source.splitlines()
        src = "\n".join(lines[1:]) if lines and lines[0].startswith("%%writefile ") else cell.source
        compile(src, f"{out_path.name}#cell{idx}", "exec")
        ast.parse(src)
    print(f"[SYNTAX OK] {out_path} ({len(nb_chk.cells)} cells, {code_cells} code cells compiled & parsed cleanly)")
    test_path_matching()


if __name__ == "__main__":
    main()
