#!/usr/bin/env python3
"""Build artifacts/final/teammate/unpermute-infer.ipynb (and reusable infer script)
for re-scoring ONLY the 4,804 RGB-permuted test images with exact per-model training
preprocessing, D4 TTA across 2x T4 GPUs, per-model immediate saving, sanity check against
saved clean predictions, and hard quota wall-time guard."""
import ast
from pathlib import Path
import nbformat as nbf

OUT_DIR = Path("artifacts/final/teammate")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_CELL = '''# === EDIT THESE SETTINGS ===
GPU_HOURS_AVAILABLE = 1.0       # Your remaining Kaggle GPU quota (hours); hard guard = min(GPU_HOURS_AVAILABLE - 0.08, 11.5)
TTA_VIEWS = 4                   # D4 TTA (4 rotations); set to 8 for D8 if you have >= 1.5 h

# Ordered model registry: 4 core ViTs FIRST -> teammate ViTs (if attached) -> 10 CNN checkpoints.
# Any model whose Kaggle kernel output is NOT attached under /kaggle/input is automatically skipped.
MODELS = [
    # --- Core ViTs (priority 1-4) ---
    {"key": "eva02b_crop75_s42", "path_hints": ["an2dl-big-eva02b-crop75", "big_eva02b_crop75"], "exclude_hints": ["s43"], "ckpt": "model_ema_seed42.pt", "orig_npy": "test_seed42.npy",
     "backbone": "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k", "img_size": 448, "crop_fraction": 0.75, "dynamic_img_size": False, "norm": "timm", "bs": 16, "est_min": 4.4},
    {"key": "eva02b_full_s44",   "path_hints": ["an2dl-big-eva02b-full-s44", "big_eva02b_full_s44"], "ckpt": "model_ema_seed44.pt", "orig_npy": "test_seed44.npy",
     "backbone": "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k", "img_size": 448, "crop_fraction": 1.0,  "dynamic_img_size": False, "norm": "timm", "bs": 16, "est_min": 4.6},
    {"key": "eva02b_crop75_s43", "path_hints": ["an2dl-big-eva02b-crop75-s43", "big_eva02b_crop75_s43"], "ckpt": "model_ema_seed43.pt", "orig_npy": "test_seed43.npy",
     "backbone": "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k", "img_size": 448, "crop_fraction": 0.75, "dynamic_img_size": False, "norm": "timm", "bs": 16, "est_min": 4.6},
    {"key": "dinov2l_crop75_s42","path_hints": ["an2dl-big-dinov2l-crop75", "big_dinov2l_crop75"], "ckpt": "model_ema_seed42.pt", "orig_npy": "test_seed42.npy",
     "backbone": "vit_large_patch14_reg4_dinov2.lvd142m", "img_size": 336, "crop_fraction": 0.75, "dynamic_img_size": True,  "norm": "timm", "bs": 16, "est_min": 5.0},

    # --- Teammate ViTs (auto-run if attached as inputs) ---
    {"key": "dinov2l_best_s43",  "path_hints": ["an2dl-dinov2l-best-s43", "an2dl-youssef"], "ckpt": "model_ema_seed43.pt", "orig_npy": "test_seed43.npy",
     "backbone": "vit_large_patch14_reg4_dinov2.lvd142m", "img_size": 336, "crop_fraction": 0.75, "dynamic_img_size": True,  "norm": "timm", "bs": 16, "est_min": 5.0},
    {"key": "dinov2l_belal_s43", "path_hints": ["an2dl-dinov2l-s43", "yo-final"], "ckpt": "model_ema_seed43.pt", "orig_npy": "test_seed43.npy",
     "backbone": "vit_large_patch14_reg4_dinov2.lvd142m", "img_size": 336, "crop_fraction": 0.75, "dynamic_img_size": True,  "norm": "timm", "bs": 16, "est_min": 5.0},
    {"key": "eva02l_best_s42",   "path_hints": ["an2dl-eva02l-best-s42", "notebook7c1939e7e8"], "ckpt": "model_ema_seed42.pt", "orig_npy": "test_seed42.npy",
     "backbone": "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k", "img_size": 336, "crop_fraction": 0.75, "set_img_size": True, "dynamic_img_size": False, "norm": "timm", "bs": 16, "est_min": 5.5},
    {"key": "dinov3l_best_s42",  "path_hints": ["an2dl-dinov3l-best-s42", "notebookef6a65ed45"], "ckpt": "model_ema_seed42.pt", "orig_npy": "test_seed42.npy",
     "backbone": "vit_large_patch16_dinov3.lvd1689m", "img_size": 384, "crop_fraction": 0.75, "set_img_size": True, "dynamic_img_size": False, "norm": "timm", "bs": 16, "est_min": 5.5},

    # --- 10 CNN checkpoints (exact training preprocessing: ImageNet mean/std, 320px) ---
    {"key": "effv2m_crop_f0",    "path_hints": ["an2dl-r8-effv2m-crop"], "exclude_hints": ["s23"], "ckpt": "model_fold0.pt", "orig_npy": "test_fold0.npy",
     "backbone": "tf_efficientnetv2_m.in21k_ft_in1k", "img_size": 320, "crop_fraction": 0.75, "dynamic_img_size": False, "norm": "imagenet", "bs": 32, "est_min": 1.1},
    {"key": "effv2m_crop_f1",    "path_hints": ["an2dl-r8-effv2m-crop"], "exclude_hints": ["s23"], "ckpt": "model_fold1.pt", "orig_npy": "test_fold1.npy",
     "backbone": "tf_efficientnetv2_m.in21k_ft_in1k", "img_size": 320, "crop_fraction": 0.75, "dynamic_img_size": False, "norm": "imagenet", "bs": 32, "est_min": 1.1},
    {"key": "effv2m_crop_f2",    "path_hints": ["an2dl-r8-effv2m-crop-s23"], "ckpt": "model_fold2.pt", "orig_npy": "test_fold2.npy",
     "backbone": "tf_efficientnetv2_m.in21k_ft_in1k", "img_size": 320, "crop_fraction": 0.75, "dynamic_img_size": False, "norm": "imagenet", "bs": 32, "est_min": 1.1},
    {"key": "effv2m_crop_f3",    "path_hints": ["an2dl-r8-effv2m-crop-s23"], "ckpt": "model_fold3.pt", "orig_npy": "test_fold3.npy",
     "backbone": "tf_efficientnetv2_m.in21k_ft_in1k", "img_size": 320, "crop_fraction": 0.75, "dynamic_img_size": False, "norm": "imagenet", "bs": 32, "est_min": 1.1},
    {"key": "cnxs_full_f0",      "path_hints": ["an2dl-r7-cnxs-s01"], "ckpt": "model_fold0.pt", "orig_npy": "test_fold0.npy",
     "backbone": "convnext_small.fb_in22k_ft_in1k", "img_size": 320, "crop_fraction": 1.0,  "dynamic_img_size": False, "norm": "imagenet", "bs": 32, "est_min": 1.0},
    {"key": "cnxs_full_f1",      "path_hints": ["an2dl-r7-cnxs-s01"], "ckpt": "model_fold1.pt", "orig_npy": "test_fold1.npy",
     "backbone": "convnext_small.fb_in22k_ft_in1k", "img_size": 320, "crop_fraction": 1.0,  "dynamic_img_size": False, "norm": "imagenet", "bs": 32, "est_min": 1.0},
    {"key": "cnxs_full_f2",      "path_hints": ["an2dl-r7c0-cnxs-s23"], "ckpt": "model_fold2.pt", "orig_npy": "test_fold2.npy",
     "backbone": "convnext_small.fb_in22k_ft_in1k", "img_size": 320, "crop_fraction": 1.0,  "dynamic_img_size": False, "norm": "imagenet", "bs": 32, "est_min": 1.0},
    {"key": "cnxs_full_f3",      "path_hints": ["an2dl-r7c0-cnxs-s23"], "ckpt": "model_fold3.pt", "orig_npy": "test_fold3.npy",
     "backbone": "convnext_small.fb_in22k_ft_in1k", "img_size": 320, "crop_fraction": 1.0,  "dynamic_img_size": False, "norm": "imagenet", "bs": 32, "est_min": 1.0},
    {"key": "cnxs_bal_f0",       "path_hints": ["an2dl-r8-cnxs-crop-balanced"], "ckpt": "model_fold0.pt", "orig_npy": "test_fold0.npy",
     "backbone": "convnext_small.fb_in22k_ft_in1k", "img_size": 320, "crop_fraction": 0.75, "dynamic_img_size": False, "norm": "imagenet", "bs": 32, "est_min": 1.0},
    {"key": "cnxs_bal_f1",       "path_hints": ["an2dl-r8-cnxs-crop-balanced"], "ckpt": "model_fold1.pt", "orig_npy": "test_fold1.npy",
     "backbone": "convnext_small.fb_in22k_ft_in1k", "img_size": 320, "crop_fraction": 0.75, "dynamic_img_size": False, "norm": "imagenet", "bs": 32, "est_min": 1.0},
]

assert GPU_HOURS_AVAILABLE > 0.1 and TTA_VIEWS in (4, 8)
HARD_GUARD_HOURS = min(max(0.05, float(GPU_HOURS_AVAILABLE) - 0.08), 11.5)
print(f"Configured GPU_HOURS_AVAILABLE={GPU_HOURS_AVAILABLE:.2f} h -> hard wall-time guard={HARD_GUARD_HOURS:.2f} h | TTA_VIEWS={TTA_VIEWS}")
'''

PREFLIGHT_CELL = '''from pathlib import Path
import pandas as pd
import torch

errors = []
n_gpu = torch.cuda.device_count()
if n_gpu < 1:
    errors.append("Need at least 1 GPU (select Settings -> Accelerator -> GPU T4 x2).")
else:
    names = [torch.cuda.get_device_name(i) for i in range(n_gpu)]
    print(f"[OK] GPUs ({n_gpu}): {names}")

def find_one(filename):
    hits = sorted(Path("/kaggle/input").rglob(filename))
    return hits[0] if hits else None

perm_csv = find_one("rgb_perm_flagged.csv")
sample_csv = find_one("sample_submission.csv")
if perm_csv is None:
    errors.append("Missing rgb_perm_flagged.csv under /kaggle/input. Fix: Add Input -> youssefrabie22/an2dl-teacher-ab25 (v2).")
else:
    perm_df = pd.read_csv(perm_csv, dtype={"id": str, "restore_perm": str})
    print(f"[OK] Found rgb_perm_flagged.csv: {perm_csv} ({len(perm_df)} flagged test rows)")

if sample_csv is None:
    errors.append("Missing sample_submission.csv under /kaggle/input. Fix: Add Input -> mohabahmedbahnassy/my-dataset.")
else:
    sample_df = pd.read_csv(sample_csv, dtype={"id": str})
    test_dir = sample_csv.parent / "test"
    if not (test_dir / f"{sample_df['id'].iloc[0]}.png").is_file():
        errors.append(f"Missing test PNGs under {test_dir}.")
    else:
        print(f"[OK] Found test PNG folder: {test_dir} ({len(sample_df)} total test rows)")

# Scan /kaggle/input for all attached checkpoints in MODELS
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
        entry = dict(spec, ckpt_path=str(ckpt_p), orig_npy_path=str(orig_p) if orig_p.is_file() else None)
        RESOLVED.append(entry)
        print(f"  [FOUND] {spec['key']:20s} -> {ckpt_p}")
    else:
        print(f"  [SKIP ] {spec['key']:20s} (not attached)")

if not RESOLVED:
    errors.append("No matching model checkpoints (.pt) found under /kaggle/input! Attach the kernel outputs you want to score.")

if errors:
    raise RuntimeError("PREFLIGHT FAILED:\\n" + "\\n".join(f"  - {e}" for e in errors))

scale_tta = TTA_VIEWS / 4.0
est_total_min = 1.5 + sum(m["est_min"] * scale_tta for m in RESOLVED) * (2.0 / max(1, n_gpu))
print(f"\\n[OK] Preflight passed: {len(RESOLVED)} checkpoints ready | est total ~{est_total_min:.1f} min ({est_total_min/60:.2f} h) | hard guard {HARD_GUARD_HOURS:.2f} h")
'''

INFER_SCRIPT = '''"""Multi-GPU D4/D8 TTA inference on ONLY the 4,804 un-permuted flagged test images.
Uses each model's exact training preprocessing, runs a 32-row clean-image sanity check
against each model's saved original predictions, saves each model's .npy immediately,
and enforces a synchronized hard wall-time guard."""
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


def decode_unperm(test_dir: Path, ids, perms):
    out = np.empty((len(ids), 256, 256, 3), dtype=np.uint8)
    def rd(i):
        with Image.open(test_dir / f"{ids[i]}.png") as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        if perms is not None:
            p = perms[i]
            arr = arr[:, :, p]
        out[i] = arr
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(rd, range(len(ids)), chunksize=64))
    return out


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
    perm_df = pd.read_csv(cfg["perm_csv"], dtype={"id": str, "restore_perm": str})
    sample_df = pd.read_csv(cfg["sample_csv"], dtype={"id": str})
    id_to_row = {tid: i for i, tid in enumerate(sample_df["id"])}
    flagged_rows = np.array([id_to_row[tid] for tid in perm_df["id"]], dtype=np.int64)
    flagged_set = set(flagged_rows.tolist())
    clean_rows = np.array([i for i in range(len(sample_df)) if i not in flagged_set][:32], dtype=np.int64)

    cache_path = Path("/kaggle/tmp_unperm.npy")
    clean_cache = Path("/kaggle/tmp_clean32.npy")
    if rank == 0:
        t0 = time.time()
        test_dir = Path(cfg["sample_csv"]).parent / "test"
        perms = perm_df[["p0", "p1", "p2"]].to_numpy(dtype=np.int64)
        X_unperm = decode_unperm(test_dir, perm_df["id"].tolist(), perms)
        X_clean = decode_unperm(test_dir, sample_df["id"].iloc[clean_rows].tolist(), None)
        np.save(cache_path, X_unperm)
        np.save(clean_cache, X_clean)
        perm_df[["id", "obs_perm", "restore_perm", "delta_ll", "margin_2nd"]].to_csv(out_dir / "unperm_ids.csv", index=False)
        log(f"[rank0] Decoded & un-permuted {len(X_unperm)} flagged + 32 clean images in {time.time()-t0:.1f}s")
    if world_size > 1:
        dist.barrier()

    X_unperm = np.load(cache_path, mmap_mode="r")
    X_clean = np.load(clean_cache, mmap_mode="r")
    n_fl = len(X_unperm)
    half = n_fl // world_size
    start_i = rank * half
    end_i = n_fl if rank == world_size - 1 else (rank + 1) * half
    my_idx = np.arange(start_i, end_i)

    manifest = []
    for spec in cfg["models"]:
        # Synchronized wall-time guard check BEFORE starting this model
        elapsed = time.time() - t_nb_start
        est_sec = float(spec["est_min"]) * 60.0 * (tta_views / 4.0) * (2.0 / max(1, world_size))
        stop_flag = 1 if (elapsed >= hard_guard_sec or (len(manifest) > 0 and elapsed + est_sec * 0.85 > hard_guard_sec)) else 0
        stop_t = torch.tensor([stop_flag], device=dev)
        if world_size > 1:
            dist.broadcast(stop_t, src=0)
        if int(stop_t.item()) == 1:
            if rank == 0:
                log(f"[rank0] HARD GUARD HIT ({elapsed/60:.1f}m / {hard_guard_sec/60:.1f}m) before {spec['key']}; stopping cleanly with {len(manifest)} models saved.")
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

        # 32-row clean sanity check on rank 0 against original saved .npy (verifies exact preprocessing!)
        sanity_agree, sanity_mad = None, None
        if rank == 0 and spec.get("orig_npy_path"):
            p_cl = predict_subset(X_clean, np.arange(len(clean_rows)))
            p_orig_all = np.load(spec["orig_npy_path"], allow_pickle=False)
            p_orig_cl = p_orig_all[clean_rows]
            sanity_agree = float((p_cl.argmax(1) == p_orig_cl.argmax(1)).mean())
            sanity_mad = float(np.abs(p_cl - p_orig_cl).mean())

        # Parallel D4/D8 TTA across GPUs on the 4,804 un-permuted flagged rows
        part = predict_subset(X_unperm, my_idx)
        part_p = out_dir / f"_part_{spec['key']}_r{rank}.npy"
        np.save(part_p, part)
        if world_size > 1:
            dist.barrier()

        if rank == 0:
            preds = np.concatenate([np.load(out_dir / f"_part_{spec['key']}_r{r}.npy") for r in range(world_size)], axis=0)
            for r in range(world_size):
                (out_dir / f"_part_{spec['key']}_r{r}.npy").unlink(missing_ok=True)
            assert preds.shape == (n_fl, 10) and np.isfinite(preds).all() and (preds >= 0).all()
            preds = (preds / preds.sum(axis=1, keepdims=True)).astype(np.float32)
            out_npy = out_dir / f"unperm_{spec['key']}.npy"
            np.save(out_npy, preds)

            flip_rate = None
            if spec.get("orig_npy_path"):
                p_orig_fl = np.load(spec["orig_npy_path"], allow_pickle=False)[flagged_rows]
                flip_rate = float((preds.argmax(1) != p_orig_fl.argmax(1)).mean())

            rec = {
                "key": spec["key"],
                "backbone": spec["backbone"],
                "img_size": S,
                "crop_fraction": crop_frac,
                "norm": spec["norm"],
                "tta_views": tta_views,
                "seconds": round(time.time() - t_m, 1),
                "elapsed_min": round((time.time() - t_nb_start) / 60.0, 2),
                "c0_share": round(float((preds.argmax(1) == 0).mean()), 4),
                "mean_maxp": round(float(preds.max(1).mean()), 4),
                "sanity32_agree": None if sanity_agree is None else round(sanity_agree, 4),
                "sanity32_mad": None if sanity_mad is None else round(sanity_mad, 4),
                "flagged_flip_rate": None if flip_rate is None else round(flip_rate, 4),
                "file": out_npy.name,
            }
            manifest.append(rec)
            (out_dir / "unperm_manifest.json").write_text(json.dumps(manifest, indent=2) + "\\n")
            log(
                f"[rank0] SAVED {out_npy.name} in {rec['seconds']}s (elapsed={rec['elapsed_min']}m) | "
                f"c0={rec['c0_share']:.2%} maxp={rec['mean_maxp']:.4f} | "
                f"sanity32={rec['sanity32_agree']} (mad={rec['sanity32_mad']}) | flips={rec['flagged_flip_rate']}"
            )

        del model, sd
        torch.cuda.empty_cache()

    if rank == 0:
        log(f"[rank0] ALL DONE: saved {len(manifest)}/{len(cfg['models'])} models in {(time.time()-t_nb_start)/60:.1f} min | exit=0")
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
    "perm_csv": str(perm_csv),
    "sample_csv": str(sample_csv),
    "models": RESOLVED,
}
cmd = [
    sys.executable, "-m", "torch.distributed.run",
    "--standalone", f"--nproc_per_node={max(1, n_gpu)}",
    "infer_unpermute.py",
]
env = dict(os.environ, INFER_CFG=json.dumps(INFER_CFG), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
subprocess.run(cmd, env=env, check=True)
'''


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
            "# AN2DL — Un-Permuted RGB Inference on 4,804 Flagged Test Images (D4 TTA)\n\n"
            "- **Goal:** Re-score ONLY the `4,804` RGB-permuted test images (`rgb_perm_flagged.csv`) after applying each image's exact inverse channel permutation `restore_perm`, using every attached saved checkpoint with its **exact training preprocessing**.\n"
            "- **Priority order:** 4 core ViTs (`EVA-02-Base crop75 v2`, `EVA-02-Base full s44`, `EVA-02-Base crop75 s43`, `DINOv2-Large crop75`) → teammate ViTs (if attached: `DINOv2-L 22ep`, `DINOv2-L 11ep`, `EVA-02-Large`, `DINOv3-Large`) → 10 CNN checkpoints (`EffV2M crop x4`, `CNX-S full x4`, `CNX-S bal crop x2`).\n"
            "- **Safety:** Zero Internet needed (`pretrained=False`); runs a 32-image clean-row sanity check per model against original predictions; saves each `unperm_<model>.npy` immediately; enforces a synchronized hard wall-time guard derived from `GPU_HOURS_AVAILABLE`."
        ),
        nbf.v4.new_markdown_cell("### Step 1 — Configure GPU Budget, TTA Views & Model Registry\nEdit `GPU_HOURS_AVAILABLE` to match your remaining quota (default `1.0 h`; ~30 min runs all 4 core ViTs + 10 CNNs with D4 TTA on T4×2)."),
        nbf.v4.new_code_cell(CONFIG_CELL),
        nbf.v4.new_markdown_cell("### Step 2 — Preflight Check (GPUs, `rgb_perm_flagged.csv`, PNGs & Attached Checkpoints)\nFinds `rgb_perm_flagged.csv` and `test/*.png` via glob and lists every attached `.pt` checkpoint under `/kaggle/input`."),
        nbf.v4.new_code_cell(PREFLIGHT_CELL),
        nbf.v4.new_markdown_cell("### Step 3 — Write Multi-GPU Un-Permuted Inference Engine (`infer_unpermute.py`)\nDecodes only the 4,804 flagged images + 32 clean sanity images, runs each attached checkpoint with exact training preprocessing + D4 TTA, saves `unperm_<key>.npy` immediately, and stops cleanly before the wall-time guard."),
        nbf.v4.new_code_cell("%%writefile infer_unpermute.py\n" + INFER_SCRIPT),
        nbf.v4.new_markdown_cell("### Step 4 — Launch Parallel Inference Across Attached Checkpoints"),
        nbf.v4.new_code_cell(RUNNER_CELL),
    ]
    out_path = OUT_DIR / "unpermute-infer.ipynb"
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


if __name__ == "__main__":
    main()
