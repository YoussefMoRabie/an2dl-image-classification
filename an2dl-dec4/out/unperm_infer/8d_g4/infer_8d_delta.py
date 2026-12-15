"""Two-phase multi-GPU D4 TTA inference:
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
            (out_dir / f"{prefix}_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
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
