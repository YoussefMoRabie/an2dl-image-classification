"""Multi-GPU D4/D8 TTA inference on ONLY the 4,804 un-permuted flagged test images.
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
            (out_dir / "unperm_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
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
