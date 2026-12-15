#!/usr/bin/env python3
"""Build Mohab's final Dec 8 Kaggle T4x2 notebooks (eva02l.ipynb & dinov2l-e22.ipynb)
and syntax-verify every code cell."""
import ast
import json
from pathlib import Path
import nbformat as nbf

OUT_DIR = Path("artifacts/final/mohab")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_SCRIPT = '''"""AN2DL 26/27 big ViT DDP trainer (2x T4) for Mohab's final runs.
Uses group-debiased 1/group_size weights, AB_25+r8 consensus soft targets (>= 0.85),
central 75% crop, LLRD, CPU-offloaded EMA, timed DDP/VRAM smoke check, wall-time guard,
and parallel Dihedral-8 TTA.
"""
import json
import math
import os
import re
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
import timm
from timm.data import resolve_model_data_config
from timm.optim import param_groups_layer_decay
from timm.utils import ModelEmaV2

CACHE = Path("/kaggle/tmp_cache")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def find_file(name):
    matches = sorted(Path("/kaggle/input").rglob(name))
    if not matches:
        raise FileNotFoundError(f"Could not find {name} anywhere under /kaggle/input")
    return matches[0]


def center_crop(images, fraction):
    if fraction >= 0.999:
        return images
    side = images.shape[-1]
    crop = 2 * round(side * fraction / 2)
    start = (side - crop) // 2
    return images[..., start:start + crop, start:start + crop]


def hue_rotate(x, ang):
    M = torch.tensor(
        [[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]],
        device=x.device, dtype=x.dtype,
    )
    Minv = torch.linalg.inv(M)
    yiq = torch.einsum("ij,bjhw->bihw", M, x)
    c, s = torch.cos(ang).view(-1, 1, 1), torch.sin(ang).view(-1, 1, 1)
    i2 = yiq[:, 1] * c - yiq[:, 2] * s
    q2 = yiq[:, 1] * s + yiq[:, 2] * c
    yiq = torch.stack([yiq[:, 0], i2, q2], 1)
    return torch.einsum("ij,bjhw->bihw", Minv, yiq)


def gauss_blur(x, sig):
    ks = 2 * int(math.ceil(2.5 * sig)) + 1
    ax = torch.arange(ks, device=x.device, dtype=x.dtype) - ks // 2
    g = torch.exp(-(ax ** 2) / (2 * sig ** 2))
    g = g / g.sum()
    p = ks // 2
    xb = F.conv2d(F.pad(x, (p, p, 0, 0), mode="reflect"), g.view(1, 1, 1, ks).repeat(3, 1, 1, 1), groups=3)
    return F.conv2d(F.pad(xb, (0, 0, p, p), mode="reflect"), g.view(1, 1, ks, 1).repeat(3, 1, 1, 1), groups=3)


def photometric(x, cfg):
    B = x.shape[0]
    dev = x.device
    hp = cfg.get("hue_p", 0.5)
    if hp > 0:
        m = (torch.rand(B, device=dev) < hp).float()
        ang = (torch.rand(B, device=dev) * 2 - 1) * math.pi * m
        x = hue_rotate(x, ang)
    sat = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * cfg.get("sat_aug", 0.3)
    gray = x.mean(1, keepdim=True)
    x = gray + (x - gray) * sat
    bp = cfg["blur_p"]
    if bp > 0:
        for sig in (0.6, 1.0, 1.6):
            m = torch.rand(B, device=dev) < bp / 3
            if m.any():
                x = x.clone()
                x[m] = gauss_blur(x[m], sig)
    c = cfg["color_aug"]
    if c > 0:
        gain = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * c
        chan = 1 + (torch.rand(B, 3, 1, 1, device=dev) * 2 - 1) * c * 0.3
        ped = (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * cfg.get("pedestal", 0.06)
        gamma = torch.exp((torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * c)
        x = (x.clamp(1e-4, 1) ** gamma) * gain * chan + ped
    noise = torch.rand(B, 1, 1, 1, device=dev) * cfg.get("noise", 0.02)
    x = x + torch.randn_like(x) * noise
    return x.clamp(0, 1)


def gpu_augment(x, cfg):
    B = x.shape[0]
    dev = x.device
    k = np.random.randint(4)
    x = torch.rot90(x, k, dims=(2, 3))
    if np.random.rand() < 0.5:
        x = torch.flip(x, dims=(3,))
    if cfg["rot_aug"]:
        ang = (torch.rand(B, device=dev) * 2 - 1) * math.pi
        scale = 1.0 / (0.9 + torch.rand(B, device=dev) * 0.2)
        tx = (torch.rand(B, device=dev) * 2 - 1) * 0.06
        ty = (torch.rand(B, device=dev) * 2 - 1) * 0.06
        cos, sin = torch.cos(ang) * scale, torch.sin(ang) * scale
        theta = torch.stack(
            [torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1
        )
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    return photometric(x, cfg)


def mix_batch(x, y):
    B = x.shape[0]
    perm = torch.randperm(B, device=x.device)
    if np.random.rand() < 0.5:
        lam = float(np.random.beta(0.4, 0.4))
        x = lam * x + (1 - lam) * x[perm]
    else:
        lam = float(np.random.beta(1.0, 1.0))
        H, W = x.shape[2:]
        r = math.sqrt(1 - lam)
        ch, cw = int(H * r), int(W * r)
        cy, cx = np.random.randint(H), np.random.randint(W)
        y1, y2 = max(cy - ch // 2, 0), min(cy + ch // 2, H)
        x1, x2 = max(cx - cw // 2, 0), min(cx + cw // 2, W)
        x = x.clone()
        x[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
        lam = 1 - (y2 - y1) * (x2 - x1) / (H * W)
    y = lam * y + (1 - lam) * y[perm]
    return x, y


def build_model(cfg):
    candidates = [cfg["backbone"], *cfg.get("fallback_backbones", [])]
    errors = []
    for name in candidates:
        base_kwargs = {"pretrained": True, "num_classes": 10, "drop_path_rate": cfg["drop_path"]}
        attempts = []
        if cfg.get("dynamic_img_size"):
            attempts.append({**base_kwargs, "img_size": cfg["img_size"], "dynamic_img_size": True})
            attempts.append({**base_kwargs, "img_size": cfg["img_size"]})
        elif cfg.get("set_img_size"):
            attempts.append({**base_kwargs, "img_size": cfg["img_size"]})
            attempts.append({**base_kwargs, "img_size": cfg["img_size"], "dynamic_img_size": True})
        else:
            attempts.append(base_kwargs)
        for kwargs in attempts:
            try:
                model = timm.create_model(name, **kwargs)
                return name, model
            except Exception as exc:
                errors.append(f"{name}({list(kwargs.keys())}): {exc!r}")
    raise RuntimeError(f"Failed to load any of {candidates} in timm {timm.__version__}: " + " | ".join(errors))


def build_optimizer(model, cfg):
    cls = model.get_classifier()
    head_ids = {id(p) for p in cls.parameters()} if cls is not None else set()
    no_decay = set(model.no_weight_decay()) if hasattr(model, "no_weight_decay") else set()
    groups = []
    used_fallback = False
    try:
        raw_groups = param_groups_layer_decay(
            model, weight_decay=cfg["weight_decay"], layer_decay=cfg["layer_decay"]
        )
        scales = {round(float(g.get("lr_scale", 1.0)), 6) for g in raw_groups}
        if len(scales) < 3:
            raise ValueError(f"Too few layer scales: {scales}")
        for g in raw_groups:
            lr_scale = float(g.pop("lr_scale", 1.0))
            wd = g.get("weight_decay", cfg["weight_decay"])
            head_p = [p for p in g["params"] if id(p) in head_ids and p.requires_grad]
            body_p = [p for p in g["params"] if id(p) not in head_ids and p.requires_grad]
            if body_p:
                groups.append({"params": body_p, "lr": cfg["lr"] * lr_scale, "weight_decay": wd})
            if head_p:
                groups.append({"params": head_p, "lr": cfg["lr"] * cfg["head_lr_mult"], "weight_decay": wd})
    except Exception:
        used_fallback = True
        groups = []
        n_blocks = len(model.blocks) if hasattr(model, "blocks") else 24
        buckets = {}
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            wd = 0.0 if (p.ndim <= 1 or name.endswith(".bias") or name in no_decay) else cfg["weight_decay"]
            if id(p) in head_ids:
                lr = cfg["lr"] * cfg["head_lr_mult"]
            else:
                m = re.search(r"blocks\\.(\\d+)\\.", name)
                if m:
                    layer_id = int(m.group(1)) + 1
                elif any(k in name for k in ("patch_embed", "pos_embed", "cls_token", "reg_token")):
                    layer_id = 0
                else:
                    layer_id = n_blocks + 1
                lr = cfg["lr"] * (cfg["layer_decay"] ** (n_blocks + 1 - layer_id))
            buckets.setdefault((lr, wd), []).append(p)
        for (lr, wd), params in buckets.items():
            groups.append({"params": params, "lr": lr, "weight_decay": wd})
    return torch.optim.AdamW(groups), used_fallback


def main():
    t_session = time.time()
    cfg = json.loads(os.environ["RUN_CFG"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    torch.cuda.set_device(local_rank)
    dev = torch.device(f"cuda:{local_rank}")
    if world_size > 1:
        dist.init_process_group(backend="nccl")

    torch.backends.cudnn.benchmark = True
    seed = int(cfg["seed"])
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)

    out_dir = Path("/kaggle/working") / cfg["run_name"]
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        log(f"[rank0] timm={timm.__version__} torch={torch.__version__} world_size={world_size} gpu={torch.cuda.get_device_name(local_rank)}")

    smoke_only = os.environ.get("SMOKE_ONLY", "0") == "1"
    if not smoke_only:
        tl = pd.read_csv(find_file("train_list.csv"))
        assert len(tl) == 3995 and tl["group"].nunique() == 3038

        # Group-debiased weights: 1 / group_size, normalized to mean 1.0 so labeled vs pseudo stays balanced 1:1
        group_sizes = tl.groupby("group")["id"].transform("count").to_numpy(dtype=np.float64)
        w_raw = 1.0 / group_sizes
        w_tr = (w_raw / w_raw.mean()).astype(np.float32)
        y_tr = tl["label"].to_numpy(dtype=np.int64)

        Xtr = np.load(CACHE / "Xtr.npy", mmap_mode="r")
        Xte = np.load(CACHE / "Xte.npy", mmap_mode="r")
        pseudo_data = np.load("/kaggle/working/pseudo_consensus.npz")
        ps_idx = pseudo_data["indices"]
        ps_probs = pseudo_data["probs"].astype(np.float32)
        if rank == 0:
            log(f"[rank0] Xtr={Xtr.shape} Xte={Xte.shape} pseudo_kept={len(ps_idx)} mean_w_tr={w_tr.mean():.4f} min_w={w_tr.min():.4f} max_w={w_tr.max():.4f}")

    # Build model on rank 0 first to avoid parallel HF download race
    if rank == 0:
        chosen_name, model = build_model(cfg)
    if world_size > 1:
        dist.barrier()
    if rank != 0:
        chosen_name, model = build_model(cfg)

    data_cfg = resolve_model_data_config(model)
    mean = torch.tensor(data_cfg["mean"], device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(data_cfg["std"], device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    S = int(cfg["img_size"])
    crop_frac = float(cfg["crop_fraction"])

    if hasattr(model, "set_grad_checkpointing"):
        model.set_grad_checkpointing(True)
    model.to(dev)

    # Probe step to freeze any unused param so DDP find_unused_parameters=False never fails
    model.train()
    with torch.autocast("cuda", dtype=torch.float16):
        dummy_out = model(torch.zeros(2, 3, S, S, device=dev))
        dummy_out.sum().backward()
    unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    for n, p in model.named_parameters():
        if p.requires_grad and p.grad is None:
            p.requires_grad = False
    model.zero_grad(set_to_none=True)
    if rank == 0:
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        log(f"[rank0] model={chosen_name} params={n_params:.1f}M mean={data_cfg['mean']} std={data_cfg['std']} unused_frozen={unused}")

    opt, used_fb = build_optimizer(model, cfg)
    base_lrs = [g["lr"] for g in opt.param_groups]
    if rank == 0:
        log(f"[rank0] optimizer groups={len(base_lrs)} fallback={used_fb} min_lr={min(base_lrs):.2e} max_lr={max(base_lrs):.2e}")

    ema = ModelEmaV2(model, decay=cfg["ema_decay"], device="cpu") if rank == 0 else None
    if world_size > 1:
        ddp_model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
        if int(cfg["grad_accum"]) == 1:
            ddp_model._set_static_graph()
    else:
        ddp_model = model
    scaler = torch.amp.GradScaler("cuda")

    def norm_resize(x):
        if x.shape[-1] != S:
            x = F.interpolate(x, size=(S, S), mode="bicubic", align_corners=False).clamp(0, 1)
        return (x - mean) / std

    if smoke_only:
        # Timed DDP + VRAM + TTA smoke check: 1 warmup + 5 timed optimizer steps, plus 1 warmup + 2 timed D8 TTA batches
        bs_try = int(cfg["per_gpu_bs"])
        ga_try = int(cfg["grad_accum"])
        tta_bs = int(cfg["tta_bs"])
        n_views = int(cfg["tta"])
        views = [(k, f) for f in (False, True) for k in range(4)][:n_views]

        torch.cuda.reset_peak_memory_stats(dev)
        ok_flag = 1
        sec_per_opt_step = None
        sec_per_tta_batch = None
        peak_gb = 0.0
        try:
            def run_one_opt_step():
                opt.zero_grad(set_to_none=True)
                for _g in range(ga_try):
                    sx = torch.rand(bs_try, 3, 256, 256, device=dev)
                    sy = torch.full((bs_try, 10), 0.1, device=dev)
                    sx = gpu_augment(center_crop(sx, crop_frac), cfg)
                    sx, sy = mix_batch(sx, sy)
                    with torch.autocast("cuda", dtype=torch.float16):
                        slogits = ddp_model(norm_resize(sx))
                    sloss = -(sy * F.log_softmax(slogits.float(), dim=1)).sum(dim=1).mean()
                    scaler.scale(sloss / ga_try).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), cfg["grad_clip"])
                scaler.step(opt)
                scaler.update()
                if rank == 0:
                    ema.update(ddp_model.module if world_size > 1 else ddp_model)

            # Warmup step (cuDNN benchmark + allocator warmup)
            run_one_opt_step()
            torch.cuda.synchronize(dev)
            if world_size > 1:
                dist.barrier()

            n_timed_steps = 5
            t_start = time.perf_counter()
            for _ in range(n_timed_steps):
                run_one_opt_step()
            torch.cuda.synchronize(dev)
            if world_size > 1:
                dist.barrier()
            sec_per_opt_step = (time.perf_counter() - t_start) / n_timed_steps

            # Timed D8 TTA check
            model.eval()
            with torch.inference_mode():
                def run_one_tta_batch():
                    tx = center_crop(torch.rand(tta_bs, 3, 256, 256, device=dev), crop_frac)
                    acc = 0
                    for k, fl in views:
                        v = torch.rot90(tx, k, dims=(2, 3))
                        if fl:
                            v = torch.flip(v, dims=(3,))
                        with torch.autocast("cuda", dtype=torch.float16):
                            acc = acc + model(norm_resize(v)).float().softmax(dim=1)
                    return acc

                _ = run_one_tta_batch()
                torch.cuda.synchronize(dev)
                if world_size > 1:
                    dist.barrier()
                n_timed_tta = 2
                t_tta0 = time.perf_counter()
                for _ in range(n_timed_tta):
                    _ = run_one_tta_batch()
                torch.cuda.synchronize(dev)
                if world_size > 1:
                    dist.barrier()
                sec_per_tta_batch = (time.perf_counter() - t_tta0) / n_timed_tta

            peak_gb = torch.cuda.max_memory_allocated(dev) / 1e9
            if rank == 0:
                log(
                    f"[rank0] SMOKE OK bs={bs_try} ga={ga_try} S={S} peak_vram={peak_gb:.2f}GB "
                    f"sec/iter={sec_per_opt_step:.3f}s sec/tta_batch={sec_per_tta_batch:.3f}s"
                )
        except torch.cuda.OutOfMemoryError:
            ok_flag = 0
            torch.cuda.empty_cache()

        flag_t = torch.tensor([ok_flag], device=dev)
        if world_size > 1:
            dist.all_reduce(flag_t, op=dist.ReduceOp.MIN)
        if rank == 0:
            payload = {
                "ok": bool(flag_t.item()),
                "chosen_backbone": chosen_name,
                "per_gpu_bs": bs_try,
                "grad_accum": ga_try,
                "world_size": world_size,
                "peak_vram_gb": round(float(peak_gb), 3),
                "sec_per_opt_step": None if sec_per_opt_step is None else round(float(sec_per_opt_step), 4),
                "sec_per_tta_batch": None if sec_per_tta_batch is None else round(float(sec_per_tta_batch), 4),
            }
            (out_dir / "smoke_result.json").write_text(json.dumps(payload, indent=2) + "\\n")
        if world_size > 1:
            dist.destroy_process_group()
        return

    per_gpu_bs = int(cfg["per_gpu_bs"])
    grad_accum = int(cfg["grad_accum"])
    global_step_bs = per_gpu_bs * world_size * grad_accum
    n_tr = len(tl)
    n_ps_epoch = min(int(n_tr * cfg["pseudo_frac"]), len(ps_idx))
    total_per_epoch = ((n_tr + n_ps_epoch) // global_step_bs) * global_step_bs
    micro_steps_per_epoch = total_per_epoch // (per_gpu_bs * world_size)
    opt_steps_per_epoch = micro_steps_per_epoch // grad_accum
    total_opt_steps = opt_steps_per_epoch * cfg["epochs"]
    warm_opt_steps = opt_steps_per_epoch * cfg["warmup_epochs"]

    ls = float(cfg["label_smoothing"])
    eye = np.eye(10, dtype=np.float32)
    rows = []
    opt_step = 0
    epochs_done = 0

    for ep in range(cfg["epochs"]):
        t0 = time.time()
        ddp_model.train()
        # Deterministic identical epoch list across ranks -> exact equal step count
        rng = np.random.RandomState(seed + 1000 * ep)
        perm = rng.permutation(n_tr)
        items = [("tr", int(i)) for i in perm]
        pi = rng.choice(len(ps_idx), n_ps_epoch, replace=False)
        items += [("ps", int(j)) for j in pi]
        rng.shuffle(items)
        items = items[:total_per_epoch]
        my_items = items[rank::world_size]

        tl_sum, tl_n, skipped = 0.0, 0, 0
        opt.zero_grad(set_to_none=True)

        for ms in range(micro_steps_per_epoch):
            chunk = my_items[ms * per_gpu_bs:(ms + 1) * per_gpu_bs]
            xb = np.stack([Xtr[i] if src == "tr" else Xte[ps_idx[i]] for src, i in chunk])
            yb = np.stack([
                eye[y_tr[i]] * (1.0 - ls) + ls / 10.0 if src == "tr" else ps_probs[i]
                for src, i in chunk
            ])
            wb = np.array([w_tr[i] if src == "tr" else cfg["pseudo_weight"] for src, i in chunk], dtype=np.float32)

            x = torch.from_numpy(xb).to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
            y = torch.from_numpy(yb).to(dev, non_blocking=True)
            w = torch.from_numpy(wb).to(dev, non_blocking=True)

            x = gpu_augment(center_crop(x, crop_frac), cfg)
            if np.random.rand() < cfg["mix_prob"]:
                x, y = mix_batch(x, y)

            is_sync = ((ms + 1) % grad_accum == 0)
            sync_ctx = nullcontext()

            with sync_ctx:
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = ddp_model(norm_resize(x))
                loss_vec = -(y * F.log_softmax(logits.float(), dim=1)).sum(dim=1)
                loss = (loss_vec * w).sum() / w.sum().clamp_min(1e-6)
                scaler.scale(loss / grad_accum).backward()

            tl_sum += float(loss.detach().item()) * len(chunk)
            tl_n += len(chunk)

            if is_sync:
                # Cosine schedule with warmup
                if opt_step < warm_opt_steps:
                    f = (opt_step + 1) / max(1, warm_opt_steps)
                else:
                    prog = (opt_step - warm_opt_steps) / max(1, total_opt_steps - warm_opt_steps)
                    f = max(0.01, 0.5 * (1.0 + math.cos(math.pi * prog)))
                for g, b in zip(opt.param_groups, base_lrs):
                    g["lr"] = b * f

                scale_before = scaler.get_scale()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), cfg["grad_clip"])
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                opt_step += 1

                if scaler.get_scale() < scale_before:
                    skipped += 1
                elif rank == 0:
                    ema.update(ddp_model.module if world_size > 1 else ddp_model)

        ep_time = time.time() - t0
        epochs_done = ep + 1
        if rank == 0:
            avg_loss = tl_sum / max(1, tl_n)
            rows.append({"epoch": ep, "train_loss": avg_loss, "time": ep_time, "skipped_steps": skipped, "lr_max": max(g["lr"] for g in opt.param_groups)})
            log(f"[rank0] ep={ep:02d}/{cfg['epochs']} loss={avg_loss:.4f} time={ep_time:.1f}s skipped={skipped} elapsed={(time.time()-t_session)/3600:.2f}h")

        # Synchronized wall-time guard across both ranks (accounts for elapsed + 1 more epoch buffer if tight)
        elapsed_train = time.time() - t_session
        should_stop = (elapsed_train >= cfg["max_train_seconds"]) or (
            epochs_done < cfg["epochs"] and (elapsed_train + ep_time * 1.05) > cfg["max_train_seconds"] + 120.0
        )
        stop_t = torch.tensor([1 if should_stop else 0], device=dev)
        if world_size > 1:
            dist.broadcast(stop_t, src=0)
        if int(stop_t.item()) == 1:
            if rank == 0:
                log(f"[rank0] hit wall-time guard at epoch {epochs_done}/{cfg['epochs']} (elapsed={elapsed_train/3600:.2f}h, cap={cfg['max_train_seconds']/3600:.2f}h); proceeding to EMA save & D8 TTA")
            break

    # Save EMA weights from rank 0 BEFORE TTA, then load on all ranks for 2-GPU parallel D8 TTA
    ckpt_path = out_dir / f"model_ema_seed{seed}.pt"
    if rank == 0:
        torch.save(ema.module.state_dict(), ckpt_path)
        pd.DataFrame(rows).to_csv(out_dir / f"log_seed{seed}.csv", index=False)
        log(f"[rank0] saved EMA weights to {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.1f} MB)")
    if world_size > 1:
        dist.barrier()

    # Parallel Dihedral-8 TTA across both GPUs
    model.load_state_dict(torch.load(ckpt_path, map_location=dev, weights_only=True))
    eval_model = model
    eval_model.eval()

    n_test = len(Xte)
    half = n_test // world_size
    start_i = rank * half
    end_i = n_test if rank == world_size - 1 else (rank + 1) * half
    my_idx = np.arange(start_i, end_i)
    views = [(k, f) for f in (False, True) for k in range(4)][:int(cfg["tta"])]
    tta_bs = int(cfg["tta_bs"])
    part = np.zeros((len(my_idx), 10), dtype=np.float32)

    t_tta = time.time()
    with torch.inference_mode():
        for s in range(0, len(my_idx), tta_bs):
            xb_np = np.array(Xte[my_idx[s:s + tta_bs]], copy=True)
            xb = torch.from_numpy(xb_np).to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
            xb = center_crop(xb, crop_frac)
            acc = 0
            for k, fl in views:
                v = torch.rot90(xb, k, dims=(2, 3))
                if fl:
                    v = torch.flip(v, dims=(3,))
                with torch.autocast("cuda", dtype=torch.float16):
                    acc = acc + eval_model(norm_resize(v)).float().softmax(dim=1)
            part[s:s + len(xb)] = (acc / len(views)).cpu().numpy()

    part_path = out_dir / f"_tta_rank{rank}.npy"
    np.save(part_path, part)
    if world_size > 1:
        dist.barrier()

    if rank == 0:
        preds = np.concatenate([np.load(out_dir / f"_tta_rank{r}.npy") for r in range(world_size)], axis=0)
        for r in range(world_size):
            (out_dir / f"_tta_rank{r}.npy").unlink(missing_ok=True)
        assert preds.shape == (n_test, 10) and np.isfinite(preds).all() and (preds >= 0).all()
        preds = (preds / preds.sum(axis=1, keepdims=True)).astype(np.float32)
        np.save(out_dir / f"test_seed{seed}.npy", preds)

        cfg_out = dict(cfg)
        cfg_out["chosen_backbone"] = chosen_name
        cfg_out["epochs_completed"] = epochs_done
        cfg_out["pseudo_kept"] = int(len(ps_idx))
        cfg_out["tta_seconds"] = round(time.time() - t_tta, 1)
        cfg_out["total_seconds"] = round(time.time() - t_session, 1)
        (out_dir / "cfg.json").write_text(json.dumps(cfg_out, indent=2) + "\\n")
        log(f"[rank0] TTA done in {time.time()-t_tta:.1f}s | total={(time.time()-t_session)/3600:.2f}h | RUN COMPLETE exit=0")

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
'''


PREFLIGHT_CODE = '''import urllib.request
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import torch

CET = timezone(timedelta(hours=1))
now_cet = datetime.now(timezone.utc).astimezone(CET)
print(f"Current time: {now_cet.strftime('%Y-%m-%d %H:%M:%S CET')} (target finish <= 2026-12-08 19:30 CET; hard deadline 20:00 CET)")

errors = []

# 1. Check 2x Tesla T4 GPUs
n_gpu = torch.cuda.device_count()
if n_gpu < 2:
    errors.append(f"Need 2 GPUs (GPU T4 x2), found {n_gpu}. Fix: Settings -> Accelerator -> GPU T4 x2.")
else:
    names = [torch.cuda.get_device_name(i) for i in range(n_gpu)]
    vrams = [torch.cuda.get_device_properties(i).total_memory / 1e9 for i in range(n_gpu)]
    print(f"[OK] GPUs ({n_gpu}): {names}, VRAM={[round(v, 1) for v in vrams]} GB")
    if min(vrams) < 14.0:
        errors.append(f"GPU VRAM too low ({vrams}); select GPU T4 x2 (15 GB each).")

# 2. Check Internet connection (needed to download pretrained timm weights from Hugging Face)
try:
    req = urllib.request.Request("https://huggingface.co", method="HEAD")
    with urllib.request.urlopen(req, timeout=10) as resp:
        print(f"[OK] Internet reachable (huggingface.co HTTP {resp.status})")
except Exception as exc:
    errors.append(f"Internet check failed ({exc}). Fix: Settings -> Internet -> ON.")

# 3. Glob-search /kaggle/input for all required files (independent of folder names)
def find_one(filename):
    hits = sorted(Path("/kaggle/input").rglob(filename))
    return hits[0] if hits else None

REQUIRED = {
    "train_list.csv": "Add Input -> mohabahmedbahnassy/an2dl-meta",
    "pseudo_r8.npy": "Add Input -> mohabahmedbahnassy/an2dl-meta",
    "pseudo_ab25_consensus.npz": "Add Input -> youssefrabie22/an2dl-mohab-teacher",
    "sample_submission.csv": "Add Input -> mohabahmedbahnassy/my-dataset",
}
FOUND = {}
for fname, hint in REQUIRED.items():
    p = find_one(fname)
    if p is None:
        errors.append(f"Missing {fname} under /kaggle/input. Fix: {hint}.")
    else:
        FOUND[fname] = p
        print(f"[OK] Found {fname}: {p}")

# Optional: full unboosted AB_25 probabilities for post-run agreement check
ab25_full = find_one("ab25_unboosted_probs.npy")
if ab25_full is not None:
    FOUND["ab25_unboosted_probs.npy"] = ab25_full
    print(f"[OK] Found ab25_unboosted_probs.npy: {ab25_full}")

# 4. Verify row counts, teacher integrity, and train/test PNG folders
if "train_list.csv" in FOUND and "sample_submission.csv" in FOUND:
    tl_chk = pd.read_csv(FOUND["train_list.csv"])
    sub_chk = pd.read_csv(FOUND["sample_submission.csv"], dtype={"id": str})
    data_root = FOUND["sample_submission.csv"].parent
    tr_sample = data_root / "train" / f"{tl_chk['id'].iloc[0]}.png"
    te_sample = data_root / "test" / f"{sub_chk['id'].iloc[0]}.png"
    if not tr_sample.is_file():
        errors.append(f"Missing training image {tr_sample}. Check mohabahmedbahnassy/my-dataset.")
    if not te_sample.is_file():
        errors.append(f"Missing test image {te_sample}. Check mohabahmedbahnassy/my-dataset.")
    if len(tl_chk) != 3995 or len(sub_chk) != 14736:
        errors.append(f"Unexpected row counts: train_list={len(tl_chk)} (expected 3995), sample={len(sub_chk)} (expected 14736).")
    if tr_sample.is_file() and te_sample.is_file():
        print(f"[OK] Verified train/test PNG folders under {data_root} (train={len(tl_chk)}, test={len(sub_chk)})")

if "pseudo_ab25_consensus.npz" in FOUND:
    npz = np.load(FOUND["pseudo_ab25_consensus.npz"])
    idx_chk, probs_chk = npz["indices"], npz["probs"]
    if len(idx_chk) != 11184 or probs_chk.shape != (11184, 10) or not np.isfinite(probs_chk).all():
        errors.append(f"Unexpected teacher file shapes: indices={idx_chk.shape}, probs={probs_chk.shape}")
    else:
        print(f"[OK] Verified AB_25 consensus teacher: {len(idx_chk)}/14736 rows ({len(idx_chk)/14736:.2%}), min_conf={probs_chk.max(1).min():.4f}")

if errors:
    msg = "\\n".join(f"  - {e}" for e in errors)
    raise RuntimeError(f"PREFLIGHT CHECK FAILED — fix before running:\\n{msg}")

print("\\nALL PREFLIGHT CHECKS PASSED! Proceeding to timed smoke test & training.")
'''


def make_runner_cell(run_cfg: dict) -> str:
    seed = run_cfg["seed"]
    return f'''import json, math, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

T_NB_START = time.time()
CET = timezone(timedelta(hours=1))
DEADLINE_UTC = datetime(2026, 12, 8, 19, 0, 0, tzinfo=timezone.utc)        # 2026-12-08 20:00 CET
TARGET_FINISH_UTC = DEADLINE_UTC - timedelta(minutes=30)                  # 2026-12-08 19:30 CET (>=30m margin)
KAGGLE_SESSION_CAP_SEC = int(11.5 * 3600)                                 # 11.5h cap (30m margin under 12h limit)

RUN = {repr(run_cfg)}

train_list_path = FOUND["train_list.csv"]
sample_path = FOUND["sample_submission.csv"]
r8_path = FOUND["pseudo_r8.npy"]
teacher_path = FOUND["pseudo_ab25_consensus.npz"]

tl = pd.read_csv(train_list_path)
sample = pd.read_csv(sample_path, dtype={{"id": str}})
assert len(tl) == 3995 and tl["group"].nunique() == 3038
assert len(sample) == 14736 and list(sample.columns) == ["id", "label"] and sample["id"].is_unique

# Load pre-built AB_25 + r8 consensus pseudo-labels (AB_25 unboosted soft targets, argmax agree & conf >= 0.85)
npz = np.load(teacher_path)
indices = npz["indices"].astype(np.int64)
probs = npz["probs"].astype(np.float32)
assert indices.shape == (11184,) and probs.shape == (11184, 10)
assert np.isfinite(probs).all() and (probs >= 0).all() and np.allclose(probs.sum(1), 1.0, atol=1e-4)
assert probs.max(1).min() >= 0.85 - 1e-5
np.savez("/kaggle/working/pseudo_consensus.npz", indices=indices, probs=probs)
print(
    f"Loaded AB_25+r8 consensus teacher: {{len(indices)}} / {{len(sample)}} rows "
    f"({{len(indices)/len(sample):.2%}}, c0={{(probs.argmax(1)==0).mean():.2%}})",
    flush=True,
)

# Also load unsharpened r8 (and optional full AB_25) for post-run agreement reporting
p8_raw = np.load(r8_path, allow_pickle=False).astype(np.float64)
p8 = np.sqrt(np.clip(p8_raw, 0, None))
p8 /= p8.sum(axis=1, keepdims=True)
p_ab25 = None
if "ab25_unboosted_probs.npy" in FOUND:
    p_ab25 = np.load(FOUND["ab25_unboosted_probs.npy"], allow_pickle=False).astype(np.float64)

# Step 3A: Timed pre-decode DDP + VRAM + speed smoke test (auto-falls back on OOM)
cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2", "train_big_vit.py"]
smoke_file = Path("/kaggle/working") / RUN["run_name"] / "smoke_result.json"
smoke_info = None
for bs_cand, ga_cand in [(RUN["per_gpu_bs"], RUN["grad_accum"]), (8, 2), (4, 4)]:
    RUN["per_gpu_bs"] = bs_cand
    RUN["grad_accum"] = ga_cand
    smoke_file.unlink(missing_ok=True)
    env_smoke = dict(os.environ, RUN_CFG=json.dumps(RUN), SMOKE_ONLY="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    rc = subprocess.run(cmd, env=env_smoke).returncode
    if rc == 0 and smoke_file.exists():
        info = json.loads(smoke_file.read_text())
        if info.get("ok"):
            smoke_info = info
            print(f"Smoke test PASSED: {{json.dumps(info)}}", flush=True)
            break
        print(f"OOM at per_gpu_bs={{bs_cand}}, retrying smaller batch...", flush=True)
        continue
    raise RuntimeError(f"Smoke check failed with exit code {{rc}}")
if smoke_info is None:
    raise RuntimeError("OOM at all candidate batch sizes (16/1, 8/2, 4/4)")

# Project exact total runtime from measured sec/iter & sec/tta_batch, and fail fast if it won't finish by deadline
ws = int(smoke_info["world_size"])
global_step_bs = int(RUN["per_gpu_bs"]) * ws * int(RUN["grad_accum"])
n_tr = len(tl)
n_ps_epoch = min(int(n_tr * RUN["pseudo_frac"]), len(indices))
total_per_epoch = ((n_tr + n_ps_epoch) // global_step_bs) * global_step_bs
opt_steps_per_epoch = total_per_epoch // global_step_bs

sec_per_iter = float(smoke_info["sec_per_opt_step"])
sec_per_tta_batch = float(smoke_info["sec_per_tta_batch"])
est_ep_sec = sec_per_iter * opt_steps_per_epoch * 1.06          # +6% buffer for memmap/CPU indexing
est_train_sec = est_ep_sec * int(RUN["epochs"])
tta_batches_per_gpu = math.ceil((len(sample) / ws) / int(RUN["tta_bs"]))
est_tta_sec = sec_per_tta_batch * tta_batches_per_gpu * 1.10    # +10% buffer for H2D + merge
est_decode_sec = 420.0                                          # ~7 min PNG decode
est_misc_sec = 180.0                                            # ~3 min EMA save + overhead
est_remaining_sec = est_decode_sec + est_train_sec + est_tta_sec + est_misc_sec
elapsed_so_far = time.time() - T_NB_START
est_session_total_sec = elapsed_so_far + est_remaining_sec

now_utc = datetime.now(timezone.utc)
est_finish_utc = now_utc + timedelta(seconds=est_remaining_sec)
now_cet = now_utc.astimezone(CET)
est_finish_cet = est_finish_utc.astimezone(CET)

print("\\n=== TIMING PROJECTION (from measured GPU smoke test) ===", flush=True)
print(f"  Backbone             : {{smoke_info['chosen_backbone']}} (img_size={{RUN['img_size']}}, bs={{RUN['per_gpu_bs']}}x{{ws}}x{{RUN['grad_accum']}})", flush=True)
print(f"  Peak VRAM / GPU      : {{smoke_info['peak_vram_gb']:.2f}} GB", flush=True)
print(f"  Measured sec/iter    : {{sec_per_iter:.3f}} s  ({{opt_steps_per_epoch}} steps/ep -> ~{{est_ep_sec/60:.1f}} min/ep)", flush=True)
print(f"  Projected training   : {{est_train_sec/3600:.2f}} h  ({{RUN['epochs']}} epochs)", flush=True)
print(f"  Projected D8 TTA     : {{est_tta_sec/60:.1f}} min", flush=True)
print(f"  Projected total run  : {{est_session_total_sec/3600:.2f}} h  (Kaggle cap: {{KAGGLE_SESSION_CAP_SEC/3600:.1f}} h)", flush=True)
print(f"  Current / Est finish : {{now_cet.strftime('%H:%M CET')}} -> {{est_finish_cet.strftime('%Y-%m-%d %H:%M CET')}} (target <= 19:30 CET)", flush=True)
print("========================================================\\n", flush=True)

# Fail fast if projected total time exceeds 11.5h session cap OR Dec 8 19:30 CET target deadline
if est_session_total_sec > KAGGLE_SESSION_CAP_SEC:
    avail_tr = max(0.0, KAGGLE_SESSION_CAP_SEC - elapsed_so_far - est_decode_sec - est_tta_sec - est_misc_sec)
    max_ep_fit = int(avail_tr // est_ep_sec)
    raise RuntimeError(
        f"SMOKE TIMING ABORT: Projected total session time ({{est_session_total_sec/3600:.2f}} h) exceeds the 11.5 h Kaggle cap "
        f"(measured {{sec_per_iter:.3f}} s/iter -> {{est_ep_sec/60:.1f}} min/ep). "
        f"Lower RUN['epochs'] to {{max_ep_fit}} and re-run."
    )

if now_utc < DEADLINE_UTC and est_finish_utc > TARGET_FINISH_UTC:
    avail_to_target = (TARGET_FINISH_UTC - now_utc).total_seconds()
    avail_tr = max(0.0, avail_to_target - est_decode_sec - est_tta_sec - est_misc_sec)
    max_ep_fit = int(avail_tr // est_ep_sec)
    raise RuntimeError(
        f"SMOKE DEADLINE ABORT: Projected finish ({{est_finish_cet.strftime('%Y-%m-%d %H:%M CET')}}) misses the 19:30 CET target "
        f"(20:00 CET deadline minus 30 min margin; measured {{sec_per_iter:.3f}} s/iter -> {{est_ep_sec/60:.1f}} min/ep). "
        f"Lower RUN['epochs'] to {{max_ep_fit}} so training + D8 TTA finish cleanly before 19:30 CET."
    )

# Dynamically tighten wall-time guard so training ALWAYS exits in time for EMA save + D8 TTA + >=30m margin
safe_train_cap_session = int(KAGGLE_SESSION_CAP_SEC - elapsed_so_far - est_decode_sec - est_tta_sec - 600)
caps = [int(RUN["max_train_seconds"]), safe_train_cap_session]
if now_utc < DEADLINE_UTC:
    avail_to_target = (TARGET_FINISH_UTC - now_utc).total_seconds()
    caps.append(int(avail_to_target - est_decode_sec - est_tta_sec - 300))
RUN["max_train_seconds"] = max(1800, min(caps))
print(f"[OK] Timing check passed! Effective training wall-time guard: {{RUN['max_train_seconds']/3600:.2f}} h", flush=True)

# Step 3B: Decode all PNGs once into /kaggle/tmp_cache
cache = Path("/kaggle/tmp_cache")
cache.mkdir(parents=True, exist_ok=True)
data_root = sample_path.parent
def decode_all(paths):
    out = np.empty((len(paths), 256, 256, 3), dtype=np.uint8)
    def rd(i):
        with Image.open(paths[i]) as im:
            out[i] = np.asarray(im.convert("RGB"))
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(rd, range(len(paths)), chunksize=64))
    return out

t0 = time.time()
np.save(cache / "Xtr.npy", decode_all([str(data_root / "train" / f"{{i}}.png") for i in tl["id"]]))
np.save(cache / "Xte.npy", decode_all([str(data_root / "test" / f"{{i}}.png") for i in sample["id"]]))
print(f"Decoded 3995+14736 images in {{time.time()-t0:.1f}}s", flush=True)

# Step 3C: Launch 2-GPU DDP training + EMA save + parallel Dihedral-8 TTA
env = dict(os.environ, RUN_CFG=json.dumps(RUN), SMOKE_ONLY="0", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
subprocess.run(cmd, env=env, check=True)

# Step 3D: Post-run validation & top-level export of test_seed{seed}.npy to /kaggle/working
folder = Path("/kaggle/working") / RUN["run_name"]
seed = RUN["seed"]
preds = np.load(folder / f"test_seed{{seed}}.npy", allow_pickle=False)
assert preds.shape == (len(sample), 10) and np.isfinite(preds).all() and (preds >= 0).all()
assert np.allclose(preds.sum(1), 1.0, atol=1e-4)
assert (folder / f"model_ema_seed{{seed}}.pt").stat().st_size > 10_000_000

lbl = preds.argmax(1)
metrics = {{
    "run_name": RUN["run_name"],
    "backbone": smoke_info["chosen_backbone"],
    "seed": seed,
    "class0_count": int((lbl == 0).sum()),
    "class0_share": float((lbl == 0).mean()),
    "agreement_r8": float((lbl == p8.argmax(1)).mean()),
    "agreement_ab25": None if p_ab25 is None else float((lbl == p_ab25.argmax(1)).mean()),
    "class_counts": np.bincount(lbl, minlength=10).tolist(),
}}
sample[["id"]].to_csv(folder / "test_ids.csv", index=False)
(folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\\n")

# Copy test_seed{seed}.npy, test_ids.csv, and metrics.json to /kaggle/working root for 1-click download
shutil.copy2(folder / f"test_seed{{seed}}.npy", Path("/kaggle/working") / f"test_seed{{seed}}.npy")
shutil.copy2(folder / "test_ids.csv", Path("/kaggle/working/test_ids.csv"))
shutil.copy2(folder / "metrics.json", Path("/kaggle/working/metrics.json"))
print("FINAL METRICS:", json.dumps(metrics), flush=True)
print(f"READY TO DOWNLOAD: /kaggle/working/test_seed{{seed}}.npy", flush=True)
'''


SPECS = [
    {
        "filename": "eva02l.ipynb",
        "title": "# AN2DL — EVA-02-Large 75%-Crop (`336×336`, 18 Epochs, Seed 42)",
        "summary": (
            "- **Priority #1 (New ViT Family):** Trains `eva02_large_patch14_448.mim_m38m_ft_in22k_in1k` (304M params, MIM Merged-38M + IN22k + IN1k) as a brand-new third ViT family alongside EVA-02-Base and DINOv2-Large.\n"
            "- **Input & Recipe:** Central 75% crop → `336×336` (chosen over 448 so 18 full cosine epochs + D8 TTA fit inside the 10:30→20:00 CET window), group-debiased `1/group_size` weights, new **`AB_25 + r8 >= 0.85` consensus teacher** (11,184 rows = 75.90%, unboosted `AB_25` soft targets), LLRD `0.85`, EMA `0.998`, Dihedral-8 TTA.\n"
            "- **Runtime & Safety:** **18 epochs** (2 warmup + 16 cosine) ≈ **~7.6–8.2 h total** on Kaggle GPU T4×2. Includes preflight check, timed GPU smoke test with automatic deadline abort, and synchronized wall-time guard.\n"
            "- **Output to send Youssef:** `/kaggle/working/test_seed42.npy` (plus downloaded executed notebook if convenient)."
        ),
        "step2_desc": (
            "Writes the 2× T4 DDP trainer (`train_big_vit.py`): group-debiased `1/group_size` weights, `AB_25+r8` consensus soft targets, "
            "central 75% crop → `336×336` + GPU augmentation, layer-wise LR decay `0.85`, CPU-offloaded EMA `0.998`, timed DDP/VRAM smoke check, wall-time guard, and parallel Dihedral-8 TTA."
        ),
        "step3_desc": (
            "Loads `pseudo_ab25_consensus.npz`, runs the timed GPU smoke test (measures `sec/iter` & projects finish vs 19:30 CET / 11.5h cap), "
            "decodes PNGs, trains 18 epochs + saves EMA weights + runs D8 TTA, and copies `/kaggle/working/test_seed42.npy`."
        ),
        "cfg": {
            "run_name": "an2dl-mohab-eva02l",
            "backbone": "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",
            "fallback_backbones": [
                "eva02_large_patch14_448.mim_in22k_ft_in22k_in1k",
                "eva02_large_patch14_448.mim_m38m_ft_in22k",
            ],
            "img_size": 336,
            "set_img_size": True,
            "dynamic_img_size": False,
            "crop_fraction": 0.75,
            "epochs": 18,
            "per_gpu_bs": 16,
            "grad_accum": 1,
            "lr": 5e-5,
            "layer_decay": 0.85,
            "head_lr_mult": 10.0,
            "weight_decay": 0.05,
            "warmup_epochs": 2,
            "label_smoothing": 0.05,
            "mix_prob": 0.5,
            "ema_decay": 0.998,
            "drop_path": 0.25,
            "grad_clip": 1.0,
            "pseudo_thresh": 0.85,
            "pseudo_frac": 1.0,
            "pseudo_weight": 1.0,
            "rot_aug": True,
            "color_aug": 0.15,
            "blur_p": 0.5,
            "hue_p": 0.5,
            "sat_aug": 0.3,
            "pedestal": 0.06,
            "noise": 0.02,
            "tta": 8,
            "tta_bs": 16,
            "seed": 42,
            "max_train_seconds": 29400,  # 8.17h static cap (dynamically tightened to deadline - TTA - margin)
        },
    },
    {
        "filename": "dinov2l-e22.ipynb",
        "title": "# AN2DL — DINOv2-Large-reg4 75%-Crop (`336×336`, 22 Full Epochs, Seed 43)",
        "summary": (
            "- **Priority #2 (Full-Schedule DINOv2-Large):** Trains `vit_large_patch14_reg4_dinov2.lvd142m` (304M params) for a complete **22-epoch** cosine schedule with `seed=43` (fixing our earlier DINOv2 run that was cut at epoch 17/22).\n"
            "- **Input & Recipe:** Central 75% crop → `336×336` (`dynamic_img_size=True`), group-debiased `1/group_size` weights, new **`AB_25 + r8 >= 0.85` consensus teacher** (11,184 rows = 75.90%, unboosted `AB_25` soft targets), LLRD `0.82`, EMA `0.998`, Dihedral-8 TTA.\n"
            "- **Runtime & Safety:** **22 epochs** (2 warmup + 20 cosine) ≈ **~8.2 h total** on Kaggle GPU T4×2 (measured `1,235 s/ep` + `30 min` TTA on our earlier T4×2 run). Includes preflight check, timed GPU smoke test with automatic deadline abort, and synchronized wall-time guard.\n"
            "- **Output to send Youssef:** `/kaggle/working/test_seed43.npy` (plus downloaded executed notebook if convenient)."
        ),
        "step2_desc": (
            "Writes the 2× T4 DDP trainer (`train_big_vit.py`): group-debiased `1/group_size` weights, `AB_25+r8` consensus soft targets, "
            "central 75% crop → `336×336` + GPU augmentation, layer-wise LR decay `0.82`, CPU-offloaded EMA `0.998`, timed DDP/VRAM smoke check, wall-time guard, and parallel Dihedral-8 TTA."
        ),
        "step3_desc": (
            "Loads `pseudo_ab25_consensus.npz`, runs the timed GPU smoke test (measures `sec/iter` & projects finish vs 19:30 CET / 11.5h cap), "
            "decodes PNGs, trains 22 full cosine epochs + saves EMA weights + runs D8 TTA, and copies `/kaggle/working/test_seed43.npy`."
        ),
        "cfg": {
            "run_name": "an2dl-mohab-dinov2l-e22",
            "backbone": "vit_large_patch14_reg4_dinov2.lvd142m",
            "fallback_backbones": ["vit_large_patch14_dinov2.lvd142m"],
            "img_size": 336,
            "set_img_size": True,
            "dynamic_img_size": True,
            "crop_fraction": 0.75,
            "epochs": 22,
            "per_gpu_bs": 16,
            "grad_accum": 1,
            "lr": 6e-5,
            "layer_decay": 0.82,
            "head_lr_mult": 10.0,
            "weight_decay": 0.05,
            "warmup_epochs": 2,
            "label_smoothing": 0.05,
            "mix_prob": 0.5,
            "ema_decay": 0.998,
            "drop_path": 0.2,
            "grad_clip": 1.0,
            "pseudo_thresh": 0.85,
            "pseudo_frac": 1.0,
            "pseudo_weight": 1.0,
            "rot_aug": True,
            "color_aug": 0.15,
            "blur_p": 0.5,
            "hue_p": 0.5,
            "sat_aug": 0.3,
            "pedestal": 0.06,
            "noise": 0.02,
            "tta": 8,
            "tta_bs": 16,
            "seed": 43,
            "max_train_seconds": 29880,  # 8.30h static cap (dynamically tightened to deadline - TTA - margin)
        },
    },
]


def verify_notebook_syntax(nb_path: Path):
    nb = nbf.read(nb_path, as_version=4)
    code_cells = 0
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        code_cells += 1
        src = cell.source
        lines = src.splitlines()
        if lines and lines[0].startswith("%%writefile "):
            src_to_check = "\n".join(lines[1:])
        else:
            src_to_check = src
        compile(src_to_check, f"{nb_path.name}#cell{idx}", "exec")
        ast.parse(src_to_check)
    print(f"[SYNTAX OK] {nb_path} ({len(nb.cells)} cells, {code_cells} code cells compiled cleanly)")


def main():
    for spec in SPECS:
        nb = nbf.v4.new_notebook()
        nb.cells = [
            nbf.v4.new_markdown_cell(f"{spec['title']}\n\n{spec['summary']}"),
            nbf.v4.new_markdown_cell(
                "### Step 1 — Preflight Check (GPUs, Internet & All Input Files)\n"
                "Verifies 2× Tesla T4 GPUs, Internet access to Hugging Face, and every required file under `/kaggle/input` via glob search before doing any work."
            ),
            nbf.v4.new_code_cell(PREFLIGHT_CODE),
            nbf.v4.new_markdown_cell(f"### Step 2 — Write 2× T4 DDP Trainer (`train_big_vit.py`)\n{spec['step2_desc']}"),
            nbf.v4.new_code_cell("%%writefile train_big_vit.py\n" + TRAIN_SCRIPT),
            nbf.v4.new_markdown_cell(
                f"### Step 3 — Timed Smoke Test, Training, EMA Save & D8 TTA\n{spec['step3_desc']}"
            ),
            nbf.v4.new_code_cell(make_runner_cell(spec["cfg"])),
        ]
        out_path = OUT_DIR / spec["filename"]
        nbf.write(nb, out_path)
        verify_notebook_syntax(out_path)


if __name__ == "__main__":
    main()
