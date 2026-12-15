"""AN2DL 26/27 EVA-02-Large DDP trainer (2x T4) with group-debiased 1/group_size weights,
AB_25 + r8 consensus teacher (>= 0.85), central 75% crop -> 336 (pos-embed interpolation),
LLRD 0.85, CPU EMA 0.998, timed DDP/VRAM smoke check, quota-derived wall-time guard,
per-epoch elapsed/finish logging, and parallel Dihedral-8 TTA.
"""
import json
import math
import os
import re
import time
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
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
CET = timezone(timedelta(hours=1))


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
        # Pass img_size=336 so timm interpolates pos_embed & RoPE tables cleanly from 448 -> 336
        attempts = [
            {**base_kwargs, "img_size": cfg["img_size"]},
            {**base_kwargs, "img_size": cfg["img_size"], "dynamic_img_size": True},
        ]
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
                m = re.search(r"blocks\.(\d+)\.", name)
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
    t_nb_start = float(cfg.get("t_nb_start", t_session))
    est_tta_sec_cfg = float(cfg.get("est_tta_seconds", 2000.0))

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

    # Probe step to verify 336x336 pos-embed interpolation & freeze any unused param so DDP never fails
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
        # Timed pre-decode DDP + VRAM + speed smoke check:
        # 1 warmup + 5 timed optimizer steps (incl. crop/aug/mix/DDP/EMA) + 1 warmup + 2 timed D8 TTA batches
        bs_try = int(cfg["per_gpu_bs"])
        ga_try = int(cfg["grad_accum"])
        tta_bs = int(cfg["tta_bs"])
        views = [(k, f) for f in (False, True) for k in range(4)][:int(cfg["tta"])]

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

            run_one_opt_step()
            torch.cuda.synchronize(dev)
            if world_size > 1:
                dist.barrier()

            n_timed = 5
            t0 = time.perf_counter()
            for _ in range(n_timed):
                run_one_opt_step()
            torch.cuda.synchronize(dev)
            if world_size > 1:
                dist.barrier()
            sec_per_opt_step = (time.perf_counter() - t0) / n_timed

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
                n_tta_timed = 2
                t_tta0 = time.perf_counter()
                for _ in range(n_tta_timed):
                    _ = run_one_tta_batch()
                torch.cuda.synchronize(dev)
                if world_size > 1:
                    dist.barrier()
                sec_per_tta_batch = (time.perf_counter() - t_tta0) / n_tta_timed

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
            (out_dir / "smoke_result.json").write_text(json.dumps(payload, indent=2) + "\n")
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
    ep_times = []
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
                # Full cosine schedule built over the ACTUAL auto-fitted epochs (1 warmup epoch)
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
        ep_times.append(ep_time)
        if rank == 0:
            avg_loss = tl_sum / max(1, tl_n)
            avg_ep = sum(ep_times) / len(ep_times)
            rem_eps = cfg["epochs"] - epochs_done
            rem_total_sec = rem_eps * avg_ep + est_tta_sec_cfg + 90.0
            elapsed_nb_h = (time.time() - t_nb_start) / 3600.0
            elapsed_tr_h = (time.time() - t_session) / 3600.0
            proj_total_h = elapsed_nb_h + rem_total_sec / 3600.0
            proj_finish_cet = (datetime.now(timezone.utc) + timedelta(seconds=rem_total_sec)).astimezone(CET)
            rows.append({
                "epoch": ep,
                "train_loss": avg_loss,
                "time": ep_time,
                "skipped_steps": skipped,
                "lr_max": max(g["lr"] for g in opt.param_groups),
                "elapsed_h": round(elapsed_nb_h, 3),
                "proj_total_h": round(proj_total_h, 3),
            })
            log(
                f"[rank0] ep={ep:02d}/{cfg['epochs']} loss={avg_loss:.4f} time={ep_time:.1f}s "
                f"skipped={skipped} elapsed={elapsed_nb_h:.2f}h (train={elapsed_tr_h:.2f}h) "
                f"proj_total={proj_total_h:.2f}h proj_finish={proj_finish_cet.strftime('%H:%M CET')}"
            )

        # Synchronized quota-derived training wall-time guard across both ranks
        elapsed_train = time.time() - t_session
        should_stop = (elapsed_train >= cfg["max_train_seconds"]) or (
            epochs_done < cfg["epochs"] and (elapsed_train + ep_time * 1.02) > cfg["max_train_seconds"] + 120.0
        )
        stop_t = torch.tensor([1 if should_stop else 0], device=dev)
        if world_size > 1:
            dist.broadcast(stop_t, src=0)
        if int(stop_t.item()) == 1:
            if rank == 0:
                log(
                    f"[rank0] hit wall-time guard ({cfg['max_train_seconds']/3600:.2f}h) at epoch "
                    f"{epochs_done}/{cfg['epochs']}; proceeding to EMA save & D8 TTA"
                )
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
        cfg_out["train_plus_tta_seconds"] = round(time.time() - t_session, 1)
        cfg_out["total_notebook_seconds"] = round(time.time() - t_nb_start, 1)
        (out_dir / "cfg.json").write_text(json.dumps(cfg_out, indent=2) + "\n")
        log(
            f"[rank0] TTA done in {time.time()-t_tta:.1f}s | "
            f"total={(time.time()-t_nb_start)/3600:.2f}h | RUN COMPLETE exit=0"
        )

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
