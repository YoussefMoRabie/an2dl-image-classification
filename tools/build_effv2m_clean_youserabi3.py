#!/usr/bin/env python3
"""Build artifacts/final/teammate/effv2m-clean-youserabi3.ipynb:
Clean-round EfficientNetV2-M (crop75 -> 320 px, 2x T4 parallel seeds, ImageNet norm)
trained on RGB-unpermuted test images (5,035 rows restored via 8D detector) + our 0.8857
final_perm_all_nor89 consensus soft teacher, with smoke-test quota auto-fit and a hard
18:50 CET wall-clock cutoff so it is guaranteed to finish before 19:00 CET."""
import ast
from pathlib import Path
import nbformat as nbf

OUT_DIR = Path("artifacts/final/teammate")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_CELL = '''# === EDIT THESE SETTINGS ===
GPU_HOURS_AVAILABLE = 2.5       # Remaining GPU quota on youserabi3 after the 15-min delta run
DEADLINE_UTC = "2026-12-08 17:50:00"  # Hard finish cutoff = 18:50 CET (10-min margin before 19:00 CET)
MAX_EPOCHS = 30                 # Up to 30 epochs per seed (proven r8-effv2m-crop schedule)
MIN_EPOCHS = 14                 # Minimum epochs to consider a wave worthwhile
TTA_VIEWS = 8                   # D8 TTA on 100% RGB-unpermuted test images
RUN_WAVE2_IF_FITS = True        # Automatically run seeds 44 & 45 after 42 & 43 if quota + 18:50 CET allows

import datetime, time
deadline_ts = datetime.datetime.strptime(DEADLINE_UTC, "%Y-%m-%d %H:%M:%S").replace(tzinfo=datetime.timezone.utc).timestamp()
hours_to_deadline = (deadline_ts - time.time()) / 3600.0
EFFECTIVE_BUDGET_HOURS = min(max(0.0, float(GPU_HOURS_AVAILABLE) - 0.12), max(0.0, hours_to_deadline))
print(f"GPU_HOURS_AVAILABLE={GPU_HOURS_AVAILABLE:.2f} h | hours until 18:50 CET={hours_to_deadline:.2f} h -> EFFECTIVE_BUDGET={EFFECTIVE_BUDGET_HOURS:.2f} h")
if EFFECTIVE_BUDGET_HOURS < 0.65:
    raise RuntimeError(f"Not enough time/quota left ({EFFECTIVE_BUDGET_HOURS:.2f} h < 0.65 h) before 18:50 CET.")
'''

PREFLIGHT_CELL = '''from pathlib import Path
import numpy as np
import pandas as pd
import timm
import torch

errors = []
n_gpu = torch.cuda.device_count()
if n_gpu < 2:
    errors.append(f"Need 2 GPUs (Settings -> Accelerator -> GPU T4 x2); found {n_gpu}.")
else:
    print(f"[OK] GPUs ({n_gpu}): {[torch.cuda.get_device_name(i) for i in range(n_gpu)]} | timm={timm.__version__}")

def find_one(filename):
    hits = sorted(Path("/kaggle/input").rglob(filename))
    return hits[0] if hits else None

train_list_csv = find_one("train_list.csv")
sample_csv = find_one("sample_submission.csv")
teacher_npz = find_one("pseudo_nor89_consensus.npz")
perm8d_csv = find_one("rgb_perm_8d_all.csv")

if train_list_csv is None:
    errors.append("Missing train_list.csv. Fix: Add Input -> mohabahmedbahnassy/an2dl-meta.")
else:
    tl_df = pd.read_csv(train_list_csv, dtype={"id": str})
    print(f"[OK] train_list.csv: {train_list_csv} ({len(tl_df)} cleaned rows, {tl_df['group'].nunique()} unique groups)")

if sample_csv is None:
    errors.append("Missing sample_submission.csv. Fix: Add Input -> mohabahmedbahnassy/my-dataset.")
else:
    sample_df = pd.read_csv(sample_csv, dtype={"id": str})
    data_root = sample_csv.parent
    if not (data_root / "train" / f"{tl_df['id'].iloc[0]}.png").is_file() or not (data_root / "test" / f"{sample_df['id'].iloc[0]}.png").is_file():
        errors.append(f"Missing train/test PNGs under {data_root}.")
    else:
        print(f"[OK] Image folder: {data_root} ({len(sample_df)} test PNGs)")

if teacher_npz is None:
    errors.append("Missing pseudo_nor89_consensus.npz. Fix: Add Input -> youssefrabie22/an2dl-teacher-ab25 (latest v4).")
else:
    td = np.load(teacher_npz, allow_pickle=False)
    print(f"[OK] Teacher: {teacher_npz} ({len(td['idx'])} consensus pseudo rows from 0.8857 nor89)")

if perm8d_csv is None:
    errors.append("Missing rgb_perm_8d_all.csv. Fix: Add Input -> youssefrabie22/an2dl-teacher-ab25 (latest v4).")
else:
    p8_df = pd.read_csv(perm8d_csv, dtype={"id": str, "restore_perm": str})
    print(f"[OK] 8D RGB-perm table: {perm8d_csv} ({int(p8_df['flagged_8d'].sum())} rows to un-permute before training & TTA)")

# Pre-download pretrained weights ONCE on main process (checks Internet ON & avoids dual-GPU cache race)
BACKBONE = "tf_efficientnetv2_m.in21k_ft_in1k"
try:
    _m = timm.create_model(BACKBONE, pretrained=True, num_classes=10)
    del _m
    print(f"[OK] Downloaded & verified pretrained backbone: {BACKBONE}")
except Exception as exc:
    errors.append(f"Failed to download {BACKBONE} (turn Settings -> Internet ON): {exc!r}")

if errors:
    raise RuntimeError("PREFLIGHT FAILED:\\n" + "\\n".join(f"  - {e}" for e in errors))
print("\\n[OK] All preflight checks passed!")
'''

TRAIN_SCRIPT = '''"""Clean-round EfficientNetV2-M (crop 75% -> 320 px, 2x T4 parallel seeds):
- Un-permutes all 5,035 8D-flagged test images BEFORE both pseudo-label training and D8 TTA.
- Trains on 3,995 cleaned labeled rows (1/group_size debiased weights) + 0.8857 nor89 consensus soft targets.
- Smoke-tests exact sec/iter + sec/tta on GPU 0, auto-fits epochs to min(quota, 18:50 CET),
  runs Wave 1 (seeds 42 & 43 in parallel) and optionally Wave 2 (seeds 44 & 45) if budget permits."""
import copy
import datetime
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def log(*a):
    cet = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=1)
    print(cet.strftime("%H:%M:%S CET"), *a, flush=True)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def center_crop(images: torch.Tensor, fraction: float) -> torch.Tensor:
    if fraction >= 0.999:
        return images
    side = images.shape[-1]
    crop = 2 * round(side * fraction / 2)
    start = (side - crop) // 2
    return images[..., start:start + crop, start:start + crop]


def gpu_augment(x: torch.Tensor, cfg: dict) -> torch.Tensor:
    """Exact proven AN2DL galaxy augmentation on GPU (B, 3, H, W) in [0, 1]."""
    B, _, H, W = x.shape
    dev = x.device
    # Random D8 dihedral (90-deg rot + flips)
    if cfg.get("rot_aug", True):
        k = random.randint(0, 3)
        if k:
            x = torch.rot90(x, k, dims=(2, 3))
        if random.random() < 0.5:
            x = torch.flip(x, dims=(3,))
        if random.random() < 0.5:
            x = torch.flip(x, dims=(2,))
        # Continuous random rotation via affine_grid
        ang = (torch.rand(B, device=dev) * 2.0 - 1.0) * math.pi
        ca, sa = torch.cos(ang), torch.sin(ang)
        sc = 1.0 + (torch.rand(B, device=dev) * 2.0 - 1.0) * 0.08
        tx = (torch.rand(B, device=dev) * 2.0 - 1.0) * 0.06
        ty = (torch.rand(B, device=dev) * 2.0 - 1.0) * 0.06
        theta = torch.zeros(B, 2, 3, device=dev, dtype=x.dtype)
        theta[:, 0, 0] = ca / sc
        theta[:, 0, 1] = -sa / sc
        theta[:, 0, 2] = tx
        theta[:, 1, 0] = sa / sc
        theta[:, 1, 1] = ca / sc
        theta[:, 1, 2] = ty
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    # Brightness / contrast / per-channel color jitter
    c_aug = float(cfg.get("color_aug", 0.15))
    if c_aug > 0:
        gain = 1.0 + (torch.rand(B, 1, 1, 1, device=dev) * 2.0 - 1.0) * c_aug
        ch_gain = 1.0 + (torch.rand(B, 3, 1, 1, device=dev) * 2.0 - 1.0) * (0.5 * c_aug)
        x = x * gain * ch_gain

    # Saturation jitter
    sat_aug = float(cfg.get("sat_aug", 0.3))
    if sat_aug > 0 and random.random() < 0.5:
        gray = x.mean(dim=1, keepdim=True)
        sf = 1.0 + (torch.rand(B, 1, 1, 1, device=dev) * 2.0 - 1.0) * sat_aug
        x = gray + (x - gray) * sf

    # Slight continuous hue rotation (keeps R/G/B physical ordering!)
    if random.random() < float(cfg.get("hue_p", 0.5)):
        ang_h = (torch.rand(B, device=dev) * 2.0 - 1.0) * 0.20  # ~ +-11 deg
        ch, sh = torch.cos(ang_h), torch.sin(ang_h)
        k3 = 1.0 / 3.0
        sq3 = math.sqrt(k3)
        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        c_ = ch.view(B, 1, 1, 1)
        s_ = sh.view(B, 1, 1, 1)
        m00 = c_ + (1 - c_) * k3
        m01 = k3 * (1 - c_) - sq3 * s_
        m02 = k3 * (1 - c_) + sq3 * s_
        nr = m00 * r + m01 * g + m02 * b
        ng = m02 * r + m00 * g + m01 * b
        nb = m01 * r + m02 * g + m00 * b
        x = torch.cat([nr, ng, nb], dim=1)

    # Random Gaussian blur (3x3 separable)
    if random.random() < float(cfg.get("blur_p", 0.5)):
        sig = random.uniform(0.4, 1.3)
        ks = 5
        ax = torch.arange(ks, device=dev, dtype=x.dtype) - ks // 2
        kern1d = torch.exp(-0.5 * (ax / sig) ** 2)
        kern1d = kern1d / kern1d.sum()
        k2 = (kern1d[:, None] * kern1d[None, :]).view(1, 1, ks, ks).repeat(3, 1, 1, 1)
        x = F.conv2d(F.pad(x, (ks // 2,) * 4, mode="reflect"), k2, groups=3)

    # Additive sky pedestal + Gaussian noise
    ped = float(cfg.get("pedestal", 0.06))
    if ped > 0 and random.random() < 0.5:
        x = x + (torch.rand(B, 1, 1, 1, device=dev) * 2.0 - 1.0) * ped
    ns = float(cfg.get("noise", 0.02))
    if ns > 0 and random.random() < 0.5:
        x = x + torch.randn_like(x) * (torch.rand(B, 1, 1, 1, device=dev) * ns)

    return x.clamp(0.0, 1.0)


def apply_mix(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor, mix_prob: float):
    if random.random() >= mix_prob:
        return x, y, w
    B, _, H, W = x.shape
    perm = torch.randperm(B, device=x.device)
    lam = float(np.random.beta(0.4, 0.4))
    if random.random() < 0.5:
        # Mixup
        x = lam * x + (1.0 - lam) * x[perm]
        y = lam * y + (1.0 - lam) * y[perm]
        w = lam * w + (1.0 - lam) * w[perm]
    else:
        # CutMix
        cut_rat = math.sqrt(1.0 - lam)
        cw, ch = int(W * cut_rat), int(H * cut_rat)
        cx, cy = random.randint(0, W - 1), random.randint(0, H - 1)
        x1, x2 = max(0, cx - cw // 2), min(W, cx + cw // 2)
        y1, y2 = max(0, cy - ch // 2), min(H, cy + ch // 2)
        x = x.clone()
        x[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
        lam_eff = 1.0 - ((x2 - x1) * (y2 - y1)) / float(W * H)
        y = lam_eff * y + (1.0 - lam_eff) * y[perm]
        w = lam_eff * w + (1.0 - lam_eff) * w[perm]
    return x, y, w


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = self.decay
        msd = model.state_dict()
        for k, v in self.module.state_dict().items():
            src = msd[k]
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src, alpha=1.0 - d)
            else:
                v.copy_(src)


def build_effv2m(cfg: dict, pretrained: bool = True) -> nn.Module:
    model = timm.create_model(
        cfg["backbone"],
        pretrained=pretrained,
        num_classes=10,
        drop_path_rate=float(cfg["drop_path"]),
    )
    return model


def build_optimizer(model: nn.Module, cfg: dict):
    cls = model.get_classifier()
    head_ids = {id(p) for p in cls.parameters()} if cls is not None else set()
    lr = float(cfg["lr"])
    head_lr = lr * float(cfg["head_lr_mult"])
    wd = float(cfg["weight_decay"])
    groups = [
        {"params": [], "lr": lr, "weight_decay": wd},
        {"params": [], "lr": lr, "weight_decay": 0.0},
        {"params": [], "lr": head_lr, "weight_decay": wd},
        {"params": [], "lr": head_lr, "weight_decay": 0.0},
    ]
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = id(p) in head_ids
        no_wd = (p.ndim <= 1) or name.endswith(".bias")
        gi = (2 if is_head else 0) + (1 if no_wd else 0)
        groups[gi]["params"].append(p)
    groups = [g for g in groups if g["params"]]
    return torch.optim.AdamW(groups)


def run_smoke_test(cfg: dict):
    """Measure exact sec/iter and sec/tta_batch on GPU 0 with automatic OOM fallback."""
    dev = torch.device("cuda:0")
    S = int(cfg["img_size"])
    crop_frac = float(cfg["crop_fraction"])
    mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)

    for bs, ga in [(32, 1), (16, 2), (8, 4)]:
        try:
            torch.cuda.empty_cache()
            model = build_effv2m(cfg, pretrained=False).to(dev)
            if cfg.get("channels_last", True):
                model = model.to(memory_format=torch.channels_last)
            opt = build_optimizer(model, cfg)
            scaler = torch.amp.GradScaler("cuda")

            # Warmup + timed steps
            times = []
            for step in range(8):
                torch.cuda.synchronize()
                t0 = time.time()
                opt.zero_grad(set_to_none=True)
                for _ in range(ga):
                    x = torch.rand(bs, 3, 256, 256, device=dev)
                    x = gpu_augment(center_crop(x, crop_frac), cfg)
                    x = F.interpolate(x, size=(S, S), mode="bicubic", align_corners=False).clamp(0, 1)
                    x = (x - mean) / std
                    if cfg.get("channels_last", True):
                        x = x.to(memory_format=torch.channels_last)
                    y = F.softmax(torch.randn(bs, 10, device=dev), dim=1)
                    with torch.autocast("cuda", dtype=torch.float16):
                        logits = model(x)
                        loss = -(y * F.log_softmax(logits.float(), dim=1)).sum(dim=1).mean() / ga
                    scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                torch.cuda.synchronize()
                if step >= 2:
                    times.append(time.time() - t0)

            # Time TTA forward
            model.eval()
            tta_times = []
            with torch.inference_mode():
                for step in range(5):
                    torch.cuda.synchronize()
                    t0 = time.time()
                    x = center_crop(torch.rand(32, 3, 256, 256, device=dev), crop_frac)
                    x = F.interpolate(x, size=(S, S), mode="bicubic", align_corners=False).clamp(0, 1)
                    x = (x - mean) / std
                    if cfg.get("channels_last", True):
                        x = x.to(memory_format=torch.channels_last)
                    with torch.autocast("cuda", dtype=torch.float16):
                        _ = model(x)
                    torch.cuda.synchronize()
                    if step >= 1:
                        tta_times.append(time.time() - t0)

            del model, opt, scaler
            torch.cuda.empty_cache()
            return {
                "bs": bs,
                "ga": ga,
                "sec_per_opt_step": float(np.median(times)),
                "sec_per_tta32_view": float(np.median(tta_times)),
            }
        except torch.cuda.OutOfMemoryError:
            log(f"[smoke] OOM at bs={bs}, ga={ga}; trying smaller batch size...")
            torch.cuda.empty_cache()
    raise RuntimeError("OOM even at bs=8, ga=4!")


def train_single_seed(cfg: dict, seed: int, gpu_id: int, epochs: int, stop_ts: float):
    torch.cuda.set_device(gpu_id)
    dev = torch.device(f"cuda:{gpu_id}")
    set_seed(seed)
    torch.backends.cudnn.benchmark = True

    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    X_tr = np.load("/kaggle/tmp_tr_clean.npy", mmap_mode="r")
    X_te = np.load("/kaggle/tmp_te_clean.npy", mmap_mode="r")
    tl = pd.read_csv(cfg["train_list_csv"], dtype={"id": str})
    td = np.load(cfg["teacher_npz"], allow_pickle=False)
    pseudo_idx = td["idx"].astype(np.int64)
    pseudo_probs = td["probs"].astype(np.float32)

    # Debiased 1/group_size weights on 3,995 cleaned train rows (mean-normalized to 1.0)
    g_counts = tl["group"].map(tl["group"].value_counts()).to_numpy(dtype=np.float32)
    w_tr = (1.0 / g_counts)
    w_tr = w_tr / w_tr.mean()

    ls = float(cfg["label_smoothing"])
    y_tr_hard = tl["label"].to_numpy(dtype=np.int64)
    y_tr_soft = np.full((len(tl), 10), ls / 10.0, dtype=np.float32)
    y_tr_soft[np.arange(len(tl)), y_tr_hard] += (1.0 - ls)

    n_tr = len(tl)
    n_ps = len(pseudo_idx)
    n_total = n_tr + n_ps
    bs = int(cfg["bs"])
    ga = int(cfg["ga"])
    eff_bs = bs * ga
    steps_per_ep = n_total // eff_bs
    total_steps = epochs * steps_per_ep
    warmup_steps = max(1, int(cfg["warmup_epochs"]) * steps_per_ep)

    S = int(cfg["img_size"])
    crop_frac = float(cfg["crop_fraction"])
    mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)
    tta_sec_reserve = float(cfg["est_tta_seconds"]) * 1.15 + 120.0

    model = build_effv2m(cfg, pretrained=True).to(dev)
    if cfg.get("channels_last", True):
        model = model.to(memory_format=torch.channels_last)
    ema = ModelEMA(model, decay=float(cfg["ema_decay"]))
    opt = build_optimizer(model, cfg)
    scaler = torch.amp.GradScaler("cuda")
    base_lrs = [g["lr"] for g in opt.param_groups]

    log(f"[gpu{gpu_id}|s{seed}] Start: {epochs} ep | n_tr={n_tr} + n_pseudo={n_ps} = {n_total} | bs={bs}x{ga} | steps/ep={steps_per_ep}")

    rng = np.random.RandomState(seed)
    global_step = 0
    ep_completed = 0
    ep_times = []

    for ep in range(epochs):
        # Wall-time guard BEFORE starting next epoch (leaving full reserve for EMA save + D8 TTA)
        rem_sec = stop_ts - time.time()
        est_ep = float(np.median(ep_times)) if ep_times else float(cfg["est_ep_seconds"])
        if ep > 0 and rem_sec < (est_ep + tta_sec_reserve):
            log(f"[gpu{gpu_id}|s{seed}] GUARD HIT before ep {ep+1}/{epochs} (rem={rem_sec/60:.1f}m < reserve={(est_ep+tta_sec_reserve)/60:.1f}m); proceeding cleanly to EMA save + D8 TTA!")
            break

        t_ep = time.time()
        model.train()
        order = rng.permutation(n_total)
        loss_sum = 0.0
        n_opt = 0

        for step in range(steps_per_ep):
            # Cosine schedule with linear warmup over chosen `epochs`
            if global_step < warmup_steps:
                lr_mult = float(global_step + 1) / float(warmup_steps)
            else:
                prog = (global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr_mult = 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for g, blr in zip(opt.param_groups, base_lrs):
                g["lr"] = blr * lr_mult

            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for acc_i in range(ga):
                s0 = (step * ga + acc_i) * bs
                b_ids = order[s0:s0 + bs]
                is_tr = b_ids < n_tr
                xb_np = np.empty((bs, 256, 256, 3), dtype=np.uint8)
                yb_np = np.empty((bs, 10), dtype=np.float32)
                wb_np = np.empty((bs,), dtype=np.float32)
                if is_tr.any():
                    ti = b_ids[is_tr]
                    xb_np[is_tr] = X_tr[ti]
                    yb_np[is_tr] = y_tr_soft[ti]
                    wb_np[is_tr] = w_tr[ti]
                if (~is_tr).any():
                    pi = b_ids[~is_tr] - n_tr
                    xb_np[~is_tr] = X_te[pseudo_idx[pi]]
                    yb_np[~is_tr] = pseudo_probs[pi]
                    wb_np[~is_tr] = float(cfg["pseudo_weight"])

                xb = torch.from_numpy(xb_np).to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
                yb = torch.from_numpy(yb_np).to(dev, non_blocking=True)
                wb = torch.from_numpy(wb_np).to(dev, non_blocking=True)
                xb = gpu_augment(center_crop(xb, crop_frac), cfg)
                xb = F.interpolate(xb, size=(S, S), mode="bicubic", align_corners=False).clamp(0, 1)
                xb, yb, wb = apply_mix(xb, yb, wb, float(cfg["mix_prob"]))
                xb = (xb - mean) / std
                if cfg.get("channels_last", True):
                    xb = xb.to(memory_format=torch.channels_last)

                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(xb)
                    per_ex = -(yb * F.log_softmax(logits.float(), dim=1)).sum(dim=1)
                    loss = (per_ex * wb).sum() / wb.sum().clamp_min(1e-6) / ga
                scaler.scale(loss).backward()
                step_loss += float(loss.item())

            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            ema.update(model)
            global_step += 1
            loss_sum += step_loss
            n_opt += 1

        ep_dt = time.time() - t_ep
        ep_times.append(ep_dt)
        ep_completed = ep + 1
        rem_ep = epochs - ep_completed
        proj_end = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=1, seconds=rem_ep * np.median(ep_times) + cfg["est_tta_seconds"])
        log(f"[gpu{gpu_id}|s{seed}] ep {ep_completed:2d}/{epochs} | loss={loss_sum/max(1,n_opt):.4f} | {ep_dt:.1f}s | lr={opt.param_groups[0]['lr']:.2e} | proj_seed_end={proj_end.strftime('%H:%M CET')}")

    # Save EMA weights BEFORE TTA!
    ckpt_p = out_dir / f"model_ema_seed{seed}.pt"
    torch.save(ema.module.state_dict(), ckpt_p)
    log(f"[gpu{gpu_id}|s{seed}] Saved EMA weights BEFORE TTA -> {ckpt_p.name} ({ep_completed}/{epochs} ep)")

    # D8 TTA on 100% RGB-clean test images
    t_tta = time.time()
    ema.module.eval()
    views = [(k, fl) for fl in (False, True) for k in range(4)][:int(cfg["tta_views"])]
    N_te = len(X_te)
    preds = np.zeros((N_te, 10), dtype=np.float32)
    tta_bs = 32
    with torch.inference_mode():
        for s in range(0, N_te, tta_bs):
            xb = torch.from_numpy(np.array(X_te[s:s + tta_bs], copy=True)).to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
            xb = center_crop(xb, crop_frac)
            acc = 0
            for k, fl in views:
                v = torch.rot90(xb, k, dims=(2, 3))
                if fl:
                    v = torch.flip(v, dims=(3,))
                v = F.interpolate(v, size=(S, S), mode="bicubic", align_corners=False).clamp(0, 1)
                v = (v - mean) / std
                if cfg.get("channels_last", True):
                    v = v.to(memory_format=torch.channels_last)
                with torch.autocast("cuda", dtype=torch.float16):
                    acc = acc + ema.module(v).float().softmax(dim=1)
            preds[s:s + len(xb)] = (acc / len(views)).cpu().numpy()

    assert preds.shape == (N_te, 10) and np.isfinite(preds).all() and (preds >= 0).all()
    preds = (preds / preds.sum(axis=1, keepdims=True)).astype(np.float32)
    npy_p = out_dir / f"test_seed{seed}.npy"
    np.save(npy_p, preds)
    shutil.copy2(npy_p, Path("/kaggle/working") / npy_p.name)

    all_teacher = td["all_probs"]
    agree_t = float((preds.argmax(1) == all_teacher.argmax(1)).mean())
    c0_cnt = int((preds.argmax(1) == 0).sum())
    log(f"[gpu{gpu_id}|s{seed}] D{len(views)} TTA done in {time.time()-t_tta:.1f}s | c0={c0_cnt} ({c0_cnt/N_te:.2%}) | agree_nor89={agree_t:.2%}")
    rec = {
        "seed": seed, "gpu": gpu_id, "epochs_planned": epochs, "epochs_completed": ep_completed,
        "median_ep_sec": round(float(np.median(ep_times)), 1) if ep_times else 0.0,
        "tta_sec": round(time.time() - t_tta, 1),
        "c0_count": c0_cnt, "c0_share": round(c0_cnt / N_te, 4),
        "agree_nor89": round(agree_t, 4),
    }
    (out_dir / f"metrics_seed{seed}.json").write_text(json.dumps(rec, indent=2) + "\\n")


def decode_clean_arrays(cfg: dict):
    t0 = time.time()
    data_root = Path(cfg["sample_csv"]).parent
    tl = pd.read_csv(cfg["train_list_csv"], dtype={"id": str})
    sample = pd.read_csv(cfg["sample_csv"], dtype={"id": str})
    p8 = pd.read_csv(cfg["perm8d_csv"], dtype={"id": str, "restore_perm": str})
    assert (p8["id"].to_numpy() == sample["id"].to_numpy()).all()
    perms = p8[["p0", "p1", "p2"]].to_numpy(dtype=np.int64)
    fl_flags = p8["flagged_8d"].to_numpy(dtype=bool)

    tr_out = np.empty((len(tl), 256, 256, 3), dtype=np.uint8)
    te_out = np.empty((len(sample), 256, 256, 3), dtype=np.uint8)

    def rd_tr(i):
        with Image.open(data_root / "train" / f"{tl['id'].iloc[i]}.png") as im:
            tr_out[i] = np.asarray(im.convert("RGB"), dtype=np.uint8)

    def rd_te(i):
        with Image.open(data_root / "test" / f"{sample['id'].iloc[i]}.png") as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        if fl_flags[i]:
            arr = arr[:, :, perms[i]]
        te_out[i] = arr

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(rd_tr, range(len(tl)), chunksize=64))
        list(ex.map(rd_te, range(len(sample)), chunksize=64))

    np.save("/kaggle/tmp_tr_clean.npy", tr_out)
    np.save("/kaggle/tmp_te_clean.npy", te_out)
    log(f"Decoded {len(tr_out)} train + {len(te_out)} test ({int(fl_flags.sum())} RGB-unpermuted via 8D!) in {time.time()-t0:.1f}s")


def run_wave(cfg: dict, seeds: list[int], epochs: int, stop_ts: float):
    procs = []
    for gpu_id, seed in enumerate(seeds):
        env = dict(os.environ, WORKER_MODE="1", WORKER_SEED=str(seed), WORKER_GPU=str(gpu_id),
                   WORKER_EPOCHS=str(epochs), WORKER_STOP_TS=str(stop_ts), RUN_CFG=json.dumps(cfg))
        procs.append(subprocess.Popen([sys.executable, "-u", __file__], env=env))
    codes = [p.wait() for p in procs]
    if any(c != 0 for c in codes):
        raise RuntimeError(f"Wave {seeds} failed with exit codes {codes}")


def main():
    cfg = json.loads(os.environ["RUN_CFG"])
    if os.environ.get("WORKER_MODE") == "1":
        train_single_seed(
            cfg,
            seed=int(os.environ["WORKER_SEED"]),
            gpu_id=int(os.environ["WORKER_GPU"]),
            epochs=int(os.environ["WORKER_EPOCHS"]),
            stop_ts=float(os.environ["WORKER_STOP_TS"]),
        )
        return

    t_nb_start = float(cfg["t_nb_start"])
    quota_stop_ts = t_nb_start + max(0.0, float(cfg["gpu_hours_available"]) - 0.12) * 3600.0
    deadline_ts = float(cfg["deadline_ts"])
    hard_stop_ts = min(quota_stop_ts, deadline_ts)

    # 1. Smoke test BEFORE decoding images
    smoke = run_smoke_test(cfg)
    cfg["bs"] = smoke["bs"]
    cfg["ga"] = smoke["ga"]
    td = np.load(cfg["teacher_npz"], allow_pickle=False)
    tl = pd.read_csv(cfg["train_list_csv"], dtype={"id": str})
    n_total = len(tl) + len(td["idx"])
    steps_per_ep = n_total // (cfg["bs"] * cfg["ga"])
    # Account for slight 2-GPU contention (+8%)
    est_ep_sec = smoke["sec_per_opt_step"] * steps_per_ep * 1.08
    est_tta_sec = smoke["sec_per_tta32_view"] * math.ceil(14736 / 32) * int(cfg["tta_views"]) * 1.15
    cfg["est_ep_seconds"] = round(est_ep_sec, 1)
    cfg["est_tta_seconds"] = round(est_tta_sec, 1)
    log(f"Smoke OK: bs={cfg['bs']}x{cfg['ga']} | est_ep={est_ep_sec:.1f}s ({est_ep_sec/60:.2f}m) | est_D{cfg['tta_views']}_TTA={est_tta_sec/60:.1f}m")

    # 2. Decode train + RGB-unpermuted test images once into /kaggle/tmp_*.npy
    decode_clean_arrays(cfg)

    # 3. Auto-fit Wave 1 (seeds 42 & 43 in parallel)
    avail_sec = hard_stop_ts - time.time() - est_tta_sec * 1.2 - 180.0
    max_fit_ep = int(avail_sec // est_ep_sec)
    if max_fit_ep < int(cfg["min_epochs"]):
        raise RuntimeError(f"Only {max_fit_ep} epochs fit in remaining budget ({(hard_stop_ts-time.time())/60:.1f} min) < MIN_EPOCHS={cfg['min_epochs']}!")
    w1_epochs = min(int(cfg["max_epochs"]), max_fit_ep)
    proj_w1_end = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=1, seconds=w1_epochs * est_ep_sec + est_tta_sec)
    log(f"=== WAVE 1 (seeds 42 & 43 parallel): chosen_epochs={w1_epochs} | est ~{(w1_epochs*est_ep_sec+est_tta_sec)/60:.1f} min | proj finish {proj_w1_end.strftime('%H:%M CET')} ===")

    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.read_csv(cfg["sample_csv"], dtype={"id": str})[["id"]].to_csv(out_dir / "test_ids.csv", index=False)
    (out_dir / "cfg.json").write_text(json.dumps(cfg, indent=2) + "\\n")

    run_wave(cfg, [42, 43], w1_epochs, hard_stop_ts)
    completed_seeds = [42, 43]

    # 4. Auto-fit Wave 2 (seeds 44 & 45) ONLY if remaining quota & time before 18:50 CET fits >= 16 epochs
    if cfg.get("run_wave2_if_fits", True):
        rem_sec_w2 = hard_stop_ts - time.time() - est_tta_sec * 1.2 - 180.0
        w2_fit = int(rem_sec_w2 // est_ep_sec)
        if w2_fit >= 16:
            w2_epochs = min(int(cfg["max_epochs"]), w2_fit)
            proj_w2_end = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=1, seconds=w2_epochs * est_ep_sec + est_tta_sec)
            log(f"=== WAVE 2 (seeds 44 & 45 parallel): chosen_epochs={w2_epochs} | est ~{(w2_epochs*est_ep_sec+est_tta_sec)/60:.1f} min | proj finish {proj_w2_end.strftime('%H:%M CET')} ===")
            run_wave(cfg, [44, 45], w2_epochs, hard_stop_ts)
            completed_seeds.extend([44, 45])
        else:
            log(f"Skipping Wave 2: only {w2_fit} epochs fit before cutoff (need >= 16). Wave 1 (2 seeds) saved cleanly!")

    # 5. Aggregate & validate all completed seeds
    preds_list = [np.load(out_dir / f"test_seed{s}.npy", allow_pickle=False).astype(np.float64) for s in completed_seeds]
    mean_p = np.mean(preds_list, axis=0)
    mean_p = (mean_p / mean_p.sum(axis=1, keepdims=True)).astype(np.float32)
    np.save(out_dir / "test_mean.npy", mean_p)
    shutil.copy2(out_dir / "test_mean.npy", Path("/kaggle/working/test_mean.npy"))

    all_t = td["all_probs"]
    summary = {
        "run_name": cfg["run_name"],
        "backbone": cfg["backbone"],
        "completed_seeds": completed_seeds,
        "mean_c0_count": int((mean_p.argmax(1) == 0).sum()),
        "mean_c0_share": round(float((mean_p.argmax(1) == 0).mean()), 4),
        "mean_agree_nor89": round(float((mean_p.argmax(1) == all_t.argmax(1)).mean()), 4),
        "total_minutes": round((time.time() - t_nb_start) / 60.0, 1),
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\\n")
    shutil.copy2(out_dir / "metrics.json", Path("/kaggle/working/metrics.json"))
    log(f"ALL DONE: {summary} | exit=0")


if __name__ == "__main__":
    main()
'''

RUNNER_CELL = '''import json, os, subprocess, sys, time

RUN_CFG = {
    "run_name": "an2dl-effv2m-clean-crop75",
    "out_dir": "/kaggle/working/an2dl-effv2m-clean-crop75",
    "backbone": BACKBONE,
    "img_size": 320,
    "crop_fraction": 0.75,
    "max_epochs": MAX_EPOCHS,
    "min_epochs": MIN_EPOCHS,
    "tta_views": TTA_VIEWS,
    "lr": 1e-4,
    "head_lr_mult": 10.0,
    "weight_decay": 0.05,
    "warmup_epochs": 1,
    "label_smoothing": 0.05,
    "mix_prob": 0.5,
    "ema_decay": 0.999,
    "drop_path": 0.2,
    "pseudo_weight": 1.0,
    "rot_aug": True,
    "color_aug": 0.15,
    "blur_p": 0.5,
    "hue_p": 0.5,
    "sat_aug": 0.3,
    "pedestal": 0.06,
    "noise": 0.02,
    "channels_last": True,
    "run_wave2_if_fits": RUN_WAVE2_IF_FITS,
    "gpu_hours_available": float(GPU_HOURS_AVAILABLE),
    "deadline_ts": float(deadline_ts),
    "t_nb_start": time.time(),
    "train_list_csv": str(train_list_csv),
    "sample_csv": str(sample_csv),
    "teacher_npz": str(teacher_npz),
    "perm8d_csv": str(perm8d_csv),
}
env = dict(os.environ, RUN_CFG=json.dumps(RUN_CFG), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
subprocess.run([sys.executable, "-u", "train_effv2m_clean.py"], env=env, check=True)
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
            "# AN2DL — Clean-Round EfficientNetV2-M (`crop75 → 320 px`, Un-Permuted Test + `0.8857` Teacher, Auto-Fit ≤ 19:00 CET)\n\n"
            "- **Why this run matters:** Our earlier `r8-effv2m-crop` trained on a `0.8787` teacher with 1/3 RGB-corrupted test images. This clean round un-permutes all **5,035 8D-flagged test images** BEFORE both training and D8 TTA, and trains on our **`0.8857` (`final_perm_all_nor89`)** consensus soft targets.\n"
            "- **Speed & Auto-Fit:** Runs 2 parallel seeds simultaneously on **GPU T4 × 2** (Wave 1: seeds 42 & 43 in ~75 min; automatically runs Wave 2: seeds 44 & 45 if quota + **18:50 CET hard cutoff** permits, giving 2–4 clean seeds finished safely before **19:00 CET**!).\n"
            "- **Outputs:** `test_seed{42,43[,44,45]}.npy`, `test_mean.npy`, `model_ema_seed*.pt` (saved before TTA), `metrics.json`."
        ),
        nbf.v4.new_markdown_cell("### Step 1 — Configure Quota (`GPU_HOURS_AVAILABLE`) & Hard 18:50 CET Cutoff\nEdit `GPU_HOURS_AVAILABLE` to match remaining quota on `youserabi3` (default `2.5 h`)."),
        nbf.v4.new_code_cell(CONFIG_CELL),
        nbf.v4.new_markdown_cell("### Step 2 — Preflight Check (2× T4 GPUs, Internet, Inputs & Weight Pre-Download)"),
        nbf.v4.new_code_cell(PREFLIGHT_CELL),
        nbf.v4.new_markdown_cell("### Step 3 — Write Clean-Round Parallel-Seed EffV2M Trainer (`train_effv2m_clean.py`)"),
        nbf.v4.new_code_cell("%%writefile train_effv2m_clean.py\n" + TRAIN_SCRIPT),
        nbf.v4.new_markdown_cell("### Step 4 — Launch Smoke Test, Auto-Fit & Parallel Training"),
        nbf.v4.new_code_cell(RUNNER_CELL),
    ]
    out_path = OUT_DIR / "effv2m-clean-youserabi3.ipynb"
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
