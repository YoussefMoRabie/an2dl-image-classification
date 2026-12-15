#!/usr/bin/env python3
"""Build artifacts/final/teammate/dinov3l-best.ipynb and syntax-verify every code cell."""
import ast
from pathlib import Path
import nbformat as nbf

OUT_DIR = Path("artifacts/final/teammate")
OUT_DIR.mkdir(parents=True, exist_ok=True)

QUOTA_CELL = '''# === EDIT THIS VALUE TO YOUR REMAINING KAGGLE GPU QUOTA (HOURS) ===
GPU_HOURS_AVAILABLE = 10.0

assert isinstance(GPU_HOURS_AVAILABLE, (int, float)) and GPU_HOURS_AVAILABLE > 0, (
    f"GPU_HOURS_AVAILABLE must be a positive number of hours, got {GPU_HOURS_AVAILABLE!r}"
)
print(f"Configured GPU budget: {GPU_HOURS_AVAILABLE:.2f} hours (notebook will auto-fit epochs <= 20 with >= 0.5 h margin)")
'''

PREFLIGHT_CODE = '''import gc
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import timm
from timm.data import resolve_model_data_config

BACKBONE = "vit_large_patch16_dinov3.lvd1689m"
IMG_SIZE = 384

CET = timezone(timedelta(hours=1))
now_cet = datetime.now(timezone.utc).astimezone(CET)
print(f"Current time: {now_cet.strftime('%Y-%m-%d %H:%M:%S CET')} | GPU_HOURS_AVAILABLE={GPU_HOURS_AVAILABLE:.2f} h (recommended start <= 12:00 CET)")
print(f"Environment : torch={torch.__version__}, timm={timm.__version__}")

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

# 2. Check Internet connection (needed to download pretrained DINOv3-Large weights from Hugging Face)
internet_ok = False
try:
    req = urllib.request.Request("https://huggingface.co", method="HEAD")
    with urllib.request.urlopen(req, timeout=10) as resp:
        print(f"[OK] Internet reachable (huggingface.co HTTP {resp.status})")
        internet_ok = True
except Exception as exc:
    errors.append(f"Internet check failed ({exc}). Fix: Settings -> Internet -> ON.")

# 3. Glob-search /kaggle/input for every required input file (folder names don't matter)
def find_one(filename):
    hits = sorted(Path("/kaggle/input").rglob(filename))
    return hits[0] if hits else None

REQUIRED = {
    "train_list.csv": "Add Input -> mohabahmedbahnassy/an2dl-meta",
    "pseudo_r8.npy": "Add Input -> mohabahmedbahnassy/an2dl-meta",
    "pseudo_ab25_consensus.npz": "Add Input -> youssefrabie22/an2dl-teacher-ab25",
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

# Optional: full unboosted AB_25 probabilities for post-run agreement reporting
ab25_full = find_one("ab25_unboosted_probs.npy")
if ab25_full is not None:
    FOUND["ab25_unboosted_probs.npy"] = ab25_full
    print(f"[OK] Found ab25_unboosted_probs.npy: {ab25_full}")

# 4. Verify row counts, train/test PNG folders, and AB_25 consensus teacher integrity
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
        errors.append(f"Unexpected teacher shapes: indices={idx_chk.shape}, probs={probs_chk.shape}.")
    else:
        print(f"[OK] Verified AB_25 consensus teacher: {len(idx_chk)}/14736 rows ({len(idx_chk)/14736:.2%}), min_conf={probs_chk.max(1).min():.4f}")

# 5. Verify DINOv3-Large weights download & 384x384 forward (NEVER silently switch models)
if internet_ok:
    try:
        try:
            m_chk = timm.create_model(BACKBONE, pretrained=True, num_classes=10, img_size=IMG_SIZE)
        except TypeError:
            m_chk = timm.create_model(BACKBONE, pretrained=True, num_classes=10, img_size=IMG_SIZE, dynamic_img_size=True)
        dc = resolve_model_data_config(m_chk)
        with torch.inference_mode():
            out_chk = m_chk(torch.zeros(1, 3, IMG_SIZE, IMG_SIZE))
        assert tuple(out_chk.shape) == (1, 10), f"Unexpected output shape {tuple(out_chk.shape)}"
        n_m = sum(p.numel() for p in m_chk.parameters()) / 1e6
        print(f"[OK] Verified {BACKBONE} weights download & {IMG_SIZE}px forward ({n_m:.1f}M params, mean={dc['mean']}, std={dc['std']})")
        del m_chk, out_chk
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as exc:
        errors.append(
            f"Failed to download/load {BACKBONE} in timm {timm.__version__} ({exc!r}). "
            f"Fix: ensure Internet is ON and timm >= 1.0.20 (do NOT switch models)."
        )

if errors:
    msg = "\\n".join(f"  - {e}" for e in errors)
    raise RuntimeError(f"PREFLIGHT CHECK FAILED — fix these items before running:\\n{msg}")

print("\\nALL PREFLIGHT CHECKS PASSED! Proceeding to timed smoke check & quota auto-fit.")
'''

TRAIN_SCRIPT = '''"""AN2DL 26/27 DINOv3-Large DDP trainer (2x T4) with group-debiased 1/group_size weights,
AB_25 + r8 consensus teacher (>= 0.85), central 75% crop -> 384 (24x24=576 patch-16 tokens),
LLRD 0.82, CPU EMA 0.998, timed DDP/VRAM smoke check, quota-derived wall-time guard,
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
    # Strictly load ONLY the requested DINOv3-Large backbone (never silently switch models)
    name = cfg["backbone"]
    base_kwargs = {"pretrained": True, "num_classes": 10, "drop_path_rate": cfg["drop_path"]}
    errors = []
    for kwargs in (
        {**base_kwargs, "img_size": cfg["img_size"]},
        {**base_kwargs, "img_size": cfg["img_size"], "dynamic_img_size": True},
    ):
        try:
            model = timm.create_model(name, **kwargs)
            return name, model
        except Exception as exc:
            errors.append(f"{name}({list(kwargs.keys())}): {exc!r}")
    raise RuntimeError(f"Failed to load {name} in timm {timm.__version__}: " + " | ".join(errors))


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
    t_nb_start = float(cfg.get("t_nb_start", t_session))
    est_tta_sec_cfg = float(cfg.get("est_tta_seconds", 1900.0))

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

    # Build model on rank 0 first to avoid parallel HF cache race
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

    # Probe step to verify 384x384 forward/backward & freeze any unused param so DDP never fails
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
        (out_dir / "cfg.json").write_text(json.dumps(cfg_out, indent=2) + "\\n")
        log(
            f"[rank0] TTA done in {time.time()-t_tta:.1f}s | "
            f"total={(time.time()-t_nb_start)/3600:.2f}h | RUN COMPLETE exit=0"
        )

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
'''

RUN_CFG = {
    "run_name": "an2dl-dinov3l-best-s42",
    "backbone": "vit_large_patch16_dinov3.lvd1689m",
    "img_size": 384,
    "crop_fraction": 0.75,
    "max_epochs": 20,
    "min_epochs": 8,
    "epochs": 20,  # Auto-fitted after smoke test from GPU_HOURS_AVAILABLE
    "per_gpu_bs": 16,
    "grad_accum": 1,
    "lr": 6e-5,
    "layer_decay": 0.82,
    "head_lr_mult": 10.0,
    "weight_decay": 0.05,
    "warmup_epochs": 1,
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
    "seed": 42,
    "max_train_seconds": 28800,  # Overwritten dynamically from GPU_HOURS_AVAILABLE after smoke test
}

RUNNER_CODE = f'''import json, math, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

T_NB_START = time.time()
CET = timezone(timedelta(hours=1))

RUN = {repr(RUN_CFG)}
RUN["t_nb_start"] = T_NB_START
RUN["gpu_hours_available"] = float(GPU_HOURS_AVAILABLE)

train_list_path = FOUND["train_list.csv"]
sample_path = FOUND["sample_submission.csv"]
r8_path = FOUND["pseudo_r8.npy"]
teacher_path = FOUND["pseudo_ab25_consensus.npz"]

tl = pd.read_csv(train_list_path)
sample = pd.read_csv(sample_path, dtype={{"id": str}})
assert len(tl) == 3995 and tl["group"].nunique() == 3038
assert len(sample) == 14736 and list(sample.columns) == ["id", "label"] and sample["id"].is_unique

# Load AB_25 + r8 consensus pseudo-labels (AB_25 unboosted soft targets, argmax agree & conf >= 0.85)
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

# Load unsharpened r8 (and optional full AB_25) for post-run agreement reporting
p8_raw = np.load(r8_path, allow_pickle=False).astype(np.float64)
p8 = np.sqrt(np.clip(p8_raw, 0, None))
p8 /= p8.sum(axis=1, keepdims=True)
p_ab25 = None
if "ab25_unboosted_probs.npy" in FOUND:
    p_ab25 = np.load(FOUND["ab25_unboosted_probs.npy"], allow_pickle=False).astype(np.float64)

# Pre-decode timed DDP + VRAM smoke test (OOM fallback: 16/1 -> 8/2 -> 4/4)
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
            break
        print(f"OOM at per_gpu_bs={{bs_cand}} (ga={{ga_cand}}), retrying smaller batch...", flush=True)
        continue
    raise RuntimeError(f"Smoke check failed with exit code {{rc}}")
if smoke_info is None:
    raise RuntimeError("OOM at all candidate batch sizes (16/1, 8/2, 4/4)")

# Auto-fit epochs <= 20 to GPU_HOURS_AVAILABLE minus overhead minus 0.5 h margin
ws = int(smoke_info["world_size"])
global_step_bs = int(RUN["per_gpu_bs"]) * ws * int(RUN["grad_accum"])
n_tr = len(tl)
n_ps_epoch = min(int(n_tr * RUN["pseudo_frac"]), len(indices))
total_per_epoch = ((n_tr + n_ps_epoch) // global_step_bs) * global_step_bs
opt_steps_per_epoch = total_per_epoch // global_step_bs

sec_per_iter = float(smoke_info["sec_per_opt_step"])
sec_per_tta_batch = float(smoke_info["sec_per_tta_batch"])
est_ep_sec = sec_per_iter * opt_steps_per_epoch * 1.06          # +6% buffer for memmap/CPU stack
tta_batches_per_gpu = math.ceil((len(sample) / ws) / int(RUN["tta_bs"]))
est_tta_sec = sec_per_tta_batch * tta_batches_per_gpu * 1.10    # +10% buffer for H2D + merge
est_decode_sec = 420.0                                          # ~7 min PNG decode
est_misc_sec = 180.0                                            # ~3 min EMA save + validation
margin_sec = 0.5 * 3600.0                                       # 0.5 h safety margin
elapsed_so_far = time.time() - T_NB_START

# Cap budget by both user quota and Kaggle's 12 h session ceiling (11.75 h effective)
budget_sec = min(float(GPU_HOURS_AVAILABLE) * 3600.0, 11.75 * 3600.0)
overhead_sec = elapsed_so_far + est_decode_sec + est_tta_sec + est_misc_sec
avail_train_sec = budget_sec - overhead_sec - margin_sec
max_fit_epochs = int(avail_train_sec // est_ep_sec) if avail_train_sec > 0 else 0
chosen_epochs = min(int(RUN["max_epochs"]), max_fit_epochs)

if chosen_epochs < int(RUN["min_epochs"]):
    need_h_min = (overhead_sec + margin_sec + int(RUN["min_epochs"]) * est_ep_sec) / 3600.0
    raise RuntimeError(
        f"QUOTA AUTO-FIT ABORT: Only {{max_fit_epochs}} epochs fit in GPU_HOURS_AVAILABLE={{GPU_HOURS_AVAILABLE:.2f}} h "
        f"(minimum required: {{RUN['min_epochs']}} epochs).\\n"
        f"  Measured sec/iter    : {{sec_per_iter:.3f}} s -> ~{{est_ep_sec/60:.1f}} min/epoch\\n"
        f"  Projected D8 TTA     : ~{{est_tta_sec/60:.1f}} min\\n"
        f"  Overhead + 0.5h marg : {{(overhead_sec + margin_sec)/3600:.2f}} h\\n"
        f"  Minimum quota needed : ~{{need_h_min:.2f}} GPU hours for {{RUN['min_epochs']}} epochs."
    )

RUN["epochs"] = int(chosen_epochs)
RUN["est_tta_seconds"] = round(est_tta_sec, 1)
# Wall-time guard derived from the same budget: leaves full D8 TTA + save + >= 0.25h buffer even if GPUs slow down
RUN["max_train_seconds"] = int(max(1800.0, budget_sec - overhead_sec - 900.0))

est_train_sec = est_ep_sec * chosen_epochs
est_remaining_sec = est_decode_sec + est_train_sec + est_tta_sec + est_misc_sec
est_total_sec = elapsed_so_far + est_remaining_sec
proj_finish_cet = (datetime.now(timezone.utc) + timedelta(seconds=est_remaining_sec)).astimezone(CET)

print(
    f"smoke check PASSED | chosen_epochs={{chosen_epochs}}/{{RUN['max_epochs']}} (1 warmup + {{chosen_epochs-1}} cosine) "
    f"| bs={{RUN['per_gpu_bs']}} ga={{RUN['grad_accum']}} peak_vram={{smoke_info['peak_vram_gb']:.2f}}GB "
    f"| sec/iter={{sec_per_iter:.3f}}s | projected epoch={{est_ep_sec/60:.1f}} min "
    f"| projected training={{est_train_sec/3600:.2f}} h | projected D8 TTA={{est_tta_sec/60:.1f}} min "
    f"| projected total={{est_total_sec/3600:.2f}} h (budget={{budget_sec/3600:.2f}} h, guard={{RUN['max_train_seconds']/3600:.2f}} h) "
    f"| projected finish={{proj_finish_cet.strftime('%Y-%m-%d %H:%M CET')}}",
    flush=True,
)

# Decode all PNGs once into /kaggle/tmp_cache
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

# Launch 2-GPU DDP training (auto-fitted full cosine schedule + wall-time guard) + EMA save + parallel D8 TTA
env = dict(os.environ, RUN_CFG=json.dumps(RUN), SMOKE_ONLY="0", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
subprocess.run(cmd, env=env, check=True)

# Post-run validation & top-level export of test_seed42.npy to /kaggle/working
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
    "chosen_epochs": chosen_epochs,
    "class0_count": int((lbl == 0).sum()),
    "class0_share": float((lbl == 0).mean()),
    "agreement_r8": float((lbl == p8.argmax(1)).mean()),
    "agreement_ab25": None if p_ab25 is None else float((lbl == p_ab25.argmax(1)).mean()),
    "class_counts": np.bincount(lbl, minlength=10).tolist(),
}}
sample[["id"]].to_csv(folder / "test_ids.csv", index=False)
(folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\\n")

# Copy test_seed42.npy, test_ids.csv, and metrics.json to /kaggle/working root for 1-click download
shutil.copy2(folder / f"test_seed{{seed}}.npy", Path("/kaggle/working") / f"test_seed{{seed}}.npy")
shutil.copy2(folder / "test_ids.csv", Path("/kaggle/working/test_ids.csv"))
shutil.copy2(folder / "metrics.json", Path("/kaggle/working/metrics.json"))
print("FINAL METRICS:", json.dumps(metrics), flush=True)
print("READY TO DOWNLOAD: /kaggle/working/test_seed42.npy", flush=True)
'''


def main():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# AN2DL — DINOv3-Large Best Run (`384×384`, Quota Auto-Fit ≤20 Epochs, Seed 42)\n\n"
            "- **Goal:** Train `DINOv3-Large` (`vit_large_patch16_dinov3.lvd1689m`, 304M params, trained on LVD-1689M) as a brand-new orthogonal ViT family to blend with our CNN mega-ensemble, EVA-02-Base, DINOv2-Large, and EVA-02-Large.\n"
            "- **Model:** `vit_large_patch16_dinov3.lvd1689m` (central 75% crop → `384×384`, patch 16 → `24×24 = 576` tokens, own `default_cfg` mean/std, `seed=42`; never silently falls back to another model).\n"
            "- **Data & Teacher:** 3,995 cleaned rows (`train_list.csv`) with group-debiased `1/group_size` weights + **`AB_25 + r8 >= 0.85` consensus soft targets** (`youssefrabie22/an2dl-teacher-ab25`, 11,184 rows = 75.90%).\n"
            "- **Auto-Fit Schedule & Safety:** Edit `GPU_HOURS_AVAILABLE` in Cell 1 (default `10.0`). Preflight verifies GPUs, internet, all input files, **and** DINOv3 weights download. After a timed smoke test (`bs=16 → 8 → 4`), auto-selects `epochs = min(20, max_fit)` with a `0.5 h` margin (aborts if `< 8` fit), builds the full cosine schedule (`1` warmup epoch) for that exact count, saves EMA `0.998` weights **before** D8 TTA, and copies `/kaggle/working/test_seed42.npy`.\n"
            "- **Output to send Youssef:** Share the notebook with `youssefrabie22` and send `/kaggle/working/test_seed42.npy`."
        ),
        nbf.v4.new_markdown_cell(
            "### Step 1 — Set Your Remaining GPU Quota\n"
            "Edit `GPU_HOURS_AVAILABLE` below to match your remaining Kaggle GPU hours (default `10.0`)."
        ),
        nbf.v4.new_code_cell(QUOTA_CELL),
        nbf.v4.new_markdown_cell(
            "### Step 2 — Preflight Check (2× GPUs, Internet, Input Files & DINOv3 Weights Download)\n"
            "Verifies 2× Tesla T4 GPUs, Hugging Face internet access, all required files via glob search under `/kaggle/input`, and actual unauthenticated download + `384×384` forward of `vit_large_patch16_dinov3.lvd1689m`."
        ),
        nbf.v4.new_code_cell(PREFLIGHT_CODE),
        nbf.v4.new_markdown_cell(
            "### Step 3 — Write 2× T4 DDP DINOv3-Large Trainer (`train_big_vit.py`)\n"
            "Writes the DDP training and Dihedral-8 TTA script (group-debiased weights, `AB_25+r8` consensus soft targets, central 75% crop → `384×384`, LLRD `0.82`, CPU EMA `0.998`, timed smoke test, quota wall-time guard, per-epoch ETA)."
        ),
        nbf.v4.new_code_cell("%%writefile train_big_vit.py\n" + TRAIN_SCRIPT),
        nbf.v4.new_markdown_cell(
            "### Step 4 — Timed Smoke Test, Quota Auto-Fit, Training, EMA Save & D8 TTA\n"
            "Runs the pre-decode smoke check (`bs=16 → 8 → 4`), measures `sec/iter` & TTA speed, auto-fits `epochs ∈ [8, 20]` to `GPU_HOURS_AVAILABLE` with a `0.5 h` margin, trains with full cosine schedule, saves EMA weights before D8 TTA, and exports `/kaggle/working/test_seed42.npy`."
        ),
        nbf.v4.new_code_cell(RUNNER_CODE),
    ]

    out_path = OUT_DIR / "dinov3l-best.ipynb"
    nbf.write(nb, out_path)

    # Syntax-verify every code cell
    nb_chk = nbf.read(out_path, as_version=4)
    code_cells = 0
    for idx, cell in enumerate(nb_chk.cells):
        if cell.cell_type != "code":
            continue
        code_cells += 1
        src = cell.source
        lines = src.splitlines()
        src_to_check = "\n".join(lines[1:]) if lines and lines[0].startswith("%%writefile ") else src
        compile(src_to_check, f"{out_path.name}#cell{idx}", "exec")
        ast.parse(src_to_check)
    print(f"[SYNTAX OK] {out_path} ({len(nb_chk.cells)} cells, {code_cells} code cells compiled & parsed cleanly)")


if __name__ == "__main__":
    main()
