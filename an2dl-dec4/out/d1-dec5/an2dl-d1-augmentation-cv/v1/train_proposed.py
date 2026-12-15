"""AN2DL 26/27 galaxy classifier: k-fold fine-tuning with GPU augmentation,
EMA, dihedral TTA, and optional soft pseudo-labels on the test set.

Runs on Kaggle (2x T4): the launcher splits folds across visible GPUs, one
worker process per GPU. All decisions about which training rows / labels /
folds to use come from `train_list.csv` (built locally from EDA) so this file
only trains and predicts.

Outputs in /kaggle/working/<run_name>/:
  oof.npy        (n_train_list, 10) dihedral-TTA probs for each row's val fold
  test_fold{k}.npy  (n_test, 10) per fold test probs
  test.npy       mean over folds
  log_fold{k}.csv
"""
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

CFG = {
    "run_name": "r01",
    "backbone": "convnext_small.fb_in22k_ft_in1k",
    "img_size": 256,          # model input; source images are 256
    "epochs": 30,
    "batch_size": 32,
    "lr": 1e-4,               # backbone peak lr
    "head_lr_mult": 10.0,
    "weight_decay": 0.05,
    "warmup_epochs": 1,
    "label_smoothing": 0.1,
    "mix_prob": 0.5,          # prob of mixup/cutmix per batch
    "ema_decay": 0.999,
    "drop_path": 0.2,
    "folds": [0, 1, 2, 3, 4],
    "n_folds": 5,
    "seed": 42,
    "pseudo_file": None,      # path to npy (n_test,10) soft labels
    "pseudo_thresh": 0.0,     # min max-prob to keep a pseudo sample
    "pseudo_weight": 1.0,
    "pseudo_frac": 1.0,       # fraction of epoch steps drawn from pseudo set relative to train size
    "full_fit": False,        # train on all rows (no val) -> only test preds
    "rot_aug": True,
    "color_aug": 0.15,
    "blur_p": 0.5,
    "hue_p": 0.5,
    "sat_aug": 0.3,
    "pedestal": 0.06,
    "noise": 0.02,
    "tta": 8,
    "channels_last": True,
}


CACHE = Path("/kaggle/tmp_cache")  # outside /kaggle/working so it is not saved as output


def build_cache():
    """Decode all PNGs once (launcher) so GPU workers just np.load them."""
    if (CACHE / "Xte.npy").exists():
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    tl = pd.read_csv(find_root("train_list.csv") / "train_list.csv")
    data_root = find_root("sample_submission.csv")
    sub = pd.read_csv(data_root / "sample_submission.csv")
    t0 = time.time()
    np.save(CACHE / "Xtr.npy", load_images([str(data_root / "train" / f"{i}.png") for i in tl["id"]]))
    np.save(CACHE / "Xte.npy", load_images([str(data_root / "test" / f"{i}.png") for i in sub["id"]]))
    log(f"decoded {len(tl)}+{len(sub)} images in {time.time()-t0:.0f}s")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def find_root(name):
    for dp, dn, fn in os.walk("/kaggle/input", followlinks=True):
        if name in fn:
            return Path(dp)
    raise FileNotFoundError(name)


def load_images(paths, threads=8):
    from PIL import Image

    out = np.empty((len(paths), 256, 256, 3), dtype=np.uint8)

    def rd(i):
        with Image.open(paths[i]) as im:
            out[i] = np.asarray(im.convert("RGB"))

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(rd, range(len(paths)), chunksize=64))
    return out


# --------------------------------------------------------------------------
# GPU augmentation
# --------------------------------------------------------------------------
def gpu_augment(x, cfg, torch, F):
    """x: float (B,3,H,W) in [0,1] on GPU."""
    B = x.shape[0]
    dev = x.device
    # dihedral
    k = np.random.randint(4)
    x = torch.rot90(x, k, dims=(2, 3))
    if np.random.rand() < 0.5:
        x = torch.flip(x, dims=(3,))
    if cfg["rot_aug"]:
        ang = (torch.rand(B, device=dev) * 2 - 1) * math.pi
        scale = 1.0 / (0.9 + torch.rand(B, device=dev) * 0.2)  # zoom 0.9..1.1
        tx = (torch.rand(B, device=dev) * 2 - 1) * 0.06
        ty = (torch.rand(B, device=dev) * 2 - 1) * 0.06
        cos, sin = torch.cos(ang) * scale, torch.sin(ang) * scale
        theta = torch.stack(
            [torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1
        )
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    x = photometric(x, cfg, torch, F)
    return x


def hue_rotate(x, ang, torch):
    """Rotate chroma in YIQ space. x (B,3,H,W), ang (B,) radians."""
    M = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]],
                     device=x.device, dtype=x.dtype)
    Minv = torch.linalg.inv(M)
    yiq = torch.einsum("ij,bjhw->bihw", M, x)
    c, s = torch.cos(ang).view(-1, 1, 1), torch.sin(ang).view(-1, 1, 1)
    i2 = yiq[:, 1] * c - yiq[:, 2] * s
    q2 = yiq[:, 1] * s + yiq[:, 2] * c
    yiq = torch.stack([yiq[:, 0], i2, q2], 1)
    return torch.einsum("ij,bjhw->bihw", Minv, yiq)


def gauss_blur(x, sig, torch, F):
    ks = 2 * int(math.ceil(2.5 * sig)) + 1
    ax = torch.arange(ks, device=x.device, dtype=x.dtype) - ks // 2
    g = torch.exp(-(ax ** 2) / (2 * sig ** 2))
    g = g / g.sum()
    p = ks // 2
    xb = F.conv2d(F.pad(x, (p, p, 0, 0), mode="reflect"), g.view(1, 1, 1, ks).repeat(3, 1, 1, 1), groups=3)
    return F.conv2d(F.pad(xb, (0, 0, p, p), mode="reflect"), g.view(1, 1, ks, 1).repeat(3, 1, 1, 1), groups=3)


def photometric(x, cfg, torch, F, gen=None):
    """Test-like shifts: hue rotation, blur, pedestal/gain, gamma, saturation, noise."""
    B = x.shape[0]
    dev = x.device
    R = lambda *s: torch.rand(*s, device=dev, generator=gen)
    hp = cfg.get("hue_p", 0.5)
    if hp > 0:
        m = (R(B) < hp).float()
        ang = (R(B) * 2 - 1) * math.pi * m
        x = hue_rotate(x, ang, torch)
    sat = 1 + (R(B, 1, 1, 1) * 2 - 1) * cfg.get("sat_aug", 0.3)
    gray = x.mean(1, keepdim=True)
    x = gray + (x - gray) * sat
    bp = cfg["blur_p"]
    if bp > 0:
        sigmas = cfg.get('blur_sigmas', (0.6, 1.0, 1.6))
        for sig in sigmas:
            m = R(B) < bp / len(sigmas)
            if m.any():
                x = x.clone()
                x[m] = gauss_blur(x[m], sig, torch, F)
    c = cfg["color_aug"]
    if c > 0:
        gain = 1 + (R(B, 1, 1, 1) * 2 - 1) * c
        chan = 1 + (R(B, 3, 1, 1) * 2 - 1) * c * 0.3
        ped = (R(B, 1, 1, 1) * 2 - 1) * cfg.get("pedestal", 0.06) + cfg.get("pedestal_shift", 0.0)
        gamma = torch.exp((R(B, 1, 1, 1) * 2 - 1) * c)
        x = (x.clamp(1e-4, 1) ** gamma) * gain * chan + ped
    noise_min = cfg.get("noise_min", 0.0)
    noise = noise_min + R(B, 1, 1, 1).pow(cfg.get("noise_power", 1.0)) * (cfg.get("noise", 0.02) - noise_min)
    x = x + torch.randn(x.shape, device=dev, generator=gen) * noise
    return x.clamp(0, 1)


def _unused_old_color(x, cfg, torch, F):
    B = x.shape[0]
    dev = x.device
    c = cfg["color_aug"]
    if c > 0:
        bright = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * c
        chan = 1 + (torch.rand(B, 3, 1, 1, device=dev) * 2 - 1) * c * 0.3
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        contrast = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * c
        gamma = torch.exp((torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * c)
        x = ((x - mean) * contrast + mean) * bright * chan
        x = x.clamp(1e-4, 1) ** gamma
    if cfg["blur_p"] > 0:
        m = (torch.rand(B, device=dev) < cfg["blur_p"])
        if m.any():
            sig = float(np.random.uniform(0.3, 1.2))
            ks = 5
            ax = torch.arange(ks, device=dev, dtype=x.dtype) - ks // 2
            g = torch.exp(-(ax ** 2) / (2 * sig ** 2))
            g = g / g.sum()
            kx = g.view(1, 1, 1, ks).repeat(3, 1, 1, 1)
            ky = g.view(1, 1, ks, 1).repeat(3, 1, 1, 1)
            xb = F.conv2d(F.pad(x[m], (2, 2, 0, 0), mode="reflect"), kx, groups=3)
            xb = F.conv2d(F.pad(xb, (0, 0, 2, 2), mode="reflect"), ky, groups=3)
            x = x.clone()
            x[m] = xb
    noise = torch.rand(B, 1, 1, 1, device=dev) * 0.02
    x = x + torch.randn_like(x) * noise
    return x.clamp(0, 1)


def mix_batch(x, y, torch):
    """y: soft targets (B,C). Returns mixed x, y."""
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


# --------------------------------------------------------------------------
# Worker: trains a list of folds on one GPU
# --------------------------------------------------------------------------
def worker(gpu, folds, cfg, out_dir):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import torch
    import torch.nn.functional as F
    import timm
    from timm.utils import ModelEmaV2
    from sklearn.metrics import f1_score

    torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda")
    out_dir = Path(out_dir)

    meta_root = find_root("train_list.csv")
    data_root = find_root("sample_submission.csv")
    tl = pd.read_csv(meta_root / "train_list.csv")
    sub = pd.read_csv(data_root / "sample_submission.csv")
    Xtr = np.load(CACHE / "Xtr.npy")
    Xte = np.load(CACHE / "Xte.npy")
    log(f"[gpu{gpu}] images loaded from cache: train {Xtr.shape} test {Xte.shape}")

    y_tr = tl["label"].values.astype(np.int64)
    w_tr = tl["weight"].values.astype(np.float32) if "weight" in tl else np.ones(len(tl), np.float32)
    fold_col = tl["fold"].values
    is_eval = tl["is_eval"].values.astype(bool) if "is_eval" in tl else np.ones(len(tl), bool)

    pseudo = None
    if cfg.get("pseudo_file"):
        pp = np.load(find_root(cfg["pseudo_file"]) / cfg["pseudo_file"])
        keep = pp.max(1) >= cfg["pseudo_thresh"]
        pseudo = (np.where(keep)[0], pp[keep].astype(np.float32))
        log(f"[gpu{gpu}] pseudo samples kept: {keep.sum()}")

    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    S = cfg["img_size"]

    def prep(xb_uint8):
        x = torch.from_numpy(xb_uint8).to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        return x

    def norm(x):
        if S != x.shape[-1]:
            x = F.interpolate(x, size=(S, S), mode="bicubic", align_corners=False).clamp(0, 1)
        x = (x - mean) / std
        if cfg["channels_last"]:
            x = x.contiguous(memory_format=torch.channels_last)
        return x

    SHIFT_CFG = {"hue_p": 0.35, "sat_aug": 0.2, "blur_p": 0.6, "color_aug": 0.1, "pedestal": 0.04, "noise": 0.01}

    @torch.no_grad()
    def predict(model, X, idx, tta, shift=False):
        model.eval()
        out = np.zeros((len(idx), 10), np.float32)
        bs = 128
        views = [(k, f) for f in (False, True) for k in range(4)][:tta]
        gen = torch.Generator(device=dev)
        gen.manual_seed(1234)
        for s in range(0, len(idx), bs):
            xb = prep(X[idx[s:s + bs]])
            if shift:
                xb = photometric(xb, SHIFT_CFG, torch, F, gen=gen)
            acc = 0
            for k, f in views:
                v = torch.rot90(xb, k, dims=(2, 3))
                if f:
                    v = torch.flip(v, dims=(3,))
                with torch.autocast("cuda", dtype=torch.float16):
                    acc = acc + model(norm(v)).float().softmax(1)
            out[s:s + len(xb)] = (acc / len(views)).cpu().numpy()
        return out

    for fold in folds:
        torch.manual_seed(cfg["seed"] + fold)
        np.random.seed(cfg["seed"] + fold)
        if cfg["full_fit"]:
            tr_idx = np.arange(len(tl))
            va_idx = np.array([], dtype=np.int64)
        else:
            tr_idx = np.where(fold_col != fold)[0]
            va_idx = np.where((fold_col == fold) & is_eval)[0]
        log(f"[gpu{gpu}] fold {fold}: train {len(tr_idx)} val {len(va_idx)}")

        model = timm.create_model(cfg["backbone"], pretrained=True, num_classes=10,
                                  drop_path_rate=cfg["drop_path"], **(cfg.get("model_kwargs") or {}))
        model.to(dev)
        if cfg["channels_last"]:
            model = model.to(memory_format=torch.channels_last)
        cls = model.get_classifier()
        head_ids = set(id(p) for p in cls.parameters())
        if cfg.get("layer_decay"):
            # ViT-style fine-tuning: lower lr for earlier blocks, head gets head_lr_mult on top
            from timm.optim import param_groups_layer_decay
            groups = param_groups_layer_decay(model, weight_decay=cfg["weight_decay"],
                                              layer_decay=cfg["layer_decay"])
            for g in groups:
                g["lr"] = cfg["lr"] * g.pop("lr_scale", 1.0)
                if any(id(p) in head_ids for p in g["params"]):
                    g["lr"] *= cfg["head_lr_mult"]
            opt = torch.optim.AdamW(groups)
        else:
            bb = [p for p in model.parameters() if id(p) not in head_ids]
            hd = [p for p in model.parameters() if id(p) in head_ids]
            opt = torch.optim.AdamW(
                [{"params": bb, "lr": cfg["lr"]}, {"params": hd, "lr": cfg["lr"] * cfg["head_lr_mult"]}],
                weight_decay=cfg["weight_decay"],
            )
        base_lrs = [g["lr"] for g in opt.param_groups]
        ema = ModelEmaV2(model, decay=cfg["ema_decay"])
        scaler = torch.cuda.amp.GradScaler()

        bs = cfg["batch_size"]
        n_pseudo_per_epoch = int(len(tr_idx) * cfg["pseudo_frac"]) if pseudo is not None else 0
        steps_per_epoch = (len(tr_idx) + n_pseudo_per_epoch) // bs
        total = steps_per_epoch * cfg["epochs"]
        warm = steps_per_epoch * cfg["warmup_epochs"]
        ls = cfg["label_smoothing"]
        eye = np.eye(10, dtype=np.float32)
        rows = []
        step = 0
        for ep in range(cfg["epochs"]):
            model.train()
            t0 = time.time()
            # build epoch sample list: (source, index, target, weight)
            perm = np.random.permutation(tr_idx)
            items_x = [("tr", i) for i in perm]
            if pseudo is not None:
                pi = np.random.choice(len(pseudo[0]), n_pseudo_per_epoch, replace=False)
                items_x += [("ps", j) for j in pi]
                np.random.shuffle(items_x)
            tl_sum, tl_n = 0.0, 0

            def make_batch(s):
                chunk = items_x[s * bs:(s + 1) * bs]
                xb = np.stack([Xtr[i] if src == "tr" else Xte[pseudo[0][i]] for src, i in chunk])
                yb = np.stack([
                    eye[y_tr[i]] * (1 - ls) + ls / 10 if src == "tr" else pseudo[1][i]
                    for src, i in chunk
                ])
                wb = np.array([w_tr[i] if src == "tr" else cfg["pseudo_weight"] for src, i in chunk], np.float32)
                return (torch.from_numpy(xb).pin_memory(), torch.from_numpy(yb).pin_memory(),
                        torch.from_numpy(wb).pin_memory(), len(chunk))

            pool = ThreadPoolExecutor(2)
            futs = [pool.submit(make_batch, s) for s in range(min(4, steps_per_epoch))]
            for s in range(steps_per_epoch):
                xb_t, yb_t, wb_t, nb = futs[s].result()
                if s + 4 < steps_per_epoch:
                    futs.append(pool.submit(make_batch, s + 4))
                chunk = range(nb)
                x = xb_t.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
                y = yb_t.to(dev, non_blocking=True)
                w = wb_t.to(dev, non_blocking=True)
                x = gpu_augment(x, cfg, torch, F)
                if np.random.rand() < cfg["mix_prob"]:
                    x, y = mix_batch(x, y, torch)
                # lr schedule
                if step < warm:
                    f = (step + 1) / warm
                else:
                    f = 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
                    f = max(f, 0.01)
                for g, b in zip(opt.param_groups, base_lrs):
                    g["lr"] = b * f
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(norm(x))
                loss_vec = -(y * F.log_softmax(logits.float(), 1)).sum(1)
                loss = (loss_vec * w).sum() / w.sum()
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
                ema.update(model)
                step += 1
                tl_sum += loss.item() * len(chunk)
                tl_n += len(chunk)
            pool.shutdown()
            row = {"epoch": ep, "train_loss": tl_sum / tl_n, "time": time.time() - t0}
            if len(va_idx) and (ep % 3 == 2 or ep >= cfg["epochs"] - 4):
                pv = predict(ema.module, Xtr, va_idx, 1)
                row["val_acc"] = float((pv.argmax(1) == y_tr[va_idx]).mean())
                row["val_wf1"] = float(f1_score(y_tr[va_idx], pv.argmax(1), average="weighted"))
                pv = predict(ema.module, Xtr, va_idx, 1, shift=True)
                row["sval_acc"] = float((pv.argmax(1) == y_tr[va_idx]).mean())
                row["sval_wf1"] = float(f1_score(y_tr[va_idx], pv.argmax(1), average="weighted"))
            rows.append(row)
            log(f"[gpu{gpu}] f{fold} " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
            pd.DataFrame(rows).to_csv(out_dir / f"log_fold{fold}.csv", index=False)

        m = ema.module
        if len(va_idx):
            # predict ALL rows of this fold (incl. non-eval rows) for oof
            all_va = np.where(fold_col == fold)[0]
            pv = predict(m, Xtr, all_va, cfg["tta"])
            np.save(out_dir / f"oof_fold{fold}.npy", pv)
            np.save(out_dir / f"oof_idx_fold{fold}.npy", all_va)
            ev = is_eval[all_va]
            log(f"[gpu{gpu}] f{fold} TTA val acc={(pv[ev].argmax(1)==y_tr[all_va][ev]).mean():.4f} "
                f"wf1={f1_score(y_tr[all_va][ev], pv[ev].argmax(1), average='weighted'):.4f}")
        pt = predict(m, Xte, np.arange(len(Xte)), cfg["tta"])
        np.save(out_dir / f"test_fold{fold}.npy", pt)
        if cfg.get("save_weights"):
            torch.save(m.state_dict(), out_dir / f"model_fold{fold}.pt")
        del model, ema, opt
        torch.cuda.empty_cache()
    log(f"[gpu{gpu}] done")


def main():
    cfg = dict(CFG)
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        gpu = int(sys.argv[2])
        folds = json.loads(sys.argv[3])
        cfg = json.loads(Path(sys.argv[4]).read_text())
        worker(gpu, folds, cfg, sys.argv[5])
        return
    # launcher
    override = os.environ.get("RUN_CFG")
    if override:
        cfg.update(json.loads(override))
    import subprocess
    import torch

    for dp, dn, fn in os.walk("/kaggle/input", followlinks=True):
        if dp.count("/") <= 5:
            log("INPUT", dp, dn[:5], fn[:5])
    build_cache()
    out_dir = Path("/kaggle/working") / cfg["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cfg.json").write_text(json.dumps(cfg, indent=2))
    n_gpu = max(1, torch.cuda.device_count())
    folds = cfg["folds"]
    splits = [folds[i::n_gpu] for i in range(n_gpu)]
    log(f"launching {n_gpu} workers: {splits}")
    procs = []
    for g, fs in enumerate(splits):
        if not fs:
            continue
        procs.append(subprocess.Popen(
            [sys.executable, __file__, "--worker", str(g), json.dumps(fs), str(out_dir / "cfg.json"), str(out_dir)]
        ))
    codes = [p.wait() for p in procs]
    log(f"worker exit codes {codes}")

    # merge
    tl = pd.read_csv(find_root("train_list.csv") / "train_list.csv")
    tests = [np.load(out_dir / f"test_fold{f}.npy") for f in folds if (out_dir / f"test_fold{f}.npy").exists()]
    if tests:
        np.save(out_dir / "test.npy", np.mean(tests, 0))
    if not cfg["full_fit"]:
        oof = np.full((len(tl), 10), np.nan, np.float32)
        for f in folds:
            p = out_dir / f"oof_fold{f}.npy"
            if p.exists():
                oof[np.load(out_dir / f"oof_idx_fold{f}.npy")] = np.load(p)
        np.save(out_dir / "oof.npy", oof)
        from sklearn.metrics import f1_score
        ev = (~np.isnan(oof[:, 0])) & (tl["is_eval"].values.astype(bool) if "is_eval" in tl else True)
        y = tl["label"].values
        log(f"OOF acc={(oof[ev].argmax(1)==y[ev]).mean():.4f} "
            f"wf1={f1_score(y[ev], oof[ev].argmax(1), average='weighted'):.4f} "
            f"mf1={f1_score(y[ev], oof[ev].argmax(1), average='macro'):.4f}")
    if tests:
        sub = pd.read_csv(find_root("sample_submission.csv") / "sample_submission.csv")
        sub["label"] = np.mean(tests, 0).argmax(1)
        sub.to_csv(Path("/kaggle/working") / f"submission_{cfg['run_name']}.csv", index=False)
    if any(codes):
        sys.exit(1)


if __name__ == "__main__":
    main()
