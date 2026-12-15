"""Build and stage (do NOT launch) an inference-only 2x T4 Dihedral-4 TTA fallback notebook
that loads saved EMA weights from youssefrabie22/an2dl-big-dinov2l-crop75."""
import json
from pathlib import Path

from build_notebooks import cell, stage, write_notebook

ROOT = Path(__file__).resolve().parent.parent
RECOVERED = ROOT / "an2dl-dec4"
SLUG = "an2dl-big-dinov2l-d4-infer"
DATASETS = ["mohabahmedbahnassy/my-dataset", "mohabahmedbahnassy/an2dl-meta"]
KERNELS = ["youssefrabie22/an2dl-big-dinov2l-crop75"]

INFER_SCRIPT = r'''"""2x T4 parallel Dihedral-4 TTA inference loading saved DINOv2-Large EMA weights."""
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import timm
from timm.data import resolve_model_data_config

CACHE = Path("/kaggle/tmp_cache")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def center_crop(images, fraction):
    side = images.shape[-1]
    crop = 2 * round(side * fraction / 2)
    start = (side - crop) // 2
    return images[..., start:start + crop, start:start + crop]


def main():
    t0 = time.time()
    cfg = json.loads(os.environ["INFER_CFG"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    torch.cuda.set_device(local_rank)
    dev = torch.device(f"cuda:{local_rank}")
    if world_size > 1:
        dist.init_process_group(backend="nccl")

    out_dir = Path("/kaggle/working") / cfg["run_name"]
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        log(f"[rank0] timm={timm.__version__} torch={torch.__version__} world_size={world_size}")

    S = int(cfg["img_size"])
    crop_frac = float(cfg["crop_fraction"])
    model = timm.create_model(
        cfg["backbone"], pretrained=False, num_classes=10, img_size=S, dynamic_img_size=True
    )
    state = torch.load(cfg["ckpt_path"], map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    data_cfg = resolve_model_data_config(model)
    mean = torch.tensor(data_cfg["mean"], device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(data_cfg["std"], device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    model.to(dev).eval()

    def norm_resize(x):
        if x.shape[-1] != S:
            x = F.interpolate(x, size=(S, S), mode="bicubic", align_corners=False).clamp(0, 1)
        return (x - mean) / std

    Xte = np.load(CACHE / "Xte.npy", mmap_mode="r")
    n_test = len(Xte)
    half = n_test // world_size
    start_i = rank * half
    end_i = n_test if rank == world_size - 1 else (rank + 1) * half
    my_idx = np.arange(start_i, end_i)

    # Dihedral-4 (4 orthogonal rotations, no flip)
    views = [(k, False) for k in range(4)]
    bs = int(cfg["tta_bs"])
    part = np.zeros((len(my_idx), 10), dtype=np.float32)

    with torch.inference_mode():
        for s in range(0, len(my_idx), bs):
            xb_np = np.array(Xte[my_idx[s:s + bs]], copy=True)
            xb = torch.from_numpy(xb_np).to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
            xb = center_crop(xb, crop_frac)
            acc = 0
            for k, fl in views:
                v = torch.rot90(xb, k, dims=(2, 3))
                if fl:
                    v = torch.flip(v, dims=(3,))
                with torch.autocast("cuda", dtype=torch.float16):
                    acc = acc + model(norm_resize(v)).float().softmax(dim=1)
            part[s:s + len(xb)] = (acc / len(views)).cpu().numpy()
            if rank == 0 and ((s // bs) % 50 == 0 or s + bs >= len(my_idx)):
                log(f"[rank0] D4 TTA {min(s + bs, len(my_idx))}/{len(my_idx)} elapsed={time.time()-t0:.1f}s")

    np.save(out_dir / f"_tta_rank{rank}.npy", part)
    if world_size > 1:
        dist.barrier()

    if rank == 0:
        preds = np.concatenate([np.load(out_dir / f"_tta_rank{r}.npy") for r in range(world_size)], axis=0)
        for r in range(world_size):
            (out_dir / f"_tta_rank{r}.npy").unlink(missing_ok=True)
        assert preds.shape == (n_test, 10) and np.isfinite(preds).all() and (preds >= 0).all()
        preds = (preds / preds.sum(axis=1, keepdims=True)).astype(np.float32)
        np.save(out_dir / "test_seed42.npy", preds)
        log(f"[rank0] D4 TTA COMPLETE in {time.time()-t0:.1f}s | exit=0")

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
'''

LAUNCHER = r'''import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch

assert torch.cuda.device_count() == 2, f"Expected 2 GPUs, got {torch.cuda.device_count()}"

def find_file(name):
    for dp, _, fn in os.walk("/kaggle/input", followlinks=True):
        if name in fn:
            return Path(dp) / name
    raise FileNotFoundError(name)

ckpt_path = find_file("model_ema_seed42.pt")
sample_path = find_file("sample_submission.csv")
r8_path = find_file("pseudo_r8.npy")
r9_path = find_file("pseudo_r9.npy")
print(f"Found checkpoint: {ckpt_path} ({ckpt_path.stat().st_size/1e6:.1f} MB)", flush=True)

sample = pd.read_csv(sample_path, dtype={"id": str})
assert len(sample) == 14736 and list(sample.columns) == ["id", "label"] and sample["id"].is_unique

# Decode test PNGs only
cache = Path("/kaggle/tmp_cache")
cache.mkdir(parents=True, exist_ok=True)
data_root = sample_path.parent
paths = [str(data_root / "test" / f"{i}.png") for i in sample["id"]]
t0 = time.time()
out = np.empty((len(paths), 256, 256, 3), dtype=np.uint8)
def rd(i):
    with Image.open(paths[i]) as im:
        out[i] = np.asarray(im.convert("RGB"))
with ThreadPoolExecutor(8) as ex:
    list(ex.map(rd, range(len(paths)), chunksize=64))
np.save(cache / "Xte.npy", out)
print(f"Decoded 14736 test images in {time.time()-t0:.1f}s", flush=True)

CFG = {
    "run_name": "an2dl-big-dinov2l-d4-infer",
    "backbone": "vit_large_patch14_reg4_dinov2.lvd142m",
    "img_size": 336,
    "crop_fraction": 0.75,
    "tta": 4,
    "tta_bs": 32,
    "ckpt_path": str(ckpt_path),
}
env = dict(os.environ, INFER_CFG=json.dumps(CFG), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2", "infer_dinov2_d4.py"]
subprocess.run(cmd, env=env, check=True)

def unsharpen(path):
    arr = np.load(path, allow_pickle=False).astype(np.float64)
    p = np.sqrt(np.clip(arr, 0, None))
    return p / p.sum(axis=1, keepdims=True)

p8 = unsharpen(r8_path)
p9 = unsharpen(r9_path)
folder = Path("/kaggle/working") / CFG["run_name"]
preds = np.load(folder / "test_seed42.npy", allow_pickle=False)
lbl = preds.argmax(1)
metrics = {
    "run_name": CFG["run_name"],
    "tta": 4,
    "class0_count": int((lbl == 0).sum()),
    "class0_share": float((lbl == 0).mean()),
    "agreement_r8": float((lbl == p8.argmax(1)).mean()),
    "agreement_r9": float((lbl == p9.argmax(1)).mean()),
    "class_counts": np.bincount(lbl, minlength=10).tolist(),
}
sample[["id"]].to_csv(folder / "test_ids.csv", index=False)
(folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
print("FINAL METRICS:", json.dumps(metrics), flush=True)
'''


def main():
    compile(INFER_SCRIPT, "infer_dinov2_d4.py", "exec")
    compile(LAUNCHER, "launcher_dinov2_d4.py", "exec")
    title = SLUG.replace("-", " ").title()
    nb_path = RECOVERED / "notebooks" / f"{SLUG}.ipynb"
    cells = [
        cell(f"# {title}", "markdown"),
        cell("%%writefile infer_dinov2_d4.py\n" + INFER_SCRIPT),
        cell(LAUNCHER),
    ]
    write_notebook(nb_path, cells)
    stage_dir = RECOVERED / "staged-dec7" / SLUG
    stage(stage_dir, nb_path, SLUG, title, DATASETS, kernels=KERNELS)
    meta_path = stage_dir / "kernel-metadata.json"
    meta = json.loads(meta_path.read_text())
    meta.update(enable_internet=True, is_private=True, enable_gpu=True, machine_shape="NvidiaTeslaT4")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Staged fallback (NOT launched): {stage_dir}")


if __name__ == "__main__":
    main()
