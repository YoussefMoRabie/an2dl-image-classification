"""Add 16 full-frame views to the existing 16 crop views of saved students."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch

from dec5_inference import image_batch, imagenet_norm, views


@torch.inference_mode()
def run():
    gpu = int(sys.argv[1])
    plan = json.loads(Path(sys.argv[2]).read_text())
    out = Path("/kaggle/working/multicrop")
    images = np.load("/kaggle/multicrop_cache/test.npy", allow_pickle=False, mmap_mode="r")
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    for job in plan["jobs"][gpu::2]:
        source = Path(job["source"])
        config = json.loads((source / "cfg.json").read_text())
        base = np.load(source / f"test_fold{job['slot']}.npy", allow_pickle=False)
        assert base.shape == (len(images), 10) and np.isfinite(base).all()
        assert np.allclose(base.sum(1), 1, atol=1e-5)
        model = timm.create_model(config["backbone"], pretrained=False, num_classes=10)
        state = torch.load(source / f"model_fold{job['slot']}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.to(device, memory_format=torch.channels_last).eval()
        full = np.empty_like(base)
        for start in range(0, len(images), 32):
            batch = image_batch(images[start:start+32].copy(), device)
            total = 0
            for view in views(batch, 16):
                with torch.autocast("cuda", dtype=torch.float16):
                    total = total + model(imagenet_norm(view)).float().softmax(1)
            full[start:start+len(batch)] = (total / 16).cpu().numpy()
        mixed = (base + full) / 2
        assert np.isfinite(mixed).all() and np.allclose(mixed.sum(1), 1, atol=1e-5)
        destination = out / job["slug"]
        destination.mkdir(parents=True, exist_ok=True)
        np.save(destination / f"test_fold{job['slot']}.npy", mixed)
        print(f"{job['slug']} seed {config['seed'] + job['slot']} done", flush=True)
        del model, state
        torch.cuda.empty_cache()


if __name__ == "__main__":
    run()
