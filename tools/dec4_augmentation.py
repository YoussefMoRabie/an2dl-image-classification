"""Measure the recovered E13 image augmentation on CPU and stage photometric changes."""

import argparse
import io
import json
import runpy
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from next_phase_shift import BORDER, OUTPUT, ROOT


SOURCE = ROOT / "an2dl-dec4"
METRICS = ["laplacian_variance", "border_median", "border_std"]


def adapt_photometric(source):
    replacements = {
        "for sig in (0.6, 1.0, 1.6):\n            m = R(B) < bp / 3":
            "sigmas = cfg.get('blur_sigmas', (0.6, 1.0, 1.6))\n        for sig in sigmas:\n            m = R(B) < bp / len(sigmas)",
        'ped = (R(B, 1, 1, 1) * 2 - 1) * cfg.get("pedestal", 0.06)':
            'ped = (R(B, 1, 1, 1) * 2 - 1) * cfg.get("pedestal", 0.06) + cfg.get("pedestal_shift", 0.0)',
        'noise = R(B, 1, 1, 1) * cfg.get("noise", 0.02)':
            'noise_min = cfg.get("noise_min", 0.0)\n    noise = noise_min + R(B, 1, 1, 1).pow(cfg.get("noise_power", 1.0)) * (cfg.get("noise", 0.02) - noise_min)',
    }
    for before, after in replacements.items():
        if source.count(before) != 1:
            raise ValueError(f"Recovered source did not contain exactly one {before!r}")
        source = source.replace(before, after)
    return source


def stats(batch):
    y = .299 * batch[:, 0] + .587 * batch[:, 1] + .114 * batch[:, 2]
    lap = y[:, :-2, 1:-1] + y[:, 2:, 1:-1] + y[:, 1:-1, :-2] + y[:, 1:-1, 2:] - 4 * y[:, 1:-1, 1:-1]
    border = y[:, BORDER]
    return np.column_stack((lap.var(axis=(1, 2)), np.median(border, axis=1), border.std(axis=1)))


def sample_pixels(archive, raw, count, seed):
    rng = np.random.default_rng(seed)
    clean = raw.loc[raw.border_median.lt(.20)]
    ids = rng.choice(clean.id.to_numpy(), size=count, replace=True)
    unique = np.unique(ids)
    with ZipFile(archive) as data:
        files = {Path(p).stem: p for p in data.namelist() if Path(p).parent.name == "train" and p.endswith(".png")}
        images = np.empty((len(unique), 256, 256, 3), dtype=np.uint8)
        for index, key in enumerate(unique):
            with Image.open(io.BytesIO(data.read(files[key]))) as image:
                images[index] = image.convert("RGB")
    return images, np.searchsorted(unique, ids)


def measure(images, indices, function, config, seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    rows = []
    with torch.inference_mode():
        for start in range(0, len(indices), 32):
            batch = torch.from_numpy(images[indices[start:start + 32]]).permute(0, 3, 1, 2).float().div_(255)
            augmented = function(batch, config, torch, F)
            rows.append(stats(augmented.numpy()))
    return pd.DataFrame(np.concatenate(rows), columns=METRICS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--count", type=int, default=5120)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--settings", type=Path, help="JSON mapping candidate names to photometric settings")
    args = parser.parse_args()
    torch.set_num_threads(5)
    raw = pd.read_csv(OUTPUT / "train_shift_raw.csv", dtype={"id": str})
    model_dir = SOURCE / "an2dl-x-e13-cnxs320-full-pl5-s01/output"
    trainer = SOURCE / "src/train.py"
    original = runpy.run_path(str(trainer))["gpu_augment"]
    cfg_file = next(model_dir.glob("*/cfg.json"))
    config = json.loads(cfg_file.read_text())
    images, indexes = sample_pixels(args.archive, raw, args.count, args.seed)
    print(f"Decoded {len(images):,} unique filtered train images for {args.count:,} draws", flush=True)
    choices = {"original": {}} if args.settings is None else json.loads(args.settings.read_text())
    adapted = {}
    exec(compile(adapt_photometric(trainer.read_text()), str(trainer), "exec"), adapted)
    for name, changes in choices.items():
        function = original if name == "original" else adapted["gpu_augment"]
        result = measure(images, indexes, function, dict(config, **changes), args.seed)
        path = OUTPUT / f"augmentation_{name}_{args.count}_{args.seed}.csv"
        result.to_csv(path, index=False)
        print(name, result.quantile([.1, .5, .9]).to_json(), flush=True)


if __name__ == "__main__":
    main()
