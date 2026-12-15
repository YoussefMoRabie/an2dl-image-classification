"""Compute the missing TTA views on CPU while the Kaggle check waits for a slot."""
import argparse
import io
import json
from itertools import islice
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image

from dec5_inference import image_batch, imagenet_norm, views
from dec5_label_shift import ARTIFACTS, CV_ARM, RECOVERED
from dec5_rotation_benchmark import summarize

STATUS = ARTIFACTS / "r7_jobs.json"
SLUG = "an2dl-r7-rotation-audit"


def still_needs_fallback():
    stage = json.loads(STATUS.read_text())[SLUG]["status"]
    return stage not in {"RUNNING", "COMPLETE"}


@torch.inference_mode()
def run(archive_path, destination):
    destination.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    labels = pd.read_csv(RECOVERED / "meta/train_list.csv")
    with ZipFile(archive_path) as archive:
        entries = {Path(p).stem: p for p in archive.namelist() if p.endswith(".png")}
        for fold in (0, 1):
            ids = np.load(CV_ARM / f"oof_idx_fold{fold}.npy", allow_pickle=False)
            held = labels.iloc[ids]
            mask = held.is_eval.astype(bool).to_numpy()
            held = held.loc[mask, ["id", "label"]]
            original = np.load(CV_ARM / f"oof_fold{fold}.npy", allow_pickle=False)[mask]
            model = timm.create_model("convnext_small.fb_in22k_ft_in1k", pretrained=False, num_classes=10)
            model.load_state_dict(torch.load(CV_ARM / f"model_fold{fold}.pt", map_location="cpu", weights_only=True))
            model.to(memory_format=torch.channels_last).eval()
            batches = []
            for start in range(0, len(held), 16):
                if not still_needs_fallback():
                    print("Kaggle acquired the GPU slot. CPU fallback stopped.", flush=True)
                    return
                slot = destination / f"batch_{fold}_{start:03d}.npy"
                if slot.exists():
                    batches.append(np.load(slot, allow_pickle=False))
                    continue
                batch = []
                index = held.id.iloc[start:start+16]
                for ident in index:
                    with Image.open(io.BytesIO(archive.read(entries[ident]))) as image:
                        batch.append(np.asarray(image.convert("RGB")))
                images = image_batch(np.stack(batch), "cpu")
                base = original[start:start+len(batch)]
                accumulated = torch.from_numpy(base.copy() * 8)
                predictions = [base]
                for count, view in enumerate(islice(views(images, 32), 8, None), 9):
                    accumulated += model(imagenet_norm(view)).softmax(1)
                    if count in (16, 32):
                        predictions.append(accumulated.numpy() / count)
                batch_probabilities = np.array(predictions)
                with slot.with_suffix(".part").open("wb") as stream:
                    np.save(stream, batch_probabilities)
                slot.with_suffix(".part").replace(slot)
                batches.append(batch_probabilities)
                print(f"CPU fallback fold {fold} rows {min(start+16, len(held))}/{len(held)}", flush=True)
            probs = np.concatenate(batches, axis=1)
            assert probs.shape == (3, len(held), 10) and np.allclose(probs.sum(2), 1, atol=1e-5)
            np.save(destination / f"rotation_fold{fold}.npy", probs)
            held.to_csv(destination / f"rotation_fold{fold}.csv", index=False)
    results = summarize(destination)
    (destination / "rotation_metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    run(args.archive, args.destination)
