"""Score nested rotation views with the two frozen D1-A fold checkpoints."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import f1_score

from dec5_inference import image_batch, imagenet_norm, views


@torch.inference_mode()
def predict(model, images, device):
    output = np.empty((3, len(images), 10), dtype=np.float32)
    batch_size = 16
    for start in range(0, len(images), batch_size):
        batch = np.stack(images[start:start+batch_size])
        acc = 0
        for n, view in enumerate(views(image_batch(batch, device), 32), 1):
            with torch.autocast("cuda", dtype=torch.float16):
                acc = acc + model(imagenet_norm(view)).float().softmax(1)
            if n in (8, 16, 32):
                output[(8, 16, 32).index(n), start:start+len(batch)] = (acc / n).cpu().numpy()
    return output


def main():
    import timm

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", type=int)
    parser.add_argument("labels", type=Path)
    parser.add_argument("image_directory", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", type=int)
    args = parser.parse_args()
    device_id = args.fold if args.device is None else args.device
    torch.cuda.set_device(device_id)
    device = torch.device(f"cuda:{device_id}")
    labels = pd.read_csv(args.labels)
    labels = labels.loc[labels.fold.eq(args.fold) & labels.is_eval.astype(bool)].reset_index(drop=True)
    model = timm.create_model("convnext_small.fb_in22k_ft_in1k", pretrained=False, num_classes=10)
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cpu"))
    model = model.to(device, memory_format=torch.channels_last).eval()
    images = []
    for ident in labels.id:
        with Image.open(args.image_directory / f"{ident}.png") as image:
            images.append(np.asarray(image.convert("RGB")))
    probabilities = predict(model, images, device)
    assert np.isfinite(probabilities).all() and np.allclose(probabilities.sum(2), 1, atol=1e-5)
    np.save(args.output / f"rotation_fold{args.fold}.npy", probabilities)
    labels[["id", "label"]].to_csv(args.output / f"rotation_fold{args.fold}.csv", index=False)


def summarize(output):
    labels = pd.concat([pd.read_csv(output / f"rotation_fold{fold}.csv") for fold in (0, 1)])
    assert len(labels) == 1199 and labels.id.is_unique
    matrices = np.concatenate([np.load(output / f"rotation_fold{fold}.npy", allow_pickle=False) for fold in (0, 1)], axis=1)
    report = {}
    for count, values in zip((8, 16, 32), matrices):
        y = values.argmax(1)
        report[count] = {"weighted_f1": f1_score(labels.label, y, average="weighted"),
                         "per_class_f1": f1_score(labels.label, y, labels=list(range(10)), average=None).tolist()}
    reference = report[8]
    eligible = [n for n in (16, 32)
                if report[n]["weighted_f1"] - reference["weighted_f1"] >= .003
                and min(np.asarray(report[n]["per_class_f1"]) - reference["per_class_f1"]) >= -.01]
    winner = max(eligible, key=lambda count: report[count]["weighted_f1"]) if eligible else 8
    return {"winner": winner, "scores": report}


if __name__ == "__main__":
    main()
