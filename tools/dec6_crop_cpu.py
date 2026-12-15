"""Honest D1-A crop comparison on the same 1,199 flagged held-out rows."""
import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, f1_score

from dec5_label_shift import ARTIFACTS, CV_ARM, RECOVERED, probabilities
from run_dec4_d1 import append_report

FRACTIONS = (0.90, 0.85, 0.75)


def heldout():
    labels = pd.read_csv(RECOVERED / "meta/train_list.csv")
    cfg = json.loads((CV_ARM / "cfg.json").read_text())
    assert cfg["pseudo_file"] is None and not cfg["full_fit"]
    assert labels.groupby("group").fold.nunique().eq(1).all()
    splits = []
    for fold in (0, 1):
        ids = np.load(CV_ARM / f"oof_idx_fold{fold}.npy", allow_pickle=False)
        np.testing.assert_array_equal(ids, np.flatnonzero(labels.fold.eq(fold)))
        subset = labels.iloc[ids]
        mask = subset.is_eval.astype(bool).to_numpy()
        splits.append((subset.loc[mask, ["id", "label"]], probabilities(CV_ARM / f"oof_fold{fold}.npy", len(ids))[mask]))
    assert [len(frame) for frame, _ in splits] == [599, 600]
    return splits


def baseline(splits):
    y = pd.concat([frame for frame, _ in splits]).label
    pred = np.concatenate([p for _, p in splits]).argmax(1)
    cm = confusion_matrix(y, pred, labels=range(10))
    p, r, f, n = precision_recall_fscore_support(y, pred, labels=range(10), zero_division=0)
    lines = ["", "## D1-A class errors and crop screen", "",
             "All 1,199 flagged OOF rows come from D1-A checkpoints that excluded the validation groups and trained without pseudo-labels.",
             "", "| Class | Precision | Recall | F1 | Support |", "|---|---:|---:|---:|---:|"]
    lines.extend(f"| {k} | {p[k]:.5f} | {r[k]:.5f} | {f[k]:.5f} | {n[k]} |" for k in range(10))
    lines += ["", "Confusion matrix with true class in the rows and predicted class in the columns.", "",
              "| Class | " + " | ".join(map(str, range(10))) + " |",
              "|---|" + "---:|" * 10]
    lines.extend(f"| {k} | " + " | ".join(map(str, row)) + " |" for k, row in enumerate(cm))
    outgoing = sorted(((int(cm[0,k]), k) for k in range(1,10) if cm[0,k]), reverse=True)
    lines.extend(["", f"Class 0 had {cm[0,0]} true positives and {cm[0].sum()-cm[0,0]} misses. Misses went to "
                  + ", ".join(f"class {k} ({n})" for n,k in outgoing) + "."])
    append_report(lines)
    print("\n".join(lines), flush=True)


def center_crop(images, fraction):
    if fraction == 1:
        return images
    side = images.shape[-1]
    crop = 2 * round(side * fraction / 2)
    start = (side - crop) // 2
    return images[..., start:start+crop, start:start+crop]


def inference(archive_path, splits, output):
    import timm
    import torch

    from dec5_inference import image_batch, imagenet_norm, views

    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    with ZipFile(archive_path) as archive, torch.inference_mode():
        entries = {Path(p).stem: p for p in archive.namelist() if p.endswith(".png")}
        for fold, (labels, _) in enumerate(splits):
            model = timm.create_model("convnext_small.fb_in22k_ft_in1k", pretrained=False, num_classes=10)
            model.load_state_dict(torch.load(CV_ARM / f"model_fold{fold}.pt", map_location="cpu", weights_only=True))
            model = model.to(memory_format=torch.channels_last).eval()
            batches = []
            for start in range(0, len(labels), 16):
                path = output / f"crop_fold{fold}_{start:03d}.npy"
                if path.exists():
                    batches.append(np.load(path, allow_pickle=False))
                    continue
                batch = []
                for ident in labels.id.iloc[start:start+16]:
                    with Image.open(io.BytesIO(archive.read(entries[ident]))) as image:
                        batch.append(np.asarray(image.convert("RGB")))
                values = image_batch(np.stack(batch), "cpu")
                estimates = []
                for fraction in FRACTIONS:
                    acc = 0
                    for view in views(center_crop(values, fraction), 8):
                        acc += model(imagenet_norm(view)).softmax(1)
                    estimates.append((acc / 8).numpy())
                estimates = np.stack(estimates)
                assert np.isfinite(estimates).all() and np.allclose(estimates.sum(2), 1, atol=1e-5)
                temp = path.with_suffix(".part")
                with temp.open("wb") as fd:
                    np.save(fd, estimates)
                temp.replace(path)
                batches.append(estimates)
                print(f"CPU crop fold {fold} rows {min(start+16, len(labels))}/{len(labels)}", flush=True)
            np.save(output / f"crop_fold{fold}.npy", np.concatenate(batches, axis=1))


def evaluate(splits, output):
    pooled_y = pd.concat([labels for labels, _ in splits]).label
    full = np.concatenate([probs for _, probs in splits]).astype(np.float64)
    crops = np.concatenate([np.load(output / f"crop_fold{f}.npy", allow_pickle=False) for f in (0, 1)], axis=1)
    assert crops.shape == (3, len(full), 10) and np.isfinite(crops).all() and np.allclose(crops.sum(2), 1, atol=1e-5)
    matrices = {"100%": full, **{f"{f:.0%}": p for f,p in zip(FRACTIONS, crops)},
                "100+85": (full+crops[1])/2, "100+75": (full+crops[2])/2, "100+90+75": (full+crops[0]+crops[2])/3}
    scored = {}
    lines = ["", "### CPU crop TTA", "",
             "The full-frame reference uses the original saved AMP D8 predictions. Crop views are FP32 D8 on the same checkpoints and rows.",
             "", "| Views | Weighted F1 | Per-class F1 (0–9) |", "|---|---:|---|"]
    for name,p in matrices.items():
        pred = p.argmax(1)
        wf1 = f1_score(pooled_y, pred, average="weighted")
        per = f1_score(pooled_y, pred, labels=range(10), average=None).tolist()
        scored[name] = {"weighted_f1": wf1, "per_class_f1": per}
        lines.append(f"| {name} | {wf1:.5f} | " + ", ".join(f"{value:.5f}" for value in per) + " |")
    # Phase 2 needs a genuine crop fraction, while the multi-crop rows diagnose an inference option.
    winner = max(FRACTIONS, key=lambda fraction: scored[f"{fraction:.0%}"]["weighted_f1"])
    best_crop = scored[f"{winner:.0%}"]
    p = (full + crops[FRACTIONS.index(winner)]) / 2
    candidates = {m: f1_score(pooled_y, (p*np.r_[m,np.ones(9)]).argmax(1), average="weighted") for m in (1.5, 2, 2.5)}
    results = {"scores": scored, "crop_fraction": winner, "oof_multiplier": max(candidates, key=candidates.get),
               "oof_multiplier_scores": candidates, "crop_hurts_class0": best_crop["per_class_f1"][0] < scored["100%"]["per_class_f1"][0]}
    lines.append(f"Best cropped-only fraction is **{winner:.0%}**. Class-0 F1 changes by {best_crop['per_class_f1'][0]-scored['100%']['per_class_f1'][0]:+.5f} versus full-frame.")
    lines.append(f"The equal full-frame and selected-crop OOF proxy chooses a class-0 multiplier of **{results['oof_multiplier']}×** from {candidates}.")
    temp = output / "crop_metrics.part"
    temp.write_text(json.dumps(results, indent=2) + "\n")
    temp.replace(output / "crop_metrics.json")
    append_report(lines)
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    splits = heldout()
    if args.baseline:
        baseline(splits)
    else:
        folder = RECOVERED / "out" / "crop-oof"
        inference(args.archive, splits, folder)
        evaluate(splits, folder)
