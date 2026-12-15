"""Stage and score the fixed, grouped AN2DL recipe study."""
import argparse
from base64 import b64encode
from dataclasses import asdict, replace
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from build_notebooks import DATASET, OWNER, ROOT, WEIGHTS, cell, common_cells, export_cell, stage, write_notebook
from compare_results import f1_weighted_fast
sys.path.insert(0, str(ROOT))
from src.an2dl import BENCHMARK, CLASSES, Config, dump_json

STUDY = ROOT / "artifacts" / "recipe-study"
ORIGINAL = ROOT / "artifacts/gpu-training/experiment"
PLAN = STUDY / "fold_plan.csv"
BASE = Config(**json.loads((ORIGINAL / "runs/e03_convnext_full/config.json").read_text()))
SMALL_WEIGHTS = f"{OWNER}/an2dl-convnext-small-weights"
VIEWS = ("identity", "dihedral8")
FLOOR = 0.005


def check_plan():
    """Validate the partition recovered from the original Kaggle split runtime."""
    if BASE != BENCHMARK[2]:
        raise ValueError("The saved E03 settings differ from the code control")
    if not PLAN.is_file():
        raise FileNotFoundError("Run tools/run_followup.py to recover the exact fold plan on Kaggle")
    original = pd.read_csv(ORIGINAL / "split.csv", dtype={"id": str, "group": str})
    serialized = PLAN.read_bytes()
    rows = pd.read_csv(PLAN, dtype={"id": str, "group": str})
    pd.testing.assert_frame_equal(rows[["id", "label", "group"]], original[["id", "label", "group"]])
    if len(rows) != 4328 or not rows.id.is_unique or set(rows.fold) != set(range(5)):
        raise ValueError("Expected 4,328 unique IDs across all five folds")
    if not np.array_equal(rows.fold.eq(0), original.split.eq("validation")):
        raise ValueError("Pinned fold 0 differs from the exact E03 assignments")
    if (rows.groupby("group").fold.nunique() != 1).any():
        raise ValueError("A group crosses held-out folds")
    print("Verified E03 split. Fold sizes:", rows.fold.value_counts().sort_index().to_dict(),
          "SHA-256:", hashlib.sha256(serialized).hexdigest())
    return PLAN


def make_training(job, fold, cfg, folder):
    notebook = ROOT / "notebooks" / f"recipe_{job}.ipynb"
    if not PLAN.exists() and fold != 0:
        raise FileNotFoundError("The exact Kaggle fold plan must be retrieved before running other folds")
    plan = (PLAN if PLAN.exists() else ORIGINAL / "split.csv").read_bytes()
    embedded = b64encode(gzip.compress(plan, mtime=0)).decode()
    digest = hashlib.sha256(plan).hexdigest()
    write_notebook(notebook, [
        cell(f"# AN2DL recipe study {job}\n\nFold {fold}. The run checks every labeled ID, group and fold against the pinned plan.", "markdown"),
        *common_cells(),
        cell(f'''
import base64
import gzip
import io

if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
    raise RuntimeError("This recipe study requires a Kaggle Tesla T4")
started = time.monotonic()
plan_bytes = gzip.decompress(base64.b64decode({embedded!r}))
if hashlib.sha256(plan_bytes).hexdigest() != {digest!r}:
    raise ValueError("Pinned fold plan checksum mismatch")
reference = pd.read_csv(io.BytesIO(plan_bytes), dtype={{"id": str, "group": str}})
cfg = Config(**{asdict(cfg)!r})
fold = {fold}
inputs = Path("/kaggle/input")
root = find_data_root(inputs)
output = Path("/kaggle/working/experiment")
output.mkdir(parents=True, exist_ok=True)
frame = read_metadata(root)
images, group = load_training_images(root, frame)
current = frame.assign(group=group)[["id", "label", "group"]]
pd.testing.assert_frame_equal(current, reference[["id", "label", "group"]])
labels = frame.label.to_numpy()
fold_col = np.full(len(frame), -1, dtype=int)
for k in range(5):
    _, held = grouped_split(labels, group, fold=k)
    if (fold_col[held] >= 0).any():
        raise ValueError("An ID is held out twice")
    fold_col[held] = k
if (fold_col < 0).any():
    raise ValueError("An ID is never held out")
if "fold" in reference:
    if not np.array_equal(reference.fold, fold_col):
        raise ValueError("All five assignments differ from the pinned Kaggle plan")
elif not np.array_equal(reference.split.eq("validation"), fold_col == 0):
    raise ValueError("Kaggle changed E03 fold 0. Stop before training.")
full_plan = current.assign(fold=fold_col)
full_plan.to_csv(output / "fold_plan.csv", index=False)
full_digest = hashlib.sha256((output / "fold_plan.csv").read_bytes()).hexdigest()
train_idx, val_idx = grouped_split(labels, group, fold=fold)
expected_train = np.flatnonzero(fold_col != fold)
expected_val = np.flatnonzero(fold_col == fold)
if not (np.array_equal(train_idx, expected_train) and np.array_equal(val_idx, expected_val)):
    raise ValueError("Fold assignments differ from the pinned plan")
parts = np.full(len(frame), "train", dtype=object)
parts[val_idx] = "validation"
current.assign(split=parts)[["id", "label", "split", "group"]].to_csv(output / "split.csv", index=False)
print(f"Verified {{len(frame)}} labeled rows against the pinned fold plan. Fold {{fold}}, fit={{len(train_idx)}}, validation={{len(val_idx)}}", flush=True)
seed_process(cfg.seed)
run = train_one(cfg, frame.iloc[train_idx], images[train_idx], frame.iloc[val_idx],
                images[val_idx], output / "runs" / cfg.name, torch.device("cuda"),
                4, inputs, report_dihedral=True)
dump_json(output / "fold_result.json",
          {{"fold": fold, "plan_sha256": full_digest, "wall_seconds": time.monotonic() - started,
            "device": torch.cuda.get_device_name(0), "metrics": run, "config": asdict(cfg)}})
display(pd.DataFrame([run["identity"], run["dihedral8"]], index=["identity", "D4"]))
'''),
        export_cell("output", "executed_training.ipynb"),
    ])
    title = "AN2DL Recipe " + job
    weights = SMALL_WEIGHTS if cfg.backbone == "convnext_small" else WEIGHTS
    stage(folder, notebook, "an2dl-recipe-" + job, title, [DATASET, weights])


def settings(parent=BASE):
    return {
        "e10": replace(BASE, name="e10_continuous_rotation", continuous_rotation=True),
        "e11-192": replace(BASE, name="e11_crop192", crop_size=192),
        "e11-176": replace(BASE, name="e11_crop176", crop_size=176),
        "e12": replace(parent, name="e12_rotate_crop", continuous_rotation=True),
        "e13-ema": replace(parent, name="e13_ema", ema_decay=0.998),
        "e13-llrd": replace(parent, name="e13_ema_llrd", ema_decay=0.998, layer_lr_decay=0.75),
        "e14": replace(parent, name="e14_convnext_small", backbone="convnext_small"),
    }


def run_meta(job):
    if job == "e03":
        return BASE, ORIGINAL, 0
    directory = STUDY / job / "experiment"
    meta = json.loads((directory / "fold_result.json").read_text())
    if meta["plan_sha256"] != hashlib.sha256(PLAN.read_bytes()).hexdigest():
        raise ValueError(f"{job} used a different fold plan")
    return Config(**meta["config"]), directory, meta["fold"]


def probabilities(job, view):
    cfg, folder, fold = run_meta(job)
    directory = folder / "runs" / cfg.name
    if job == "e03" and view == "dihedral8":
        directory = ROOT / "artifacts/upgrades/reflection/experiment/runs/e03_convnext_full"
    old = pd.read_csv(ORIGINAL / "split.csv", dtype={"group": str})
    study = pd.read_csv(PLAN, dtype={"group": str})
    mask = study.fold.eq(fold)
    expected_split = old.assign(split=np.where(mask, "validation", "train"))
    pd.testing.assert_frame_equal(pd.read_csv(folder / "split.csv", dtype={"group": str}), expected_split)
    expected = study.loc[mask, ["id", "label"]].reset_index(drop=True)
    data = pd.read_csv(directory / f"validation_{view}.csv")
    pd.testing.assert_frame_equal(data[["id", "label"]], expected)
    p = data[[f"p{i}" for i in CLASSES]].to_numpy()
    if not np.isfinite(p).all() or not np.allclose(p.sum(1), 1, atol=1e-5):
        raise ValueError(f"{job} has malformed probabilities")
    return data, p


def metrics(data, p):
    y, pred = data.label.to_numpy(), p.argmax(1)
    return {"weighted_f1": f1_weighted_fast(y, pred),
            "macro_f1": float(f1_score(y, pred, labels=CLASSES, average="macro", zero_division=0))}


def interval(y, result, control=None):
    rng = np.random.default_rng(2627)
    groups = [np.flatnonzero(y == c) for c in CLASSES]
    values = np.empty(2000)
    for i in range(len(values)):
        draw = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        values[i] = f1_weighted_fast(y[draw], result[draw])
        if control is not None:
            values[i] -= f1_weighted_fast(y[draw], control[draw])
    return np.quantile(values, [0.025, 0.975]).tolist()


def compare(control, candidate):
    def ranked(job):
        pairs = {view: probabilities(job, view) for view in VIEWS}
        scores = {v: metrics(*pair) for v, pair in pairs.items()}
        best = max(VIEWS, key=lambda v: scores[v]["weighted_f1"])
        return pairs[best], scores, best

    (reference, previous), base, base_view = ranked(control)
    (test, current), scores, view = ranked(candidate)
    pd.testing.assert_frame_equal(reference[["id", "label"]], test[["id", "label"]])
    delta = scores[view]["weighted_f1"] - base[base_view]["weighted_f1"]
    ci = interval(test.label.to_numpy(), current.argmax(1), previous.argmax(1))
    status = "inconclusive" if ci[0] < 0 else ("promoted" if delta >= FLOOR else "below threshold")
    decision = dict(control=control, candidate=candidate, control_view=base_view, candidate_view=view,
                    control_scores=base, scores=scores, gain=delta, ci=ci, status=status)
    dump_json(STUDY / "decisions" / f"{candidate}-vs-{control}.json", decision)
    return decision


def main():
    p = argparse.ArgumentParser(description=__doc__)
    geometry = ("e10", "e11-192", "e11-176")
    p.add_argument("--plan", action="store_true", help="verify the pinned Kaggle five-fold partition")
    p.add_argument("--stage", type=Path, help="stage the initial fold-0 geometry notebooks")
    p.add_argument("--jobs", nargs="*", choices=geometry)
    args = p.parse_args()
    if args.plan or not args.stage:
        check_plan()
    if args.stage:
        for job in args.jobs or geometry:
            make_training(job, 0, settings()[job], args.stage / job)


if __name__ == "__main__":
    main()
