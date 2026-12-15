"""Stage the matched augmentation comparison and two direct-LB D1 notebooks."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from build_notebooks import cell, stage, write_notebook
from dec4_augmentation import OUTPUT, SOURCE, adapt_photometric


PREFLIGHT = '''
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def exact_input(filename, expected):
    candidates = {Path(directory, filename).resolve()
                  for directory, _, files in os.walk("/kaggle/input", followlinks=True)
                  if filename in files}
    assert len(candidates) == 1, (filename, candidates)
    candidate, = candidates
    assert digest(candidate) == expected, filename
    return candidate

assert torch.cuda.device_count() == 2
assert all("T4" in torch.cuda.get_device_name(i) for i in range(2))
train_list = exact_input("train_list.csv", TRAIN_LIST_SHA256)
sample_file = exact_input("sample_submission.csv", SAMPLE_SHA256)
labels = pd.read_csv(train_list, dtype={"id": str})
sample = pd.read_csv(sample_file, dtype={"id": str})
assert len(labels) == 3995 and labels.id.is_unique
assert set(labels.fold) == set(range(5)) and labels.groupby("group").fold.nunique().eq(1).all()
assert list(sample.columns) == ["id", "label"] and len(sample) == 14736 and sample.id.is_unique
assert [int(labels.loc[labels.fold.eq(k), "is_eval"].sum()) for k in (0, 1)] == [599, 600]
assert set(labels.id).isdisjoint(sample.id)
'''

CV = '''
from sklearn.metrics import f1_score

def score(run):
    result = {}
    actual, preds = [], []
    root = Path("/kaggle/working") / run
    for fold in (0, 1):
        ids = np.load(root / f"oof_idx_fold{fold}.npy", allow_pickle=False)
        np.testing.assert_array_equal(ids, np.flatnonzero(labels.fold.eq(fold)))
        probs = np.load(root / f"oof_fold{fold}.npy", allow_pickle=False)
        assert probs.shape == (len(ids), 10) and np.isfinite(probs).all()
        assert np.allclose(probs.sum(1), 1, atol=1e-5)
        flagged = labels.iloc[ids].is_eval.astype(bool).to_numpy()
        y, p = labels.iloc[ids].label.to_numpy()[flagged], probs[flagged].argmax(1)
        result[str(fold)] = score_rows(y, p)
        actual.append(y)
        preds.append(p)
    result["pooled"] = score_rows(np.concatenate(actual), np.concatenate(preds))
    return result

def score_rows(y, p):
    classes = list(range(10))
    return dict(rows=len(y), weighted_f1=float(f1_score(y, p, average="weighted")),
                per_class_f1=f1_score(y, p, labels=classes, average=None, zero_division=0).tolist(),
                support=np.bincount(y, minlength=10).tolist())

print("Leakage check: both trainers fit only the other source groups and use no pseudo-labels.", flush=True)
results = {}
for run, script, augmentation in (
    ("d1-a-original-aug-cv01", "train_original.py", {}),
    ("d1-b-proposed-aug-cv01", "train_proposed.py", AUGMENTATION),
):
    cfg = dict(E13_CONFIG, **augmentation)
    cfg.update(run_name=run, full_fit=False, folds=[0, 1], pseudo_file=None, save_weights=True)
    subprocess.run([sys.executable, "-u", script], env=dict(os.environ, RUN_CFG=json.dumps(cfg)), check=True)
    results[run] = score(run)
original, proposed = results.values()
rows = []
for split in ("0", "1", "pooled"):
    a, b = original[split], proposed[split]
    assert a["support"] == b["support"]
    delta = b["weighted_f1"] - a["weighted_f1"]
    results[split + "_difference"] = dict(weighted_f1=delta, tie=abs(delta) < .005)
    for cls in range(10):
        fa, fb = a["per_class_f1"][cls], b["per_class_f1"][cls]
        rows.append(dict(split=split, label=cls, support=a["support"][cls],
                         f1_a=fa, f1_b=fb, f1_difference=fb-fa))
Path("/kaggle/working/d1_cv_metrics.json").write_text(json.dumps(results, indent=2))
pd.DataFrame(rows).to_csv("/kaggle/working/d1_cv_per_class.csv", index=False)
print(json.dumps(results, indent=2), flush=True)
'''

FULL = '''
teacher_path = exact_input("pseudo_r5.npy", PSEUDO_R5_SHA256)
probs = np.load(teacher_path, allow_pickle=False)
assert probs.shape == (len(sample), 10) and np.isfinite(probs).all() and (probs >= 0).all()
assert np.allclose(probs.sum(1), 1, atol=1e-5)
assert int((probs.max(1) >= E13_CONFIG["pseudo_thresh"]).sum()) >= len(labels)
cfg = dict(E13_CONFIG, **AUGMENTATION)
cfg.update(run_name=RUN_NAME, full_fit=True, folds=SEED_SLOTS, pseudo_file="pseudo_r5.npy", save_weights=True)
subprocess.run([sys.executable, "-u", "train_proposed.py"], env=dict(os.environ, RUN_CFG=json.dumps(cfg)), check=True)
output = Path("/kaggle/working") / RUN_NAME
for slot in SEED_SLOTS:
    assert (output / f"model_fold{slot}.pt").stat().st_size > 0
    values = np.load(output / f"test_fold{slot}.npy", allow_pickle=False)
    assert values.shape == (len(sample), 10) and np.isfinite(values).all()
    assert (values >= 0).all() and np.allclose(values.sum(1), 1, atol=1e-5)
sample[["id"]].to_csv(output / "test_ids.csv", index=False)
print("Full-data fit with global r5. No validation score is reported.", flush=True)
'''


def build(archive):
    recovered = SOURCE / "src/train.py"
    cfg, = (SOURCE / "an2dl-x-e13-cnxs320-full-pl5-s01/output").glob("*/cfg.json")
    original_config = json.loads(cfg.read_text())
    settings = json.loads((OUTPUT / "d1_augmentation_settings.json").read_text())["proposed"]
    raw = recovered.read_text()
    proposed = adapt_photometric(raw)
    metadata_files = list(SOURCE.glob("an2dl-x-*/code/kernel-metadata.json"))
    sources = {dataset for path in metadata_files
               for dataset in json.loads(path.read_text()).get("dataset_sources", []) if dataset}
    datasets = sorted(x for x in sources if x in {"mohabahmedbahnassy/my-dataset", "mohabahmedbahnassy/an2dl-meta"})
    assert len(datasets) == 2

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    with ZipFile(archive) as zip_file:
        sample, = [name for name in zip_file.namelist() if Path(name).name == "sample_submission.csv"]
        sample_sha = hashlib.sha256(zip_file.read(sample)).hexdigest()
    header = (f"TRAIN_LIST_SHA256={sha(SOURCE / 'meta/train_list.csv')!r}\nSAMPLE_SHA256={sample_sha!r}\n"
              f"PSEUDO_R5_SHA256={sha(SOURCE / 'meta/pseudo_r5.npy')!r}\n"
              f"E13_CONFIG={original_config!r}\nAUGMENTATION={settings!r}\n")

    jobs = (
        ("an2dl-d1-augmentation-cv", "AN2DL D1 Augmentation CV", CV, "Matched folds 0–1 with original and proposed augmentation. Both arms use zero pseudo-labels.", True),
        ("an2dl-d1-full-r5-s01", "AN2DL D1 Full R5 S01", "RUN_NAME='d1-full-r5-newaug-s01'\nSEED_SLOTS=[0, 1]\n" + FULL, "Full data with proposed augmentation and global r5. Actual seeds 42 and 43.", False),
        ("an2dl-d1-full-r5-s23", "AN2DL D1 Full R5 S23", "RUN_NAME='d1-full-r5-newaug-s23'\nSEED_SLOTS=[2, 3]\n" + FULL, "Full data with proposed augmentation and global r5. Actual seeds 44 and 45.", False),
    )
    for slug, title, launcher, description, compare in jobs:
        path = SOURCE / "notebooks" / f"{slug}.ipynb"
        folder = SOURCE / "staged-d1" / slug
        cells = [cell(f"# {title}\n\n{description}", "markdown")]
        if compare:
            cells.append(cell("%%writefile train_original.py\n" + raw))
        cells.extend([cell("%%writefile train_proposed.py\n" + proposed), cell(header + PREFLIGHT + launcher)])
        compile(raw, "train_original.py", "exec")
        compile(proposed, "train_proposed.py", "exec")
        compile(header + PREFLIGHT + launcher, str(path), "exec")
        write_notebook(path, cells)
        stage(folder, path, slug, title, datasets)
        metadata_path = folder / "kernel-metadata.json"
        metadata = json.loads(metadata_path.read_text())
        metadata.update(enable_internet=True, machine_shape="NvidiaTeslaT4")
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
        print(path)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    build(parser.parse_args().archive)
