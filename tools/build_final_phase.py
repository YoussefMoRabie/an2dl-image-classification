"""Build private dual-T4 notebooks for the clean-label comparison and full-data fit."""

import argparse
import base64
import gzip
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_notebooks import DATASET, ROOT, cell, common_cells, stage, write_notebook
from build_stage_h import BOOTSTRAP, MODELS, TIMM_VERSION


OUT = ROOT / "artifacts/final-phase"
LABELS = ROOT / "artifacts/label_fix"
INVESTMENT = ROOT / "artifacts/final-investment"

PARENT = r'''
import base64
import gzip
import io
import subprocess
import sys

assert torch.cuda.device_count() >= len(JOBS) and all("T4" in torch.cuda.get_device_name(i) for i in range(len(JOBS)))
output = Path("/kaggle/working")
cache = Path("/tmp/an2dl-clean-data")
cache.mkdir(exist_ok=True)
root = find_data_root(Path("/kaggle/input"))
original, sample = read_metadata(root, include_test=True)
assert len(original) == 4328 and len(sample) == 14736
sample.to_csv(cache / "sample.csv", index=False)
train_images, groups = load_training_images(root, original)
test_images = load_images(root / "test", sample.id, threads=8)
np.save(cache / "test_pixels.npy", test_images)
indexes = pd.Series(np.arange(len(original)), index=original.id)

def unpack(name):
    data = gzip.decompress(base64.b64decode(LABEL_TABLES[name]))
    rows = pd.read_csv(io.BytesIO(data), dtype={"id": str})
    assert rows.id.is_unique and rows.label.between(0, 9).all()
    assert (rows.group.to_numpy() == np.asarray(groups)[indexes.loc[rows.id]]).all()
    return rows

if PHASE == "full":
    with np.load(io.BytesIO(base64.b64decode(TEACHER_BUNDLE)), allow_pickle=False) as bundle:
        assert bundle["ids"].tolist() == sample.id.tolist()
        teacher, reference = bundle["teacher"], bundle["reference"]
    for values in (teacher, reference):
        assert values.shape == (len(sample), 10) and np.isfinite(values).all() and (values >= 0).all()
        assert np.allclose(values.sum(1), 1, atol=1e-5)
    np.save(cache / "agreement_reference.npy", reference)
    data = unpack(JOBS[0][1])
    picked = select_hard_pseudo(teacher, data.label.to_numpy(), .099,
                               np.nextafter(5250 / len(data), np.inf), 1.5)
    assert len(picked) == 5250
    hard = teacher[picked].argmax(1)
    pseudo_rows = sample.iloc[picked].assign(label=hard)
    dump_json(output / "teacher.json", dict(rows=len(picked), cap=1.5,
              cutoff=float(teacher[picked].max(1).min()), counts=np.bincount(hard, minlength=10).tolist()))

worker = cache / "worker.py"
worker.write_text(WORKER)
processes = []
for device, (name, variant, seed) in enumerate(JOBS):
    directory = output / name
    directory.mkdir(exist_ok=True)
    data = unpack(variant)
    if PHASE != "full":
        fold = FOLDS[name]
        clean = unpack("V1")
        held = clean.loc[clean.fold.eq(fold), ["id", "label"]]
        held.to_csv(cache / f"held_rows_{name}.csv", index=False)
        np.save(cache / f"held_pixels_{name}.npy", train_images[indexes.loc[held.id]])
        before = len(data)
        data = data.loc[data.fold.ne(fold) & data.source_fold.ne(fold)]
        held_groups = set(clean.loc[clean.fold.eq(fold), "group"])
        assert set(data.group).isdisjoint(held_groups)
        assert set(data.id).isdisjoint(held.id)
        if PHASE == "comparison":
            fit, all_held = grouped_split(original.label.to_numpy(), groups, fold=fold)
            assert set(held.id) <= set(original.iloc[all_held].id)
            assert set(data.id) <= set(original.iloc[fit].id)
        print(f"{name} trains on {len(data)}/{before} rows after the fold-{fold} and matched-source exclusions", flush=True)
        batch = train_images[indexes.loc[data.id]]
    else:
        batch = np.concatenate([train_images[indexes.loc[data.id]], test_images[picked]])
        data = pd.concat([data[["id", "label"]], pseudo_rows], ignore_index=True)
    data[["id", "label"]].to_csv(directory / "train_rows.csv", index=False)
    np.save(directory / "train_pixels.npy", batch)
    del batch
    processes.append((device, name, directory, seed))
del train_images, test_images
gc.collect()

# Install/import the model library in this parent only. Warm the pinned weights once.
file = Path(hf_hub_download(repo_id=f"timm/{SPEC['model']}", filename="model.safetensors",
                           revision=SPEC["revision"], token=False, cache_dir="/tmp/an2dl-hf"))
assert stage_h_digest(file) == SPEC["weight_sha"]
children = []
for device, name, directory, seed in processes:
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(device), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with (directory / "run.log").open("w") as log:
        child = subprocess.Popen([sys.executable, "-u", str(worker), str(cache), str(directory), str(seed)],
                                 stdout=log, stderr=subprocess.STDOUT, env=env)
    children.append((name, directory, child))
    print(f"Started {name} on T4 {device}", flush=True)

last_rows = {}
while any(child.poll() is None for _, _, child in children):
    for name, directory, child in children:
        history = directory / "history.csv"
        if history.is_file():
            row = history.read_text().splitlines()[-1]
            if row != last_rows.get(name):
                print(name, row, flush=True)
                last_rows[name] = row
    time.sleep(20)

results = {}
for name, directory, child in children:
    file = directory / "metrics.json"
    info = json.loads(file.read_text()) if file.is_file() else {}
    info["exit_code"] = child.wait()
    results[name] = info
    if info["exit_code"]:
        print(name, "failed", "\n".join((directory / "run.log").read_text().splitlines()[-15:]), flush=True)
    (directory / "train_pixels.npy").unlink(missing_ok=True)
dump_json(output / "metrics.json", results)
print(json.dumps(results), flush=True)
shutil.rmtree(cache)
'''


def build(phase, *, winner=None, comparison_models=2, teacher_bundle=None):
    if teacher_bundle is not None and phase != "full":
        raise ValueError("A teacher bundle is only used for full-data training.")
    model, size, batch, revision, weight_sha = MODELS["H2"]
    spec = dict(model=model, size=size, batch=batch, revision=revision, weight_sha=weight_sha,
                lr=1e-4, head_lr=1e-3, drop_path=.1, transformer=False, layer_decay=1., weight_decay=.05)
    if phase == "comparison":
        variants = json.loads((LABELS / "audit.json").read_text())["variants"]
        alternative = "V3" if "V3" in variants else "V2"
        jobs = [("V1", "V1", 2627), (alternative, alternative, 2627)][:comparison_models]
        folds = {name: 0 for name, _, _ in jobs}
        teacher = ""
    elif phase == "v1-folds":
        labels = pd.read_csv(LABELS / "V1.csv")
        plan = pd.read_csv(ROOT / "artifacts/recipe-study/fold_plan.csv").set_index("id")
        stored = labels.set_index("id")[["label", "group", "fold"]]
        pd.testing.assert_frame_equal(stored, plan.loc[stored.index, stored.columns])
        counts = labels.fold.value_counts().to_dict()
        chosen = sorted(range(1, 5), key=lambda fold: (counts[fold], fold))[:2]
        folds = {f"V1_f{fold}": fold for fold in chosen}
        jobs = [(name, "V1", 2627) for name in folds]
        teacher = ""
    else:
        if winner is None:
            raise ValueError("The full-data notebook needs the selected label table.")
        jobs = [("seed2627", winner, 2627), ("seed4817", winner, 4817)]
        folds = {}
        sample = pd.read_csv(ROOT / "artifacts/final/submission.csv", dtype={"id": str})
        if teacher_bundle is None:
            buffer = io.BytesIO()
            np.savez_compressed(buffer, ids=sample.id.to_numpy(dtype=str),
                                teacher=np.load(OUT / "BL11_test_dihedral8.npy", allow_pickle=False),
                                reference=np.load(INVESTMENT / "BL9_test_dihedral8.npy", allow_pickle=False))
            bundle_bytes = buffer.getvalue()
        else:
            bundle_bytes = teacher_bundle.read_bytes()
            with np.load(io.BytesIO(bundle_bytes), allow_pickle=False) as bundle:
                assert bundle["ids"].tolist() == sample.id.tolist()
                for key in ("teacher", "reference"):
                    values = bundle[key]
                    assert values.shape == (len(sample), 10) and np.isfinite(values).all()
                    assert (values >= 0).all() and np.allclose(values.sum(1), 1, atol=1e-5)
        teacher = base64.b64encode(bundle_bytes).decode()
    label_tables = {name: base64.b64encode(gzip.compress((LABELS / f"{name}.csv").read_bytes(), mtime=0)).decode()
                    for _, name, _ in jobs}
    kernel = (ROOT / "src/stage_h.py").read_text()
    worker = (ROOT / "src/an2dl.py").read_text()
    worker += f"\nPHASE={phase!r}\nTIMM_VERSION={TIMM_VERSION!r}\nSPEC={spec!r}\n"
    # This process imports the already installed package and cannot change it.
    worker += "\nimport timm\nfrom huggingface_hub import hf_hub_download\nassert timm.__version__ == TIMM_VERSION\n"
    worker += kernel + (ROOT / "src/investment_train.py").read_text() + (ROOT / "src/final_phase.py").read_text()
    worker += "\nimport sys\nfinal_phase_worker(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))\n"
    compile(worker, "final_phase_worker", "exec")
    prelude = f"PHASE={phase!r}\nTIMM_VERSION={TIMM_VERSION!r}\nSPEC={spec!r}\nJOBS={jobs!r}\nFOLDS={folds!r}\n"
    prelude += f"LABEL_TABLES={label_tables!r}\nTEACHER_BUNDLE={teacher!r}\nWORKER={worker!r}\n"
    source = prelude + BOOTSTRAP + kernel + PARENT
    compile(source, "final_phase_notebook", "exec")
    slug = f"an2dl-final-phase-{phase}"
    title = "AN2DL V1 Additional Folds" if phase == "v1-folds" else f"AN2DL Final Phase {phase.title()}"
    if teacher_bundle is not None:
        slug = "an2dl-v1-full-bl18"
        title = "AN2DL V1 Full BL18"
    notebook = ROOT / "notebooks" / f"{slug}.ipynb"
    write_notebook(notebook, [cell(f"# {title}", "markdown"), *common_cells(), cell(source)])
    folder = Path("/tmp") / slug
    stage(folder, notebook, slug, title, [DATASET])
    metadata_path = folder / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["enable_internet"] = True
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["comparison", "full", "v1-folds"])
    parser.add_argument("--winner", choices=["V1", "V2", "V3"])
    parser.add_argument("--comparison-models", type=int, choices=[1, 2], default=2)
    parser.add_argument("--teacher-bundle", type=Path)
    args = parser.parse_args()
    print(build(args.phase, winner=args.winner, comparison_models=args.comparison_models, teacher_bundle=args.teacher_bundle))
