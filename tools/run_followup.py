"""Run the prescribed recipe study and five-fold inference on private Kaggle T4 jobs."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from followup import (PLAN, ROOT, STUDY, OWNER, DATASET, SMALL_WEIGHTS, VIEWS, CLASSES,
                      cell, common_cells, compare, dump_json, export_cell, interval,
                      make_training, metrics, probabilities, run_meta, settings, stage, write_notebook)

CLI = [str(ROOT / ".venv/bin/python"), str(ROOT / ".venv/bin/kaggle")]
OUT = Path("/tmp/an2dl-recipe-pipeline")
ORIGINAL_CSV = ROOT / "artifacts/final/submission.csv"
ORIGINAL_SHA = "84b06ab300d90319c3f1d1dcdfce9c1bd11082d3e07c50b1ff7aac018173e107"
FINAL = ROOT / "artifacts/upgrades/kfold"
RUNS = STUDY / "jobs"
LOG = STUDY / "orchestration.log"
LOGGED = STUDY / "logged"
LOCK = STUDY / "pipeline.lock"


def event(message):
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + message
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def note(message, key):
    if (LOGGED / key).exists():
        return
    with (ROOT / "EXPERIMENTS.md").open("a") as f:
        f.write("\n" + message + "\n")
    (LOGGED / key).touch()


def kaggle(*args):
    p = subprocess.run([*CLI, *args], cwd=ROOT, capture_output=True, text=True, timeout=480)
    return p.returncode, p.stdout + p.stderr


def status(slug):
    _, out = kaggle("kernels", "status", f"{OWNER}/{slug}")
    match = re.search(r"KernelWorkerStatus\.([A-Z_]+)", out)
    if match:
        return match.group(1)
    # Kaggle masks an absent private slug as a kernels.get permission error.
    # These slugs are generated in the authenticated owner's own namespace.
    if re.search(r"not found|does not exist|404|Cannot access kernel.*kernels\.get", out, re.I):
        return "MISSING"
    raise RuntimeError(f"Cannot check {slug}: {out[-1200:]}")


def gpu_reservation(job, limit):
    path = RUNS / f"{job}.json"
    if path.is_file():
        previous = json.loads(path.read_text())
        if previous["limit"] != limit:
            raise ValueError(f"{job} reservation changed")
        return
    used = sum(json.loads(p.read_text())["limit"] * 2 for p in RUNS.glob("*.json"))
    if (used + limit * 2) / 3600 > 22:
        raise RuntimeError("Stop for approval: new reservations plus earlier project use approach 25 GPU hours")
    dump_json(path, {"limit": limit, "allocated_gpus": 2})


def execute(job, limit):
    slug = "an2dl-recipe-" + job
    folder = STUDY / job
    marker = folder / ".verified_download"
    if marker.exists():
        return job
    gpu_reservation(job, limit)
    state = status(slug)
    if state == "MISSING":
        for attempt in range(5):
            _, output = kaggle("kernels", "push", "-p", str(OUT / job), "--accelerator",
                               "NvidiaTeslaT4", "-t", str(limit))
            if "successfully pushed" in output.lower():
                event(f"{job} launched: {output.strip().splitlines()[-1]}")
                break
            if "session count" not in output.lower():
                raise RuntimeError(f"{job} launch failed: {output[-1200:]}")
            time.sleep(20)
        else:
            raise RuntimeError(f"{job} failed to acquire a T4 slot")
        state = "QUEUED"
    deadline = time.monotonic() + limit + 12 * 60
    while state not in {"COMPLETE", "ERROR", "CANCELLED", "CANCELED"}:
        if time.monotonic() > deadline:
            raise TimeoutError(f"{job} waiting for Kaggle after {state}")
        time.sleep(20)
        state = status(slug)
    folder.mkdir(parents=True, exist_ok=True)
    _, logs = kaggle("kernels", "logs", f"{OWNER}/{slug}")
    (folder / "kaggle.log").write_text(logs)
    if state != "COMPLETE":
        raise RuntimeError(f"{job} ended {state}; see {folder / 'kaggle.log'}")
    for attempt in range(3):
        code, output = kaggle("kernels", "output", f"{OWNER}/{slug}", "-p", str(folder),
                              "--page-size", "200", "-q")
        expected = folder / ("submission_validation.json" if job == "inference" else "experiment/fold_result.json")
        if code == 0 and expected.is_file():
            break
        time.sleep(10)
    else:
        raise RuntimeError(f"{job} output incomplete: {output[-1200:]}")
    if job != "inference":
        raw = json.loads(expected.read_text())
        if "T4" not in raw["device"]:
            raise ValueError(f"{job} was not trained on a T4")
        score = raw["metrics"]
        event(f"{job} complete: identity={score['identity']['weighted_f1']:.5f}, "
              f"D4={score['dihedral8']['weighted_f1']:.5f}, {raw['wall_seconds']:.0f}s")
    else:
        event("Final Kaggle inference complete; verifying downloaded bytes")
    marker.touch()
    return job


def phase(specs, *, allow_failed=False):
    """Keep at most two batch sessions active, continuing independent jobs after a failure."""
    failed = []
    completed = []
    for job, fold, cfg, _ in specs:
        make_training(job, fold, cfg, OUT / job)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = iter(specs)
        futures = {}

        def start():
            spec = next(jobs, None)
            if spec:
                job, _, _, limit = spec
                futures[pool.submit(execute, job, limit)] = job

        start()
        start()
        while futures:
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in done:
                job = futures.pop(future)
                try:
                    completed.append(future.result())
                except Exception as e:
                    failed.append(job)
                    event(f"{job} failed: {e}")
                    note(f"- {job} failed. {e}", f"{job}-failed")
                start()
    if failed and not allow_failed:
        raise RuntimeError(f"Incomplete required Kaggle jobs: {failed}")
    return completed


def pin_plan(jobs):
    for job in jobs:
        source = STUDY / job / "experiment/fold_plan.csv"
        plan = source.read_bytes()
        if PLAN.exists():
            if PLAN.read_bytes() != plan:
                raise ValueError(f"{job} returned a different five-fold plan")
        else:
            original = pd.read_csv(ROOT / "artifacts/gpu-training/experiment/split.csv")
            new = pd.read_csv(source)
            pd.testing.assert_frame_equal(new[["id", "label", "group"]], original[["id", "label", "group"]])
            if not np.array_equal(new.fold.eq(0), original.split.eq("validation")):
                raise ValueError("Kaggle's plan differs from archived E03 fold 0")
            if not (new.groupby("group").fold.nunique() == 1).all():
                raise ValueError("A group crosses folds")
            PLAN.write_bytes(plan)
            counts = new.fold.value_counts().sort_index().tolist()
            note(f"- The pinned five-fold Kaggle plan has validation counts {counts} and SHA-256 "
                 f"`{hashlib.sha256(plan).hexdigest()}`.", "fold-plan")
    if not PLAN.exists():
        raise RuntimeError("No verified Kaggle fold plan was produced; further training would violate the split constraint")


def decision(control, candidate):
    result = compare(control, candidate)
    event(f"{candidate} vs {control}: {result['gain']:+.5f} {result['status']}")
    a, b = result["scores"]["identity"], result["scores"]["dihedral8"]
    lo, hi = result["ci"]
    note(f"- {candidate} vs {control}. Identity weighted/macro F1 {a['weighted_f1']:.5f}/{a['macro_f1']:.5f}; "
         f"D4 {b['weighted_f1']:.5f}/{b['macro_f1']:.5f}. Best-view gain {result['gain']:+.5f}, "
         f"paired 95% interval [{lo:+.5f}, {hi:+.5f}]. **{result['status']}**.",
         f"{candidate}-vs-{control}")
    return result


def promoted(control, results):
    winners = [r for r in results if r["status"] == "promoted"]
    if not winners:
        return control
    return max(winners, key=lambda r: r["scores"][r["candidate_view"]]["weighted_f1"])["candidate"]


def oof(fold_jobs, recipe):
    sections = {view: [] for view in VIEWS}
    plan = pd.read_csv(PLAN)
    for fold, job in enumerate(fold_jobs):
        cfg, _, actual_fold = run_meta(job)
        if cfg != recipe or fold != actual_fold:
            raise ValueError(f"{job} is not fold {fold} of the exact promoted recipe")
        for view in VIEWS:
            frame, _ = probabilities(job, view)
            sections[view].append(frame.assign(fold=fold))
    output = STUDY / "oof"
    output.mkdir(exist_ok=True)
    summary = {}
    for view, frames in sections.items():
        frame = plan[["id", "label", "fold"]].merge(pd.concat(frames), on=["id", "label", "fold"],
                                                     how="left", validate="one_to_one", sort=False)
        p = frame[[f"p{i}" for i in CLASSES]].to_numpy()
        if len(frame) != 4328 or frame.id.nunique() != 4328 or not np.isfinite(p).all():
            raise ValueError("OOF predictions must span all labeled IDs exactly once")
        y, pred = frame.label.to_numpy(), p.argmax(1)
        frame.assign(prediction=pred).to_csv(output / f"oof_{view}.csv", index=False)
        matrix = confusion_matrix(y, pred, labels=CLASSES)
        pd.DataFrame(matrix, index=CLASSES, columns=CLASSES).to_csv(output / f"confusion_{view}.csv")
        per_class = f1_score(y, pred, labels=CLASSES, average=None, zero_division=0)
        pd.DataFrame({"label": CLASSES, "support": matrix.sum(1), "f1": per_class}).to_csv(
            output / f"per_class_{view}.csv", index=False)
        summary[view] = {**metrics(frame, p), "weighted_ci": interval(y, pred)}
    picked = max(VIEWS, key=lambda v: summary[v]["weighted_f1"])
    result = {"fold_jobs": fold_jobs, "recipe": asdict(recipe), "views": summary, "selected_view": picked,
              "n": len(plan), "plan_sha256": hashlib.sha256(PLAN.read_bytes()).hexdigest()}
    dump_json(output / "summary.json", result)
    lo, hi = summary[picked]["weighted_ci"]
    note(f"- Five-fold OOF on all 4,328 IDs. Identity weighted/macro "
         f"{summary['identity']['weighted_f1']:.5f}/{summary['identity']['macro_f1']:.5f}; D4 "
         f"{summary['dihedral8']['weighted_f1']:.5f}/{summary['dihedral8']['macro_f1']:.5f}. "
         f"Selected {picked}; weighted 95% interval [{lo:.5f}, {hi:.5f}].", "oof")
    return result


def make_inference(result, fold_jobs, recipe):
    from base64 import b64encode
    import gzip
    sources = [(f"{OWNER}/an2dl-weighted-f1-training" if job == "e03" else
                f"{OWNER}/an2dl-recipe-{job}") for job in fold_jobs]
    encoded = b64encode(gzip.compress(PLAN.read_bytes(), mtime=0)).decode()
    notebook = ROOT / "notebooks/recipe_kfold_inference.ipynb"
    write_notebook(notebook, [
        cell("# AN2DL grouped five-fold inference\n\nEach model contributes equal weight.", "markdown"),
        *common_cells(),
        cell(f'''
from tempfile import TemporaryDirectory
import base64
import gzip
import io

if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
    raise RuntimeError("Kaggle Tesla T4 required")
inputs = Path("/kaggle/input")
root = find_data_root(inputs)
output = Path("/kaggle/working")
data = gzip.decompress(base64.b64decode({encoded!r}))
if hashlib.sha256(data).hexdigest() != {result["plan_sha256"]!r}:
    raise ValueError("Fold plan checksum mismatch")
plan = pd.read_csv(io.BytesIO(data))
cfg = Config(**{asdict(recipe)!r})
checkpoint_dirs = {{}}
for path in inputs.rglob("split.csv"):
    checkpoint = path.parent / "runs" / cfg.name / "best.pt"
    if not checkpoint.is_file():
        continue
    split = pd.read_csv(path)
    pd.testing.assert_frame_equal(split[["id", "label", "group"]], plan[["id", "label", "group"]])
    held = split["split"].eq("validation")
    matching = [fold for fold in range(5) if np.array_equal(held, plan.fold.eq(fold))]
    if len(matching) != 1 or matching[0] in checkpoint_dirs:
        raise ValueError("A fold is duplicated or does not match the pinned assignments")
    checkpoint_dirs[matching[0]] = checkpoint.parent
if set(checkpoint_dirs) != set(range(5)):
    raise ValueError("All five grouped fold checkpoints are required")
with TemporaryDirectory() as temporary:
    exp = Path(temporary)
    (exp / "runs").mkdir()
    for fold, directory in checkpoint_dirs.items():
        (exp / "runs" / f"fold_{{fold}}").symlink_to(directory)
    winner = {{"members": [[f"fold_{{k}}", {result["selected_view"]!r}] for k in range(5)],
              "oof": {result["views"][result["selected_view"]]!r}, "oof_rows": 4328}}
    dump_json(exp / "selection.json", {{"winner": winner}})
    submission = run_inference(root, exp, output, cache_test=True, include_label_counts=False)
display(pd.read_csv(submission).head())
'''),
        export_cell("output", "executed_inference.ipynb"),
    ])
    stage(OUT / "inference", notebook, "an2dl-recipe-inference", "AN2DL Recipe Inference", [DATASET], sources)


def finish(result):
    if hashlib.sha256(ORIGINAL_CSV.read_bytes()).hexdigest() != ORIGINAL_SHA:
        raise ValueError("Original staged submission changed")
    subprocess.run([str(ROOT / ".venv-train/bin/python"), str(ROOT / "tools/finalize_submission.py"),
                    str(STUDY / "inference"), "--destination", str(FINAL)], check=True, cwd=ROOT)
    original, updated = pd.read_csv(ORIGINAL_CSV), pd.read_csv(FINAL / "submission.csv")
    if not original.id.equals(updated.id):
        raise ValueError("Submission IDs differ from the verified original")
    manifest = json.loads((FINAL / "submission_validation.json").read_text())
    manifest["changed_from_original"] = int(original.label.ne(updated.label).sum())
    manifest["oof_summary"] = result
    dump_json(FINAL / "submission_validation.json", manifest)
    note(f"- Final five-fold inference verified all 14,736 IDs and valid labels. "
         f"{manifest['changed_from_original']:,} predictions differ from the preserved original. "
         f"SHA-256 `{manifest['sha256']}`.", "inference")
    event(f"Verified final local CSV, {manifest['changed_from_original']:,} changed predictions")


def main():
    STUDY.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(exist_ok=True)
    LOGGED.mkdir(exist_ok=True)
    with LOCK.open("x") as file:
        file.write(str(os.getpid()))
    try:
        first = phase([(job, 0, settings()[job], 1800) for job in ("e10", "e11-192", "e11-176")],
                      allow_failed=True)
        pin_plan(first)
        augmentation = [decision("e03", job) for job in sorted(first)]
        parent = promoted("e03", augmentation)
        rotations = any(x["candidate"] == "e10" and x["status"] == "promoted" for x in augmentation)
        crop = promoted("e03", [x for x in augmentation if x["candidate"].startswith("e11")])
        if rotations and crop != "e03":
            cfg, _, _ = run_meta(crop)
            if phase([("e12", 0, settings(cfg)["e12"], 1800)], allow_failed=True):
                parent = promoted(parent, [decision(parent, "e12")])
        else:
            note("- E12 skipped. Continuous rotation and a center crop did not both qualify for promotion independently.", "e12-skip")
        cfg, _, _ = run_meta(parent)
        e13 = phase([(job, 0, settings(cfg)[job], 1800) for job in ("e13-ema", "e13-llrd")],
                    allow_failed=True)
        if "e13-ema" in e13:
            current = promoted(parent, [decision(parent, "e13-ema")])
        else:
            current = parent
        if "e13-llrd" in e13:
            if "e13-ema" in e13:
                incremental = decision("e13-ema", "e13-llrd")
            relative = decision(parent, "e13-llrd")
            current = promoted(current, [incremental] if current == "e13-ema" else [relative])
        cfg, _, _ = run_meta(current)
        _, availability = kaggle("datasets", "status", SMALL_WEIGHTS)
        if availability.strip().lower() != "ready":
            raise RuntimeError(f"Official TorchVision input unavailable: {availability}")
        if phase([("e14", 0, settings(cfg)["e14"], 2100)], allow_failed=True):
            current = promoted(current, [decision(current, "e14")])
        recipe, _, _ = run_meta(current)
        note(f"- Locked five-fold recipe: `{current}`. Fold 0 reuses its completed fit on the exact same split; "
             "the other four folds are independently trained from the same approved ImageNet-1K initialization.", "recipe")
        more_folds = [f"{current}-f{k}" for k in range(1, 5)]
        phase([(job, k, recipe, 2100) for k, job in enumerate(more_folds, 1)])
        fold_jobs = [current, *more_folds]
        result = oof(fold_jobs, recipe)
        event(f"OOF {result['selected_view']}: {result['views'][result['selected_view']]}")
        make_inference(result, fold_jobs, recipe)
        execute("inference", 2700)
        finish(result)
    finally:
        LOCK.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
