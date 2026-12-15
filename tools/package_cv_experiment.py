"""Package one fully evaluated experiment using the original validation checks."""
import argparse
import json
import subprocess
import sys
import os
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from score_cv import metrics, read_run
from followup import ROOT
from src.an2dl import validate_submission


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("exp_id")
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--parent", default="")
    parser.add_argument("--change", required=True)
    parser.add_argument("--view", choices=("identity","rotate4","dihedral8"))
    args = parser.parse_args()
    plan = pd.read_csv(ROOT / "artifacts/recipe-study/fold_plan.csv")
    sample = pd.read_csv(ROOT / "artifacts/final/submission.csv", dtype={"id": str})
    p, seconds = read_run(args.runs, plan)
    y, folds = plan.label.to_numpy(), plan.fold.to_numpy()
    stats = {v: metrics(y, p[v], folds) for v in p}
    view = args.view or max(stats, key=lambda v: stats[v]["weighted"])
    test = []
    fold_paths = []
    pseudo_per_fold = []
    for fold in range(5):
        folder = next(root / "cv" / f"fold{fold}" for root in args.runs
                      if (root / "cv" / f"fold{fold}" / f"test_{view}.npy").exists())
        fold_paths.append(folder)
        pseudo_file = folder / "pseudo_counts.json"
        if pseudo_file.is_file():
            pseudo_per_fold.append(json.loads(pseudo_file.read_text())["per_class"])
        ids = folder / "test_ids.csv"
        if ids.exists():
            assert pd.read_csv(ids, dtype=str).id.equals(sample.id)
        else:
            assert root_is_original(folder)
        prediction = np.load(folder / f"test_{view}.npy", allow_pickle=False)
        assert prediction.shape == (len(sample), 10)
        assert np.isfinite(prediction).all() and (prediction >= 0).all()
        assert np.allclose(prediction.sum(1), 1, atol=1e-5)
        test.append(prediction)
    probs = np.mean(test, axis=0)
    suite = ROOT / "artifacts/experiment-suite"
    out = suite / "exp" / args.exp_id
    out.mkdir(parents=True, exist_ok=True)
    for fold, source in enumerate(fold_paths):
        destination = out / f"fold{fold}"
        destination.mkdir(exist_ok=True)
        checkpoint = destination / "best.pt"
        if not checkpoint.exists() or not checkpoint.samefile(source / "best.pt"):
            staged = checkpoint.with_suffix(".part")
            staged.unlink(missing_ok=True)
            os.link(source / "best.pt", staged)
            staged.replace(checkpoint)
        history = source / "history.csv"
        if not history.exists() and args.exp_id == "B1":
            base = ROOT / ("artifacts/gpu-training" if fold == 0 else f"artifacts/recipe-study/e03-f{fold}")
            history = base / "experiment/runs/e03_convnext_full/history.csv"
        if not history.exists() and args.exp_id == "B8":
            base = ROOT / ("artifacts/gpu-training" if fold == 0 else f"artifacts/morphology-study/e02-rotate-f{fold}")
            history = base / "experiment/runs/e02_effnet_full/history.csv"
        if history.exists():
            shutil.copy2(history, destination / "history.csv")
    np.save(out / "oof_probs.npy", p[view])
    np.save(out / "test_probs.npy", probs)
    filename = f"submission_{args.exp_id}.csv"
    output = out / filename
    sample.assign(label=probs.argmax(1)).to_csv(output, index=False)
    audit = validate_submission(output, sample, include_label_counts=False)
    score = stats[view]
    pd.DataFrame(score["confusion"], index=range(10), columns=range(10)).to_csv(out / "confusion.csv")
    report = dict(view=view, minutes=sum(seconds)/60, fold_minutes=[s/60 for s in seconds],
                  fold_wall_minutes=[json.loads((p / "completed.json").read_text())["wall_seconds"]/60 for p in fold_paths],
                  views=stats, validation=audit, pseudo_per_fold=pseudo_per_fold, **score)
    sources_path = suite / "exp" / "sources.json"
    sources = json.loads(sources_path.read_text()) if sources_path.exists() else {}
    sources[args.exp_id] = args.runs[0].name
    sources_path.write_text(json.dumps(sources, indent=2) + "\n")
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    submissions = suite / "submissions"
    submissions.mkdir(exist_ok=True)
    (submissions / filename).write_bytes(output.read_bytes())
    notes = ""
    if args.parent:
        parent = suite / "exp" / args.parent / "metrics.json"
        if parent.exists():
            control = json.loads(parent.read_text())
            if abs(control["weighted"] - score["weighted"]) < control["fold_std"]:
                notes = "Difference from parent is smaller than its fold standard deviation."
    row = dict(exp_id=args.exp_id, parent=args.parent, change=args.change,
               oof_weighted_f1=score["weighted"], oof_macro_f1=score["macro"],
               fold_std=score["fold_std"], f1_class7=score["per_class"][7],
               f1_class0=score["per_class"][0], f1_class4=score["per_class"][4],
               n_pseudo=int(np.sum(pseudo_per_fold)), minutes=report["minutes"], submission_file=filename, notes=notes)
    ledger = suite / "results.csv"
    table = pd.read_csv(ledger) if ledger.exists() else pd.DataFrame(columns=row.keys())
    screened = []
    for path in sorted(suite.glob("*_screen.json")):
        exp_id = path.name.removesuffix("_screen.json")
        if exp_id != args.exp_id and exp_id not in set(table.exp_id):
            trial = json.loads(path.read_text())
            detail = ", ".join(f"{gain:+.5f}" for gain in trial["fold_gains"])
            screened.append(dict(exp_id=exp_id,parent=trial["parent"],change=trial["change"],
                                 notes=f"Screened only. Fold gains {detail}."))
    table = pd.concat([table[table.exp_id != args.exp_id], pd.DataFrame([row,*screened])], ignore_index=True)
    table.sort_values("oof_weighted_f1", ascending=False).to_csv(ledger, index=False)
    duplicate_audit = ROOT/"artifacts/cv-study/duplicate-audit"
    if (duplicate_audit/"duplicate_label_overrides.csv").is_file():
        subprocess.run([sys.executable,str(ROOT/"tools/apply_duplicate_overrides.py"),str(duplicate_audit)],check=True)


def root_is_original(folder):
    return folder.parents[1].name == "e03-baseline" and json.loads(
        (folder / "completed.json").read_text())["test"]


if __name__ == "__main__":
    main()
