"""Stage and run the leaderboard-guided ConvNeXt follow-up."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from build_notebooks import OWNER
from followup import ROOT
from run_cv_study import CLI, OUT, PLAN, PY, run
from score_cv import metrics, read_run
from src.an2dl import validate_submission

SUITE = ROOT / "artifacts/experiment-suite"
EXP = SUITE / "exp"
VIEW = "dihedral8"
INITIAL = {"B1": "e03-baseline", "B7": "b7-small-full", "D1": "d1-hard"}
RECIPES = {"D2": ("d2-small-convnext-full", "B7", ("B1", "B7"), 16),
           "D3": ("d3-round2-convnext-full", "D1", ("D1", "B7"), 22)}
BLENDS = {"E1": ("D1", "B7"), "E2": ("D2", "D1"), "E3": ("D2", "D1", "B7"),
          "E4": ("D2", "D3", "seed4817", "seed7919")}
PUBLIC = {"D1": .8281, "B7": .8265, "B1": .8221, "C1": .8199, "C2": .8199,
          "C3": .8131, "B8": .7831, "teammate_four_model": .8157}
SAMPLE = pd.read_csv(ROOT / "artifacts/final/submission.csv", dtype={"id": str})
PLAN_SHA = hashlib.sha256((ROOT / "artifacts/recipe-study/fold_plan.csv").read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def fold_source(exp, fold):
    sources = read_json(EXP / "sources.json")
    folder = OUT / sources[exp] / "cv" / f"fold{fold}"
    record = read_json(folder / "completed.json")
    assert record["fold"] == fold and record["plan_sha256"] == PLAN_SHA and record["test"]
    assert record["config"]["backbone"] in ("convnext_small", "convnext_tiny")
    ids = folder / "test_ids.csv"
    if ids.is_file():
        pd.testing.assert_series_equal(pd.read_csv(ids, dtype=str).id, SAMPLE.id)
    else:
        assert exp == "B1" and sources[exp] == INITIAL["B1"]
    path = folder / f"test_{VIEW}.npy"
    values = np.load(path, allow_pickle=False)
    assert values.shape == (len(SAMPLE), 10) and np.isfinite(values).all()
    assert (values >= 0).all() and np.allclose(values.sum(1), 1, atol=1e-5)
    return path, values


def report_weighted(oof):
    index = pd.read_csv(EXP / "S/oof_index.csv")
    pd.testing.assert_frame_equal(index[["id", "label", "fold"]], PLAN[["id", "label", "fold"]])
    pred = oof.argmax(1)
    y, folds, weights = index.label.to_numpy(), index.fold.to_numpy(), index.testlike_weight.to_numpy()
    fold_scores = [f1_score(y[folds == f], pred[folds == f], average="weighted",
                            sample_weight=weights[folds == f]) for f in range(5)]
    return dict(testlike_oof_weighted_f1=f1_score(y, pred, average="weighted", sample_weight=weights),
                testlike_oof_macro_f1=f1_score(y, pred, average="macro", sample_weight=weights),
                testlike_fold_std=float(np.std(fold_scores)))


def update_ledger(exp, extra):
    ledger = SUITE / "results.csv"
    table = pd.read_csv(ledger).set_index("exp_id")
    for name, value in extra.items():
        table.loc[exp, name] = value
    table["public_lb_weighted_f1"] = table.index.map(PUBLIC.get)
    table.sort_values("oof_weighted_f1", ascending=False).to_csv(ledger)


def update_order():
    lines = ["# Submit order", "",
             "Public scores supplied by the team rank the tested recipes. New candidates follow the requested order.",
             "OOF scores show pooled weighted F1 ± fold SD. Test-like OOF is reported for reference.", "",
             "| Order | Candidate | Public LB | OOF | Test-like OOF |",
             "|---:|---|---:|---:|---:|"]
    ordered = ("E1", "D2", "D3", "E2", "E3", "E4")
    for rank, exp in enumerate(ordered, 1):
        path = EXP / exp / "metrics.json"
        if not path.is_file():
            lines.append(f"| {rank} | {exp} (pending) | — | — | — |")
            continue
        score = read_json(path)
        lines.append(f"| {rank} | [submission_{exp}.csv](submissions/submission_{exp}.csv) | — | "
                     f"{score['weighted']:.5f} ± {score['fold_std']:.5f} | "
                     f"{score['testlike_oof_weighted_f1']:.5f} ± {score['testlike_fold_std']:.5f} |")
    lines += ["", "## Scored references", "",
              "| Recipe | Public LB | OOF | Test-like OOF |",
              "|---|---:|---:|---:|"]
    for exp in ("D1", "B7", "B1"):
        score = read_json(EXP / exp / "metrics.json")
        oof = read_run([OUT / INITIAL[exp]], PLAN)[0][VIEW]
        diagnostic = report_weighted(oof)
        lines.append(f"| {exp} | {PUBLIC[exp]:.4f} | {score['weighted']:.5f} ± {score['fold_std']:.5f} | "
                     f"{diagnostic['testlike_oof_weighted_f1']:.5f} ± {diagnostic['testlike_fold_std']:.5f} |")
    lines += ["", "S3 remains exploratory.",
              "", "D1 uses a ConvNeXt-Tiny checkpoint trained with a legacy B1/B8 teacher. No new teacher uses EfficientNet model probabilities directly.", ""]
    (SUITE / "SUBMIT_ORDER.md").write_text("\n".join(lines))
    write_json(SUITE / "public_leaderboard.json", {"source": "Team-reported public scores", "scores": PUBLIC})


def blend(exp):
    members = BLENDS[exp]
    sources = read_json(EXP / "sources.json")
    oof = np.mean([read_run([OUT / sources[m]], PLAN)[0][VIEW] for m in members], axis=0)
    test = np.mean([np.mean([fold_source(m, f)[1] for f in range(5)], axis=0) for m in members], axis=0)
    score = metrics(PLAN.label.to_numpy(), oof, PLAN.fold.to_numpy())
    score.update(report_weighted(oof), view=VIEW, minutes=0)
    out = EXP / exp
    out.mkdir(exist_ok=True)
    np.save(out / "oof_probs.npy", oof)
    np.save(out / "test_probs.npy", test)
    write_json(out / "selection.json", {"members": [[m, VIEW] for m in members],
                                        "weights": [1 / len(members)] * len(members),
                                        "log_probability_offsets": [0] * 10})
    audit = ROOT / "artifacts/cv-study/duplicate-audit/duplicate_label_overrides.csv"
    overrides = pd.read_csv(audit, dtype={"id": str}).set_index("id").label
    frame = SAMPLE.assign(label=test.argmax(1))
    assert overrides.index.is_unique and overrides.index.isin(frame.id).all()
    matched = frame.id.isin(overrides.index)
    frame.loc[matched, "label"] = frame.id[matched].map(overrides).to_numpy(dtype=int)
    file = f"submission_{exp}.csv"
    frame.to_csv(out / file, index=False)
    score["validation"] = validate_submission(out / file, SAMPLE, include_label_counts=False)
    (SUITE / "submissions" / file).write_bytes((out / file).read_bytes())
    write_json(out / "metrics.json", score)
    update_ledger(exp, dict(parent="/".join(members), change="Equal ConvNeXt dihedral8 blend",
                           oof_weighted_f1=score["weighted"], oof_macro_f1=score["macro"],
                           fold_std=score["fold_std"], f1_class7=score["class7"], f1_class0=score["per_class"][0],
                           f1_class4=score["per_class"][4], minutes=0, submission_file=file,
                           **report_weighted(oof)))
    update_order()
    print(exp, score["weighted"], score["fold_std"], score["validation"], flush=True)


def training_flags(exp, parent, teachers, epochs, seed):
    sources = read_json(EXP / "sources.json")
    cfg = read_json(OUT / sources[parent] / "cv/fold0/completed.json")["config"]
    cfg.update(epochs=epochs, seed=seed)
    teacher_names = {f"an2dl-cv-{sources[m]}": 1 / len(teachers) for m in teachers}
    hashes = {str(f): {f"an2dl-cv-{sources[m]}": hashlib.sha256(fold_source(m, f)[0].read_bytes()).hexdigest()
                       for m in teachers} for f in range(5)}
    settings = ",".join(f"{k}={v!r}" for k, v in cfg.items())
    flags = ("--exp-id", exp, "--test", "--export-view", VIEW, "--settings", settings,
             "--teachers", json.dumps(teacher_names), "--teacher-hashes", json.dumps(hashes),
             "--pseudo-threshold", ".90", "--pseudo-max", "0", "--pseudo-class-cap", "1.5")
    return flags, cfg, hashes


def train(exp, recipe, *, seed=2627, launch_only=False, recipe_parent=None):
    slug, parent, teachers, epochs = recipe
    flags, cfg, hashes = training_flags(exp, parent, teachers, epochs, seed)
    if launch_only:
        subprocess.run([PY, "tools/build_cv.py", slug, *flags], check=True)
        ref = f"{OWNER}/an2dl-cv-{slug}"
        status = subprocess.run([*CLI, "kernels", "status", ref], capture_output=True, text=True, timeout=45)
        if not any(f".{state}" in status.stdout for state in ("QUEUED", "RUNNING", "COMPLETE")):
            subprocess.run([*CLI, "kernels", "push", "-p", f"/tmp/an2dl-cv-{slug}",
                            "--accelerator", "NvidiaTeslaT4", "-t", "16200"], check=True)
        else:
            print(status.stdout.strip(), flush=True)
        return
    folder = run(slug, flags, limit=16200)
    for fold in range(5):
        item = read_json(folder / "cv" / f"fold{fold}" / "completed.json")
        assert item["config"] == cfg and item["test"] and item["fold"] == fold
        signature = {"config": cfg, "inputs": item["inputs"], "fold": fold}
        digest = hashlib.sha256(json.dumps(signature, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        assert item["fingerprint"] == digest and item["inputs"]["teacher_arrays"] == hashes[str(fold)]
        assert item["training_signature"]["threshold"] == .90
        assert item["training_signature"]["max_ratio"] == 0
        assert item["training_signature"]["class_cap"] == 1.5
    subprocess.run([PY, "tools/package_cv_experiment.py", exp, str(folder), "--view", VIEW,
                    "--parent", recipe_parent or parent,
                    "--change", f"0.90 hard pseudo-labels from {'/'.join(teachers)}; seed {seed}"],
                   check=True)
    path = EXP / exp / "metrics.json"
    report = read_json(path)
    extra = report_weighted(np.load(EXP / exp / "oof_probs.npy", allow_pickle=False))
    report.update(extra)
    write_json(path, report)
    write_json(EXP / exp / "selection.json", {"members": [[exp, VIEW]], "weights": [1.0],
                                            "log_probability_offsets": [0] * 10, "teachers": list(teachers)})
    update_ledger(exp, extra)
    update_order()
    print(exp, report["weighted"], report["fold_std"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("e1", "d2", "d3", "rest", "all"))
    parser.add_argument("--launch-only", action="store_true")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    if args.launch_only and args.step not in ("d2", "d3"):
        parser.error("--launch-only requires d2 or d3")
    def publish():
        if args.publish and not args.launch_only:
            subprocess.run([PY, "tools/export_suite_to_kaggle.py"], check=True)

    if args.step in ("e1", "all"):
        blend("E1")
        publish()
    for exp in ("D2", "D3"):
        if args.step in (exp.lower(), "all"):
            train(exp, RECIPES[exp], launch_only=args.launch_only)
            publish()
    if args.step in ("rest", "all"):
        # D1 has the only public score. Use grouped OOF to choose a new recipe when
        # it clears the paired advancement rule on the same five folds.
        reference = read_json(EXP / "D1/metrics.json")
        eligible = ["D1"]
        for exp in RECIPES:
            candidate = read_json(EXP / exp / "metrics.json")
            gains = np.subtract(candidate["fold_scores"], reference["fold_scores"])
            if gains.mean() > .003 and gains.min() >= -.015:
                eligible.append(exp)
        best = max(eligible, key=lambda e: read_json(EXP / e / "metrics.json")["weighted"])
        _, parent, teachers, epochs = RECIPES.get(best, ("", "D1", ("B1", "B7"), 16))
        write_json(SUITE / "seed_recipe.json", {"parent": best, "teachers": teachers,
                   "rule": "Prefer public-tested D1 unless a new recipe clears the paired OOF gate.",
                   "d1_teacher_replaced": best == "D1"})
        for seed in (4817, 7919):
            train(f"seed{seed}", (f"{best.lower()}-convnext-seed{seed}", parent, teachers, epochs),
                  seed=seed, recipe_parent=best)
            publish()
        for exp in ("E2", "E3", "E4"):
            blend(exp)
        publish()


if __name__ == "__main__":
    main()
