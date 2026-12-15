"""Cross-fit low-capacity class offsets against the original weighted F1 baseline."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from compare_results import f1_weighted_fast
from compare_upgrade import BASE, read_runs
from src.an2dl import CLASSES, dump_json, weighted_macro

GRID = (0.0, -0.2, 0.2, -0.4, 0.4)
SEEDS = (2627, 4817, 9127)
PENALTY = 0.008


def fit_offsets(logp, y):
    """Fit bounded shifts with a quadratic penalty. Use only the given fit rows."""
    offsets = np.zeros(len(CLASSES), dtype=float)
    support = np.bincount(y, minlength=len(CLASSES))
    f1 = f1_score(y, logp.argmax(1), labels=CLASSES, average=None, zero_division=0)
    order = np.argsort(-support * (1 - f1), kind="stable")
    for _ in range(2):
        for c in order:
            best = f1_weighted_fast(y, (logp + offsets).argmax(1)) - PENALTY * np.square(offsets).sum()
            chosen = offsets[c]
            for step in GRID:
                candidate = offsets.copy()
                candidate[c] = step
                score = f1_weighted_fast(y, (logp + candidate).argmax(1)) - PENALTY * np.square(candidate).sum()
                if score > best + 1e-12:
                    best, chosen = score, step
            offsets[c] = chosen
    return offsets


def mixture(groups, config):
    return np.average([groups[tuple(key)] for key in config["members"]],
                      weights=config["weights"], axis=0)


def cross_fit(logp, y):
    results = []
    for seed in SEEDS:
        labels = np.empty_like(y)
        for fit, held in StratifiedKFold(5, shuffle=True, random_state=seed).split(logp, y):
            labels[held] = (logp[held] + fit_offsets(logp[fit], y[fit])).argmax(1)
        results.append(labels)
    return results


def paired_interval(y, baseline, calibrated):
    rng = np.random.default_rng(SEEDS[0])
    groups = [np.flatnonzero(y == c) for c in CLASSES]
    changes = []
    for _ in range(2000):
        sample = np.concatenate([rng.choice(items, len(items), replace=True) for items in groups])
        before = f1_weighted_fast(y[sample], baseline[sample])
        after = np.mean([f1_weighted_fast(y[sample], values[sample]) for values in calibrated])
        changes.append(after - before)
    return np.quantile(changes, [0.025, 0.975]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--swin", type=Path)
    parser.add_argument("--tta", type=Path)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=Path("artifacts/gpu-training/experiment"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ids, y, groups = read_runs(args.base, args.native, args.swin, args.tta)
    baseline = {"members": BASE, "weights": [0.5, 0.5]}
    original = mixture(groups, baseline).argmax(1)
    initial = f1_weighted_fast(y, original)
    uncalibrated = json.loads(args.comparison.read_text())["winner"]
    candidates = [baseline]
    if uncalibrated["members"] != [list(member) for member in BASE]:
        candidates.append(uncalibrated)
    results = []
    for config in candidates:
        options = {key: config[key] for key in ("members", "weights")}
        logp = np.log(mixture(groups, config).clip(min=1e-9))
        materialized = cross_fit(logp, y)
        metrics = [weighted_macro(y, np.eye(len(CLASSES))[labels]) for labels in materialized]
        offsets = fit_offsets(logp, y)
        estimate = {key: float(np.mean([row[key] for row in metrics])) for key in metrics[0]}
        result = {
            **options, **estimate, "log_probability_offsets": offsets.tolist(),
            "evaluation": "Mean over three repeats of 5-fold cross-fitted offset calibration",
            "cross_fitted_weighted_f1": [row["weighted_f1"] for row in metrics],
            "apparent_fit_weighted_f1": f1_weighted_fast(y, (logp + offsets).argmax(1)),
            "paired_gain_interval": paired_interval(y, original, materialized),
        }
        results.append((result, materialized))
    winner, predictions = max(results, key=lambda value: value[0]["weighted_f1"])
    report = {
        "baseline_weighted_f1": initial, "winner": winner,
        "delta_weighted_f1": winner["weighted_f1"] - initial,
        "settings": {"grid": GRID, "quadratic_penalty": PENALTY, "seeds": SEEDS},
        "scope": "Cross-fitting is for offset fitting only. The checkpoints and ensemble choices reuse the development fold.",
        "candidates": [item[0] for item in results],
    }
    dump_json(args.output / "selection.json", report)
    pd.DataFrame({"id": ids, "target": y, "baseline": original, **{
        f"calibrated_seed_{seed}": labels for seed, labels in zip(SEEDS, predictions)
    }}).to_csv(args.output / "cross_fitted_predictions.csv", index=False)
    print(json.dumps({key: value for key, value in report.items() if key != "candidates"}, indent=2))


if __name__ == "__main__":
    main()
