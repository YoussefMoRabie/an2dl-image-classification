"""Compare a small, fixed set of follow-up ensembles with the verified baseline."""
import argparse
from pathlib import Path
import itertools
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.an2dl import CLASSES, dump_json, weighted_macro
from compare_results import f1_weighted_fast

CONVNEXT = ("e03_convnext_full", "identity")
EFFNET = ("e02_effnet_full", "rotate4")
BASE = [CONVNEXT, EFFNET]
NATIVE = "e08_convnext_native"
SWIN = "e09_swin_full"
VIEWS = ("identity", "rotate4")


def read_runs(base, native, swin, tta=None):
    paths = {name: base / "runs" / name for name, _ in BASE}
    for source, name in ((native, NATIVE), (swin, SWIN)):
        if source is None:
            continue
        if not pd.read_csv(base / "split.csv").equals(pd.read_csv(source / "split.csv")):
            raise ValueError(f"{name} uses another split")
        paths[name] = source / "runs" / name
    groups, ids, y = {}, None, None
    for name, directory in paths.items():
        for view in VIEWS:
            frame = pd.read_csv(directory / f"validation_{view}.csv")
            if ids is None:
                ids, y = frame.id, frame.label.to_numpy(dtype=int)
            if not frame.id.equals(ids) or not np.array_equal(frame.label, y):
                raise ValueError(f"Prediction IDs or targets differ for {name}/{view}")
            p = frame[[f"p{i}" for i in CLASSES]].to_numpy()
            if not np.isfinite(p).all() or not np.allclose(p.sum(1), 1, atol=1e-4):
                raise ValueError(f"Invalid probabilities in {name}/{view}")
            groups[name, view] = p
    if tta is not None:
        if not pd.read_csv(base / "split.csv").equals(pd.read_csv(tta / "split.csv")):
            raise ValueError("Reflection study uses another split")
        for name, _ in BASE:
            frame = pd.read_csv(tta / "runs" / name / "validation_dihedral8.csv")
            if not frame.id.equals(ids) or not np.array_equal(frame.label, y):
                raise ValueError(f"Reflection study IDs or labels differ for {name}")
            groups[name, "dihedral8"] = frame[[f"p{i}" for i in CLASSES]].to_numpy()
    return ids, y, groups


def configurations(groups):
    """Limit the search to replacement and diversity changes defined before results."""
    yield BASE, (0.5, 0.5)
    c8, e8 = (CONVNEXT[0], "dihedral8"), (EFFNET[0], "dihedral8")
    if c8 in groups and e8 in groups:
        yield [c8, EFFNET], (0.5, 0.5)
        yield [CONVNEXT, e8], (0.5, 0.5)
        yield [c8, e8], (0.5, 0.5)
    native = [key for key in groups if key[0] == NATIVE]
    swin = [key for key in groups if key[0] == SWIN]
    for key in native:
        yield [EFFNET, key], (0.5, 0.5)
        yield [*BASE, key], (0.4, 0.4, 0.2)
    for key in swin:
        yield [CONVNEXT, key], (0.6, 0.4)
        yield [*BASE, key], (0.4, 0.4, 0.2)
        yield [*BASE, key], (1 / 3, 1 / 3, 1 / 3)
    for c, s in itertools.product(native, swin):
        yield [EFFNET, c, s], (1 / 3, 1 / 3, 1 / 3)


def evaluate(y, groups, seeds=(2627, 4817, 9127)):
    candidates = []
    preds = []
    for members, weights in configurations(groups):
        probabilities = np.average([groups[tuple(key)] for key in members], axis=0, weights=weights)
        rows = dict(members=members, weights=weights, **weighted_macro(y, probabilities))
        candidates.append(rows)
        preds.append(probabilities.argmax(axis=1))
    winner = max(range(len(candidates)), key=lambda i: candidates[i]["weighted_f1"])
    validation_checks = []
    for seed in seeds:
        result = np.empty_like(y)
        for fit, test in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(y, y):
            pick = max(range(len(preds)), key=lambda i: f1_weighted_fast(y[fit], preds[i][fit]))
            result[test] = preds[pick][test]
        validation_checks.append(f1_weighted_fast(y, result))
    rng = np.random.default_rng(2627)
    by_class = [np.flatnonzero(y == label) for label in CLASSES]
    gains = []
    for _ in range(2000):
        idx = np.concatenate([rng.choice(group, len(group), replace=True) for group in by_class])
        gains.append(f1_weighted_fast(y[idx], preds[winner][idx]) - f1_weighted_fast(y[idx], preds[0][idx]))
    return {
        "baseline": candidates[0], "winner": candidates[winner],
        "delta_weighted_f1": candidates[winner]["weighted_f1"] - candidates[0]["weighted_f1"],
        "paired_gain_interval": np.quantile(gains, [0.025, 0.975]).tolist(),
        "cross_fitted_selection_f1": validation_checks,
        "scope": "Reuses the 866-image development fold. Cross-fitting applies to blend selection only, since checkpoint selection used the development fold.",
        "candidates": sorted(candidates, key=lambda candidate: candidate["weighted_f1"], reverse=True),
    }, preds[0], preds[winner]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--swin", type=Path)
    parser.add_argument("--tta", type=Path)
    parser.add_argument("--base", type=Path, default=Path("artifacts/gpu-training/experiment"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ids, targets, groups = read_runs(args.base, args.native, args.swin, args.tta)
    result, old, new = evaluate(targets, groups)
    dump_json(args.output / "selection.json", result)
    pd.DataFrame({"id": ids, "target": targets, "baseline": old, "candidate": new}).to_csv(
        args.output / "validation_predictions.csv", index=False
    )
    print({key: value for key, value in result.items() if key not in {"scope", "candidates"}})


if __name__ == "__main__":
    main()
