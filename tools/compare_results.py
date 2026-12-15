"""Compare saved benchmarks on the same validation split and quantify score uncertainty."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.an2dl import CLASSES, combine_benchmarks, dump_json


def f1_weighted_fast(target, prediction):
    bins = np.bincount(10 * target + prediction, minlength=100).reshape(10, 10)
    support = bins.sum(1)
    denom = support + bins.sum(0)
    per_class = np.divide(2 * bins.diagonal(), denom, out=np.zeros(10), where=denom > 0)
    return float(np.average(per_class, weights=support))


def assess(output, samples, seed=2627):
    manifest = json.loads((output / "selection.json").read_text())
    winner = manifest["winner"]
    reference = max((c for c in manifest["candidates"] if len(c["members"]) == 1),
                    key=lambda x: x["weighted_f1"])

    def ids_and_pred(config):
        frames = [pd.read_csv(output / "runs" / name / f"validation_{view}.csv")
                  for name, view in config["members"]]
        values = np.mean([f[[f"p{i}" for i in CLASSES]].to_numpy() for f in frames], axis=0)
        return frames[0]["label"].to_numpy(dtype=int), values.argmax(1)

    y, pred = ids_and_pred(winner)
    _, single_pred = ids_and_pred(reference)
    by_class = [np.flatnonzero(y == label) for label in CLASSES]
    rng = np.random.default_rng(seed)
    scores, gains = [], []
    for _ in range(samples):
        draw = np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in by_class])
        score = f1_weighted_fast(y[draw], pred[draw])
        scores.append(score)
        gains.append(score - f1_weighted_fast(y[draw], single_pred[draw]))
    summary = {
        "resamples": samples, "seed": seed, "n_validation": len(y),
        "winner": winner, "best_single": reference,
        "weighted_f1_interval": np.quantile(scores, [0.025, 0.975]).tolist(),
        "paired_gain_interval": np.quantile(gains, [0.025, 0.975]).tolist(),
        "interpretation": "Stratified bootstrap on the common development fold. It does not correct for model selection.",
    }
    dump_json(output / "selection_bootstrap.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    winner = combine_benchmarks(args.inputs, args.output)
    bootstrap = assess(args.output, 2000)
    print(json.dumps({"winner": winner, "weighted_f1_interval": bootstrap["weighted_f1_interval"],
                      "paired_gain_interval": bootstrap["paired_gain_interval"]}, indent=2))


if __name__ == "__main__":
    main()
