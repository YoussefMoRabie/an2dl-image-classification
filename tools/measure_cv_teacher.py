"""Measure coverage and correctness of a fixed fold-local D4 teacher."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_cv_study import OUT, PLAN
from score_cv import read_run
from run_supervised_suite import SUITE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("D2", "D3"))
    parser.add_argument("--threshold", default=.90, type=float)
    args = parser.parse_args()
    registry = json.loads((SUITE / "exp/sources.json").read_text())
    names = ("B1", "B7") if args.stage == "D2" else ("D1", "B7")
    weights = [0.5, 0.5]
    arrays = [read_run([OUT / registry[name]], PLAN)[0]["dihedral8"] for name in names]
    teacher = np.average(arrays, axis=0, weights=weights)
    y = PLAN.label.to_numpy()
    prediction = teacher.argmax(1)
    confident = teacher.max(1) >= args.threshold
    def rate(mask):
        subset = (prediction == y)[mask]
        return {"count": int(mask.sum()), "correct": int(subset.sum()),
                "accuracy": float(subset.mean()) if subset.size else None}
    metrics = {
        "source": args.stage, "members": names, "weights": weights, "threshold": args.threshold,
        "overall": rate(confident),
        "by_true_class": {str(k): rate(confident & (y == k)) for k in range(10)},
        "by_predicted_class": {str(k): rate(confident & (prediction == k)) for k in range(10)},
        "log_probability_offsets": [0] * 10,
    }
    output = SUITE / f"teacher_reliability_{args.stage}.json"
    output.write_text(json.dumps(metrics, indent=2) + "\n")
    print(args.stage, metrics["overall"], flush=True)


if __name__ == "__main__":
    main()
