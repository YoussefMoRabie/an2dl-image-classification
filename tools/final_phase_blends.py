"""Audit the teammate prediction bundles and stage the CPU-only final-phase blends."""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from build_notebooks import ROOT
from investment_inputs import DEST, SAMPLE, checked_probs, digest
from src.an2dl import validate_submission


SOURCE = ROOT / "artifacts/haseeb"
OUTPUT = ROOT / "artifacts/final-phase"


def save_candidate(name, probabilities, output=OUTPUT):
    probabilities = checked_probs(probabilities)
    np.save(output / f"{name}_test_dihedral8.npy", probabilities)
    file = output / "submissions" / f"submission_{name}.csv"
    file.parent.mkdir(parents=True, exist_ok=True)
    SAMPLE.assign(label=probabilities.argmax(1)).to_csv(file, index=False)
    return validate_submission(file, SAMPLE, include_label_counts=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new", action="store_true", help="Audit runs 04, 06, and 07 and stage BL12/BL13.")
    args = parser.parse_args()
    clean = pd.read_csv(SOURCE / "folds_purged_clean_v2.csv", dtype={"id": str})
    assert len(clean) == 3297 and clean.id.is_unique and set(clean.label) == set(range(10))
    h1 = checked_probs(np.load(DEST / "H1_test_dihedral8.npy", allow_pickle=False))
    h2 = checked_probs(np.load(DEST / "H2_3f_test_dihedral8.npy", allow_pickle=False))
    records = {}
    test = {}
    runs = (("run_04", "04"), ("run_06", "06"), ("run_07", "07")) if args.new else (("ConvNeXt-S", "02"), ("SwinV2", "03"))
    for key, number in runs:
        run, = SOURCE.glob(f"run_{number}_*")
        summary = json.loads((run / "summary.json").read_text())
        oof = np.load(run / "oof_probs.npy", allow_pickle=False)
        assert oof.shape == (len(clean), 10) and np.isfinite(oof).all()
        assert (oof >= 0).all() and np.allclose(oof.sum(axis=1), 1, atol=1e-5)
        score = f1_score(clean.label, oof.argmax(1), average="weighted")
        assert abs(score - summary["oof_weighted_f1"]) < 1e-12
        best = checked_probs(np.load(run / "test_probs.npy", allow_pickle=False))
        test[key] = best
        records[key] = dict(
            oof_weighted_f1=score,
            summary_weighted_f1=summary["oof_weighted_f1"],
            summary_unbiased_weighted_f1=summary.get("unbiased_oof_wf1"),
            h1_agreement=float(np.mean(best.argmax(1) == h1.argmax(1))),
            test_sha256=digest(run / "test_probs.npy"),
        )

    if args.new:
        members = [test["run_06"], test["run_07"], h1, h2]
        candidates = {"BL12": np.mean(members, axis=0), "BL13": np.mean([*members, test["run_04"]], axis=0)}
    else:
        candidates = {
            "BL10": np.mean([h1, h2, test["ConvNeXt-S"]], axis=0),
            "BL11": np.mean([h1, h2, test["ConvNeXt-S"], test["SwinV2"]], axis=0),
            "HASEEB_SWINV2": test["SwinV2"],
        }
    audit = dict(models=records, submissions={name: save_candidate(name, probs) for name, probs in candidates.items()})
    name = "haseeb_new_audit.json" if args.new else "haseeb_audit.json"
    (OUTPUT / name).write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
