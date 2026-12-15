"""Collect and audit the single-T4 Colab fallback after its worker exits."""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from investment_inputs import DEST, SAMPLE, checked_probs, digest, write_csv
from src.an2dl import validate_submission


REMOTE = "content/an2dl/results"
SESSION = "an2dl-final-investment"
SEED = 2627


def download(cli, remote, local, *, pending=False):
    local.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [*cli, "download", "--session", SESSION, f"{REMOTE}/{remote}", str(local)],
        capture_output=True, text=True, timeout=90,
    )
    if result.returncode:
        if pending and ("404 Client Error" in result.stdout or "File or directory not found:" in result.stdout):
            return False
        raise RuntimeError(f"Colab CLI could not download {remote} (exit {result.returncode}).")
    return True


def wait_for_training(cli, output):
    previous = None
    while not download(cli, "colab_exit_code.txt", output / "colab_exit_code.txt", pending=True):
        history = output / f"seed{SEED}" / "history.csv"
        if download(cli, f"seed{SEED}/history.csv", history, pending=True):
            last = history.read_text().splitlines()[-1]
            if last != previous:
                print(f"Colab epoch update: {last}", flush=True)
                previous = last
        time.sleep(55)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    cli = [str(args.cli), "--config", str(args.config)]
    output = DEST / "colab"
    if args.wait:
        wait_for_training(cli, output)
    for name in ("colab_exit_code.txt", "colab_training.log", "metrics.json", "teacher.json"):
        download(cli, name, output / name)
    assert int((output / "colab_exit_code.txt").read_text()) == 0
    metrics = json.loads((output / "metrics.json").read_text())[str(SEED)]
    teacher = json.loads((output / "teacher.json").read_text())
    expected = json.loads((DEST / "teacher.json").read_text())
    assert teacher["rows"] == expected["rows"] == 5250
    assert teacher["sources"] == expected["sources"]
    assert teacher["per_class"] == expected["pseudo_counts"]
    assert abs(teacher["cutoff"] - expected["cutoff"]) < 1e-8

    seed_path = f"seed{SEED}"
    folder = output / seed_path
    for name in ("history.csv", "run.log", "metrics.json"):
        download(cli, f"{seed_path}/{name}", folder / name)
    if metrics["collapse"] or metrics["exit_code"]:
        print(json.dumps(metrics, indent=2), flush=True)
        return

    prediction = f"submission_FULL_s{SEED}.csv"
    for name in ("test_dihedral8.npy", "test_ids.csv", prediction):
        download(cli, f"{seed_path}/{name}", folder / name)
    assert metrics["epochs"] == 22
    pd.testing.assert_series_equal(pd.read_csv(folder / "test_ids.csv", dtype=str).id, SAMPLE.id)
    values = checked_probs(np.load(folder / "test_dihedral8.npy", allow_pickle=False))
    h1 = np.load(DEST / "H1_test_dihedral8.npy", allow_pickle=False)
    agreement = float(np.mean(values.argmax(1) == h1.argmax(1)))
    assert abs(agreement - metrics["agreement"]) < 1e-12
    assert metrics["accepted"] == (agreement >= .85)
    assert validate_submission(folder / prediction, SAMPLE, include_label_counts=False) == metrics["validation"]
    submitted = pd.read_csv(folder / prediction, dtype={"id": str})
    np.testing.assert_array_equal(submitted.label, values.argmax(1))

    summary = dict(metrics, probabilities_sha256=digest(folder / "test_dihedral8.npy"))
    if metrics["accepted"]:
        h2 = np.load(DEST / "H2_test_dihedral8.npy", allow_pickle=False)
        summary["single"] = write_csv("COLAB_SINGLE", values)
        summary["blend"] = write_csv("COLAB_BLEND", np.mean([values, h1, h2], axis=0))
    (output / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
