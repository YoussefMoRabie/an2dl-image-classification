"""Independently verify the Kaggle inference output and stage the local submission."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

EXPECTED_ROWS = 14736


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inference_output", type=Path)
    parser.add_argument("--destination", type=Path, default=Path("artifacts/final"))
    args = parser.parse_args()
    path = args.inference_output / "submission.csv"
    summary = json.loads((args.inference_output / "submission_validation.json").read_text())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if summary["sha256"] != digest or summary["rows"] != EXPECTED_ROWS or summary["columns"] != ["id", "label"]:
        raise ValueError("Submission does not match the verified Kaggle inference manifest")
    labels = {}
    with path.open(newline="") as fp:
        reader = csv.reader(fp)
        if next(reader) != ["id", "label"]:
            raise ValueError("Invalid CSV header")
        row_count = 0
        for i, row in enumerate(reader):
            if len(row) != 2 or row[0] != f"test_{i:05d}" or row[1] not in "0123456789" or len(row[1]) != 1:
                raise ValueError(f"Invalid submission row {i + 2}")
            if "label_counts" in summary:
                labels[row[1]] = labels.get(row[1], 0) + 1
            row_count += 1
    if row_count != EXPECTED_ROWS or ("label_counts" in summary and labels != summary["label_counts"]):
        raise ValueError("Unexpected number of rows or label counts")
    args.destination.mkdir(parents=True, exist_ok=True)
    for name in ("submission.csv", "submission_validation.json"):
        shutil.copyfile(args.inference_output / name, args.destination / name)
    print(f"Verified {row_count:,} rows and SHA-256 {digest}")
    print((args.destination / "submission.csv").resolve())


if __name__ == "__main__":
    main()
