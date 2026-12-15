"""Validate the four new full-data seeds and stage the D1 and eight-seed CSVs."""

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RECOVERED = ROOT / "an2dl-dec4"
SAMPLE_SHA256 = "417de953194f8497793abf5952baac3ed0ac832570979b41af6a3a026a65a73d"


def probabilities(path, rows):
    values = np.load(path, allow_pickle=False)
    assert values.shape == (rows, 10) and np.isfinite(values).all()
    assert (values >= 0).all() and np.allclose(values.sum(1), 1, atol=1e-5)
    return values


def load_run(folder, sample, slots, *, new=False):
    config = json.loads((folder / "cfg.json").read_text())
    assert config["full_fit"] and config["folds"] == slots and config["seed"] == 42
    assert config["img_size"] == 320 and config["epochs"] == 30
    assert config["pseudo_file"] == "pseudo_r5.npy"
    if new:
        assert config["save_weights"]
        ids = pd.read_csv(folder / "test_ids.csv", dtype=str)
        pd.testing.assert_series_equal(ids.id, sample.id)
        for slot in slots:
            assert (folder / f"model_fold{slot}.pt").stat().st_size > 0
    parts = [probabilities(folder / f"test_fold{slot}.npy", len(sample)) for slot in slots]
    mean = np.mean(parts, axis=0)
    np.testing.assert_array_equal(mean, probabilities(folder / "test.npy", len(sample)))
    stored = pd.read_csv(folder.parent / f"submission_{config['run_name']}.csv", dtype={"id": str})
    pd.testing.assert_frame_equal(stored, sample.assign(label=mean.argmax(1)))
    return parts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path, help="Official sample submission CSV or competition archive")
    parser.add_argument("s01", type=Path, help="Downloaded output directory for D1 seeds 42–43")
    parser.add_argument("s23", type=Path, help="Downloaded output directory for D1 seeds 44–45")
    args = parser.parse_args()
    if args.sample.suffix == ".zip":
        with ZipFile(args.sample) as archive:
            name, = [name for name in archive.namelist() if Path(name).name == "sample_submission.csv"]
            sample_bytes = archive.read(name)
    else:
        sample_bytes = args.sample.read_bytes()
    assert hashlib.sha256(sample_bytes).hexdigest() == SAMPLE_SHA256
    sample = pd.read_csv(BytesIO(sample_bytes), dtype={"id": str})
    assert len(sample) == 14736 and list(sample.columns) == ["id", "label"] and sample.id.is_unique
    fresh, previous = [], []
    for suffix, directory, slots in (("s01", args.s01, [0, 1]), ("s23", args.s23, [2, 3])):
        fresh.extend(load_run(directory / f"d1-full-r5-newaug-{suffix}", sample, slots, new=True))
        historical = f"e13-cnxs320-full-pl5-{suffix}"
        previous.extend(load_run(RECOVERED / f"an2dl-x-{historical}" / "output" / historical, sample, slots))
    baseline = np.mean(previous, axis=0).argmax(1)
    recovered_csv = pd.read_csv(RECOVERED / "subs/b12_full4seeds_r5.csv", dtype={"id": str})
    pd.testing.assert_frame_equal(recovered_csv, sample.assign(label=baseline))
    agreement = [float(np.mean(model.argmax(1) == baseline)) for model in fresh]
    for seed, fraction in zip(range(42, 46), agreement):
        print(f"Seed {seed} agrees with E13 on {fraction:.2%} of {len(sample):,} test rows.")
    if min(agreement) < .88:
        raise ValueError("A new seed failed the E13 agreement threshold. The requested four-seed and eight-seed blends cannot be certified.")
    candidates = {"d1_full4seeds_r5_newaug.csv": np.mean(fresh, axis=0),
                  "d1_e13_8model_blend.csv": np.mean([*previous, *fresh], axis=0)}
    for name, scores in candidates.items():
        path = RECOVERED / "subs" / name
        frame = sample.assign(label=scores.argmax(1))
        if not path.exists():
            frame.to_csv(path, index=False)
        pd.testing.assert_frame_equal(pd.read_csv(path, dtype={"id": str}), frame)
        changes = int((frame.label.to_numpy() != baseline).sum())
        print(f"CSV {name} changes {changes:,} of {len(sample):,} predictions versus B12 ({changes / len(sample):.2%}).")


if __name__ == "__main__":
    main()
