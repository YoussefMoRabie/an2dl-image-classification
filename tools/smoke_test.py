"""Exercise split, training, checkpoint reload, inference and CSV checks using synthetic input."""
from dataclasses import replace
from pathlib import Path
import tempfile
import sys

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.an2dl import BENCHMARK, CPU_BASELINE, CPU_STUDY, find_data_root, run_benchmark, run_inference, validate_submission


def main():
    rng = np.random.default_rng(2627)
    with tempfile.TemporaryDirectory(prefix="an2dl-smoke-") as tmp:
        root = Path(tmp) / "input"
        (root / "train").mkdir(parents=True)
        (root / "test").mkdir()
        rows = []
        for label in range(10):
            for trial in range(8):
                key = f"train_{label:02d}_{trial:02d}"
                image = rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)
                image[:, :16, label % 3] = label * 25
                Image.fromarray(image).save(root / "train" / f"{key}.png")
                rows.append((key, label))
        duplicate = root / "train" / "train_00_00.png"
        (root / "train" / "train_duplicate.png").write_bytes(duplicate.read_bytes())
        rows.append(("train_duplicate", 0))
        pd.DataFrame(rows, columns=["id", "label"]).to_csv(root / "train.csv", index=False)
        sample = pd.DataFrame({"id": [f"test_{i:05d}" for i in range(4)], "label": 0})
        sample.to_csv(root / "sample_submission.csv", index=False)
        for key in sample.id:
            Image.fromarray(rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)).save(root / "test" / f"{key}.png")
        output = Path(tmp) / "experiment"
        configs = [
            replace(cfg, pretrained=False, epochs=1, frozen_epochs=int(cfg.frozen_epochs > 2),
                    image_size=64, batch_size=16)
            for cfg in (*CPU_BASELINE, *CPU_STUDY, *BENCHMARK)
        ]
        winner = run_benchmark(find_data_root(root), output, configs=configs, device="cpu", workers=0)
        path = run_inference(root, output, Path(tmp) / "inference", workers=0, exact_count=len(sample), device="cpu")
        audit = validate_submission(path, sample, exact_count=len(sample))
        split = pd.read_csv(output / "split.csv").set_index("id")
        assert set(split.split) == {"train", "validation"}
        assert split.loc["train_duplicate", "group"] == split.loc["train_00_00", "group"]
        assert split.loc["train_duplicate", "split"] == split.loc["train_00_00", "split"]
        assert all((output / "runs" / cfg.name / "best.pt").is_file() for cfg in configs)
        assert audit["rows"] == len(sample)
        print(f"Smoke test passed. Exercised {len(configs)} runs, selected {winner['members']}, and validated {audit['rows']} predictions.")


if __name__ == "__main__":
    main()
