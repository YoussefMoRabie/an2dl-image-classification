"""Run the canonical training and inference entry points outside a notebook."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.an2dl import BENCHMARK, CPU_BASELINE, CPU_STUDY, find_data_root, run_benchmark, run_inference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "infer"))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--fold", type=int, default=0, choices=range(5))
    parser.add_argument("--workers", default=0, type=int)
    parser.add_argument("--suite", choices=("benchmark", "cpu", "cpu-study"), default="benchmark")
    args = parser.parse_args()
    root = find_data_root(args.data)
    if args.stage == "train":
        suites = {"benchmark": BENCHMARK, "cpu": CPU_BASELINE, "cpu-study": CPU_STUDY}
        run_benchmark(root, args.output, configs=suites[args.suite],
                      fold=args.fold, workers=args.workers, weight_root=args.weights, device=args.device,
                      reference_dir=args.experiment)
    else:
        if args.experiment is None:
            parser.error("--experiment is required for infer")
        run_inference(root, args.experiment, args.output, workers=args.workers, device=args.device)


if __name__ == "__main__":
    main()
