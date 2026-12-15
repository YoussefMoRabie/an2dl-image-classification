"""Generate self-contained notebooks from the canonical training module."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWNER = "youssefrabie22"
DATASET = f"{OWNER}/an2dl2627-private-competition-data"
WEIGHTS = f"{OWNER}/an2dl-torchvision-pretrained-weights"
TRAIN_SLUG = "an2dl-weighted-f1-training"


def cell(text, kind="code"):
    text = text.strip() + "\n"
    result = dict(cell_type=kind, id=hashlib.sha256(text.encode()).hexdigest()[:12],
                  metadata={}, source=text.splitlines(keepends=True))
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def common_cells():
    source = (ROOT / "src/an2dl.py").read_text()
    parts = source.split("# %% ")[1:]
    cells = []
    for part in parts:
        heading, code = part.split("\n", 1)
        cells.extend([cell(f"## {heading}", "markdown"), cell(code)])
    return cells


def write_notebook(path, cells):
    path.parent.mkdir(parents=True, exist_ok=True)
    notebook = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}}
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")


def export_cell(output_var, filename):
    return cell(f'''
# Kaggle runs the notebook through Papermill, which saves outputs between cells.
saved = Path("__notebook__.ipynb")
if saved.is_file():
    executed = json.loads(saved.read_text())
    cells = executed["cells"][:-1]
    if all(c["cell_type"] != "code" or c.get("execution_count") is not None for c in cells):
        executed["cells"] = cells
        destination = {output_var} / "{filename}"
        destination.write_text(json.dumps(executed, ensure_ascii=False) + "\\n")
        print("Exported executed notebook:", destination)
''')


def stage(path, notebook, slug, title, datasets, kernels=(), gpu=True):
    path.mkdir(parents=True, exist_ok=True)
    target = path / notebook.name
    target.write_bytes(notebook.read_bytes())
    config = {
        "id": f"{OWNER}/{slug}", "title": title, "code_file": target.name, "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": gpu,
        "enable_tpu": False, "enable_internet": False,
        "dataset_sources": list(datasets), "competition_sources": [], "kernel_sources": list(kernels),
    }
    (path / "kernel-metadata.json").write_text(json.dumps(config, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, help="Also write Kaggle CLI upload folders here")
    parser.add_argument("--fold", type=int, default=0, choices=range(5))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cpu-baseline", action="store_true")
    mode.add_argument("--cpu-study", action="store_true")
    mode.add_argument("--gpu-shift", action="store_true")
    mode.add_argument("--combine-gpu", action="store_true")
    parser.add_argument("--include-cpu", action="store_true",
                        help="Include the completed CPU transfer study in combined inference")
    args = parser.parse_args()
    if args.include_cpu and not args.combine_gpu:
        parser.error("--include-cpu requires --combine-gpu")
    common = common_cells()
    if args.gpu_shift:
        train, infer = ROOT / "notebooks/04_photometric_study.ipynb", ROOT / "notebooks/05_photometric_inference.ipynb"
        config, device, workers = "GPU_SHIFT", None, 4
    elif args.combine_gpu:
        train, infer = ROOT / "notebooks/02_train.ipynb", ROOT / "notebooks/03_inference.ipynb"
        config, device, workers = "BENCHMARK", None, 4
    elif args.cpu_study:
        train, infer = ROOT / "notebooks/02_cpu_study.ipynb", ROOT / "notebooks/03_cpu_study_inference.ipynb"
        config, device, workers = "CPU_STUDY", "cpu", 4
    elif args.cpu_baseline:
        train, infer = ROOT / "notebooks/02_cpu_baseline.ipynb", ROOT / "notebooks/03_cpu_inference.ipynb"
        config, device, workers = "CPU_BASELINE", "cpu", 4
    else:
        train, infer = ROOT / "notebooks/02_train.ipynb", ROOT / "notebooks/03_inference.ipynb"
        config, device, workers = "BENCHMARK", None, 4
    gpu = not (args.cpu_baseline or args.cpu_study)
    if args.gpu_shift:
        train_slug, infer_slug = "an2dl-photometric-study", "an2dl-photometric-inference"
        reference = "reference_dir = None"
    elif args.cpu_study:
        train_slug, infer_slug = "an2dl-cpu-transfer-study", "an2dl-cpu-study-inference"
        reference = """
references = sorted(Path("/kaggle/input").rglob("experiment_summary.json"))
references = [p.parent for p in references if (p.parent / "runs/e00_effnet_cached/best.pt").is_file()]
if len(references) != 1:
    raise FileNotFoundError(f"Expected one successful E00 output input, found {references}")
reference_dir = references[0]
"""
    else:
        train_slug = TRAIN_SLUG if gpu else "an2dl-cpu-baseline"
        infer_slug = "an2dl-final-inference" if gpu else "an2dl-cpu-inference"
        reference = "reference_dir = None"
    training_cells = [
        cell("# AN2DL 2026–2027 | Weighted F1 model development\n"
             "Use the official competition files and the permitted TorchVision weights. "
             "Only the labeled training archive is read in this notebook.", "markdown"),
        *common,
        cell("## Reproducible comparison\n"
             "All candidates use the same held-out fold. Select the checkpoint using identity-view weighted F1, "
             "then measure rotation averaging and probability ensembling on the held-out fold.", "markdown"),
        cell(f'''
DATA_ROOT = find_data_root(Path(os.environ.get("AN2DL_DATA_ROOT", "/kaggle/input")))
OUTPUT = Path(os.environ.get("AN2DL_TRAIN_OUTPUT", "/kaggle/working/experiment"))
WEIGHT_ROOT = os.environ.get("AN2DL_WEIGHT_ROOT", "/kaggle/input")
if {gpu!r} and os.environ.get("KAGGLE_KERNEL_RUN_TYPE") and not torch.cuda.is_available():
    raise RuntimeError(f"CUDA unavailable with PyTorch {{torch.__version__}}. Select a Kaggle GPU accelerator.")
{reference}
print("Competition data:", DATA_ROOT)
winner = run_benchmark(DATA_ROOT, OUTPUT, configs={config}, fold={args.fold}, workers={workers}, weight_root=WEIGHT_ROOT,
                       device={device!r}, reference_dir=reference_dir)
display(pd.DataFrame(json.loads((OUTPUT / "selection.json").read_text())["candidates"]))
display(pd.read_csv(OUTPUT / "per_class.csv"))
'''),
        export_cell("OUTPUT", "executed_training.ipynb"),
    ]
    if not args.combine_gpu:
        write_notebook(train, training_cells)
    write_notebook(infer, [
        cell("# AN2DL 2026–2027 | Final inference\n"
             "Provide the training notebook output and the competition data root. "
             "Apply the validation-selected model and verify the CSV against the original sample submission.", "markdown"),
        *common,
        cell("## Inference and CSV validation", "markdown"),
        cell(f'''
input_root = Path("/kaggle/input")
data_root = find_data_root(Path(os.environ.get("AN2DL_DATA_ROOT", input_root)))
run_root = os.environ.get("AN2DL_EXPERIMENT_ROOT")
if run_root is None:
    manifests = sorted(p.parent for p in input_root.rglob("selection.json") if (p.parent / "runs").is_dir())
    if not manifests:
        raise FileNotFoundError("No completed experiment outputs are attached")
    if len(manifests) == 1:
        run_root = manifests[0]
    else:
        from tempfile import mkdtemp
        run_root = Path(mkdtemp(prefix="an2dl-selection-")) / "combined"
        verdict = combine_benchmarks(manifests, run_root)
        print("Combined validation selection:", verdict)

output = Path(os.environ.get("AN2DL_INFERENCE_OUTPUT", "/kaggle/working"))
if not torch.cuda.is_available():
    torch.set_num_threads(min(6, os.cpu_count() or 1))
submission = run_inference(data_root, run_root, output, workers={workers}, device={device!r})
display(pd.read_csv(submission).head())
print((output / "submission_validation.json").read_text())
'''),
        export_cell("output", "executed_inference.ipynb"),
    ])
    if args.stage:
        title = "AN2DL Weighted F1 Training" if gpu else (
            "AN2DL CPU Transfer Study" if args.cpu_study else "AN2DL CPU Baseline"
        )
        refs = [f"{OWNER}/an2dl-cpu-baseline"] if args.cpu_study else []
        if not args.combine_gpu:
            stage(args.stage / "train", train, train_slug,
                  "AN2DL Photometric Study" if args.gpu_shift else title, [DATASET, WEIGHTS], refs, gpu=gpu)
        inference_sources = [f"{OWNER}/{train_slug}"]
        if args.combine_gpu:
            inference_sources.append(f"{OWNER}/an2dl-photometric-study")
            if args.include_cpu:
                inference_sources.append(f"{OWNER}/an2dl-cpu-transfer-study")
        stage(args.stage / "inference", infer, infer_slug,
              "AN2DL Final Inference" if gpu else ("AN2DL CPU Study Inference" if args.cpu_study else "AN2DL CPU Inference"),
              [DATASET], inference_sources, gpu=gpu)


if __name__ == "__main__":
    main()
