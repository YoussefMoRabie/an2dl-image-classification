"""Build isolated Kaggle follow-up notebooks from the project source."""
import argparse
import json
from pathlib import Path

from build_notebooks import DATASET, OWNER, ROOT, TRAIN_SLUG, cell, common_cells, export_cell, stage, write_notebook

SWIN_WEIGHTS = f"{OWNER}/an2dl-torchvision-swin-weights"


def training(stage_dir, profile):
    if profile == "native":
        slug, title, config = "an2dl-native-resolution", "AN2DL Native Resolution", "GPU_NATIVE"
        filename = "08_native_resolution.ipynb"
        sources, kernels = [DATASET], [f"{OWNER}/{TRAIN_SLUG}"]
        initialization = """
sources = [p.parent for p in input_root.rglob("split.csv")
           if (p.parent / "runs/e03_convnext_full/best.pt").is_file()]
if len(sources) != 1:
    raise ValueError(f"Expected one ConvNeXt benchmark output, found {sources}")
warm_start = (sources[0], "e03_convnext_full")
"""
    else:
        slug, title, config = "an2dl-swin-transformer-study", "AN2DL Swin Transformer Study", "GPU_SWIN"
        filename = "09_swin_study.ipynb"
        sources, kernels = [DATASET, SWIN_WEIGHTS], []
        initialization = "warm_start = None"
    notebook = ROOT / "notebooks" / filename
    write_notebook(notebook, [
        cell(f"# {title}\n\nUses the same fit and development split as the original benchmark.", "markdown"),
        *common_cells(),
        cell(f'''
if not torch.cuda.is_available():
    raise RuntimeError(f"CUDA required for this experiment. PyTorch {{torch.__version__}}")
input_root = Path("/kaggle/input")
data_root = find_data_root(input_root)
output = Path("/kaggle/working/experiment")
{initialization}
result = run_benchmark(data_root, output, configs={config}, weight_root=input_root,
                       fold=0, workers=4, warm_start=warm_start)
display(pd.DataFrame(json.loads((output / "selection.json").read_text())["candidates"]))
'''),
        export_cell("output", "executed_training.ipynb"),
    ])
    stage(stage_dir, notebook, slug, title, sources, kernels)


def inference(stage_dir, selection_path):
    winner = json.loads(selection_path.read_text())["winner"]
    source_by_model = {
        "e02_effnet_full": TRAIN_SLUG, "e03_convnext_full": TRAIN_SLUG,
        "e08_convnext_native": "an2dl-native-resolution", "e09_swin_full": "an2dl-swin-transformer-study",
    }
    kernels = sorted({f"{OWNER}/{source_by_model[name]}" for name, _ in winner["members"]})
    notebook = ROOT / "notebooks/10_upgrade_inference.ipynb"
    write_notebook(notebook, [
        cell("# AN2DL follow-up inference\n\nApply the measured development-fold candidate to the Kaggle test set.", "markdown"),
        *common_cells(),
        cell(f'''
from tempfile import TemporaryDirectory

input_root = Path("/kaggle/input")
output = Path("/kaggle/working")
data = find_data_root(input_root)
winner = {winner!r}
with TemporaryDirectory(prefix="an2dl-upgrade-") as directory:
    manifest = Path(directory)
    (manifest / "runs").mkdir()
    for name, _ in winner["members"]:
        paths = list(input_root.rglob(f"runs/{{name}}/best.pt"))
        if len(paths) != 1:
            raise ValueError(f"Expected a single checkpoint for {{name}}: {{paths}}")
        (manifest / "runs" / name).symlink_to(paths[0].parent)
    dump_json(manifest / "selection.json", {{"winner": winner}})
    submission = run_inference(data, manifest, output, cache_test=True)
display(pd.read_csv(submission).head())
'''),
        export_cell("output", "executed_inference.ipynb"),
    ])
    stage(stage_dir, notebook, "an2dl-upgrade-inference", "AN2DL Upgrade Inference", [DATASET], kernels)


def test_views(stage_dir):
    title = "AN2DL Reflection and Rotation Study"
    notebook = ROOT / "notebooks/11_reflection_study.ipynb"
    write_notebook(notebook, [
        cell(f"# {title}\n\nEvaluate reflected and rotated views of the development images.", "markdown"),
        *common_cells(),
        cell('''
device = torch.device("cuda")
if not torch.cuda.is_available():
    raise RuntimeError("CUDA required for this experiment")
inputs = Path("/kaggle/input")
root = find_data_root(inputs)
output = Path("/kaggle/working/experiment")
output.mkdir(exist_ok=True)
sources = [p.parent for p in inputs.rglob("split.csv")
           if (p.parent / "runs/e03_convnext_full/best.pt").is_file()]
if len(sources) != 1:
    raise ValueError(f"Expected one original benchmark output, found {sources}")
source = sources[0]
split = pd.read_csv(source / "split.csv")
shutil.copyfile(source / "split.csv", output / "split.csv")
val = split.loc[split["split"].eq("validation")]
summary = {}
for name in ("e03_convnext_full", "e02_effnet_full"):
    model, cfg = load_checkpoint(source / "runs" / name / "best.pt", device)
    ds = GalaxyDataset(val.id, cfg.image_size, directory=root / "train", labels=val.label.to_numpy())
    batches = make_loader(ds, cfg.batch_size, device, 4, cfg.seed)
    scores, y, ids, _ = predict(model, batches, device, DIHEDRAL8)
    df = pd.DataFrame(scores, columns=[f"p{i}" for i in CLASSES])
    df.insert(0, "label", y)
    df.insert(0, "id", ids)
    destination = output / "runs" / name
    destination.mkdir(parents=True)
    df.to_csv(destination / "validation_dihedral8.csv", index=False)
    summary[name] = weighted_macro(y, scores)
    del model, batches
    torch.cuda.empty_cache()
dump_json(output / "tta_summary.json", summary)
display(pd.DataFrame(summary).T)
'''),
        export_cell("output", "executed_evaluation.ipynb"),
    ])
    stage(stage_dir, notebook, "an2dl-reflection-and-rotation-study", title, [DATASET], [f"{OWNER}/{TRAIN_SLUG}"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("native", "swin", "inference", "tta"))
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    args = parser.parse_args()
    if args.profile == "inference":
        if args.selection is None:
            parser.error("inference requires --selection")
        inference(args.stage, args.selection)
    elif args.profile == "tta":
        test_views(args.stage)
    else:
        training(args.stage, args.profile)


if __name__ == "__main__":
    main()
