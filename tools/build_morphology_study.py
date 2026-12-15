"""Evaluate fixed transformations with each image's original held-out model."""
import argparse
from pathlib import Path
import hashlib
from build_notebooks import ROOT, DATASET, OWNER, TRAIN_SLUG, cell, common_cells, stage, write_notebook

plan_sha = hashlib.sha256((ROOT / 'artifacts/recipe-study/fold_plan.csv').read_bytes()).hexdigest()
slug = 'an2dl-morphology-view-study'
notebook = ROOT / 'notebooks/morphology_view_study.ipynb'
code = '''
if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
    raise RuntimeError("Kaggle Tesla T4 required")
inputs = Path("/kaggle/input")
out = Path("/kaggle/working")
plan_file = next(p for p in inputs.rglob("fold_plan.csv") if hashlib.sha256(p.read_bytes()).hexdigest() == PLAN_SHA)
plan = pd.read_csv(plan_file)
data = find_data_root(inputs)
rows = read_metadata(data)
pixels, groups = load_training_images(data, rows)
pd.testing.assert_frame_equal(rows.assign(group=groups), plan[["id", "label", "group"]])
assert rows.id.is_unique and len(rows) == 4328 and plan.groupby("group").fold.nunique().max() == 1
# Fixed intensity mapping, applied identically to every image with no fitted statistics.
levels = np.arange(256) / 255
lut = np.rint(255 * np.arcsinh(3 * levels) / np.arcsinh(3)).astype(np.uint8)
probabilities = {key: np.full((len(rows), 10), np.nan) for key, _ in VIEWS_TO_TEST}
seen = set()
seed_process(2627)
for path in inputs.rglob("split.csv"):
    checkpoint = path.parent / "runs/e03_convnext_full/best.pt"
    if not checkpoint.is_file():
        continue
    split = pd.read_csv(path)
    pd.testing.assert_frame_equal(split[["id", "label", "group"]], plan[["id", "label", "group"]])
    mask = split.split.eq("validation")
    folds = plan.loc[mask, "fold"].unique()
    assert len(folds) == 1 and np.array_equal(mask, plan.fold.eq(folds[0])) and folds[0] not in seen
    fold = int(folds[0])
    seen.add(fold)
    model, cfg = load_checkpoint(checkpoint, torch.device("cuda"))
    held = pixels[mask.to_numpy()]
    for name, size in VIEWS_TO_TEST:
        view_images = held
        if name == "stretch":
            view_images = lut[held]
        elif name == "denoise":
            from PIL import ImageFilter
            view_images = np.empty_like(held)
            for i, rgb in enumerate(held):
                image = Image.fromarray(rgb)
                filtered = image.filter(ImageFilter.MedianFilter(size=3))
                view_images[i] = np.asarray(Image.blend(image, filtered, 0.5))
        dataset = GalaxyDataset(rows.id[mask], size, images=view_images,
                                labels=rows.label[mask].to_numpy())
        loader = make_loader(dataset, cfg.batch_size, torch.device("cuda"), 4, cfg.seed)
        p, y, ids, _ = predict(model, loader, torch.device("cuda"), DIHEDRAL8)
        assert ids == rows.id[mask].tolist() and np.array_equal(y, rows.label[mask])
        probabilities[name][mask] = p
        del loader, dataset
    print(f"Completed held-out fold {fold}", flush=True)
assert seen == set(range(5))
for name, p in probabilities.items():
    assert np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1, atol=1e-5)
    table = plan[["id", "label", "fold"]].copy()
    table[[f"p{i}" for i in CLASSES]] = p
    table.to_csv(out / f"{name}.csv", index=False)
    print(name, weighted_macro(rows.label, p))
'''
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--denoise", action="store_true")
    denoise = parser.parse_args().denoise
    variants = [("original", 224), ("stretch", 224), ("large", 320)]
    description = "Compare fixed asinh brightness mapping and a 320-pixel resize against original 224-pixel inputs."
    title = "AN2DL Morphology View Study"
    if denoise:
        variants = [("denoise", 224)]
        slug = "an2dl-morphology-denoise"
        title = "AN2DL Morphology Denoise"
        notebook = ROOT / "notebooks/morphology_denoise.ipynb"
        description = "Test fixed 3-by-3 median filtering blended equally with the original RGB pixels."
    write_notebook(notebook, [cell("# Galaxy morphology preprocessing study\n\n" + description +
        " All evaluations use the archived held-out checkpoints and eight dihedral views.", "markdown"),
        *common_cells(), cell(f"PLAN_SHA = {plan_sha!r}\nVIEWS_TO_TEST = {variants!r}\n" + code)])
    sources = [f"{OWNER}/{TRAIN_SLUG}"] + [f"{OWNER}/an2dl-recipe-e03-f{i}" for i in range(1,5)]
    stage(Path('/tmp') / slug, notebook, slug, title, [DATASET], sources)
