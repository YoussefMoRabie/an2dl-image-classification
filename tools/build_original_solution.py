"""Build the original ensemble as one reproducible Kaggle notebook."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

from build_notebooks import DATASET, OWNER, ROOT, TRAIN_SLUG, WEIGHTS, cell, export_cell, stage, write_notebook


TITLE = "AN2DL Original Ensemble End to End"
SLUG = "an2dl-original-ensemble-end-to-end"
NOTEBOOK = ROOT / "notebooks/AN2DL_Original_Ensemble.ipynb"


def build(folder):
    source = (ROOT / "src/an2dl.py").read_text()
    sections = [part.split("\n", 1)[1] for part in source.split("# %% ")[1:]]
    functions = {node.name: ast.get_source_segment(sections[-1], node)
                 for node in ast.parse(sections[-1]).body if isinstance(node, ast.FunctionDef)}
    archive = ROOT / "artifacts/gpu-training/experiment"
    split_sha = hashlib.sha256((archive / "split.csv").read_bytes()).hexdigest()
    final = ROOT / "artifacts/final"
    baseline = json.loads((final / "submission_validation.json").read_text())
    checkpoints = json.loads((final / "checkpoints/manifest.json").read_text())
    checkpoint_hashes = {p["name"]: p["sha256"] for p in checkpoints["checkpoints"]}
    members = baseline["selection"]["members"]
    configs = [json.loads((archive / f"runs/{name}/config.json").read_text()) for name, _ in members]

    write_notebook(NOTEBOOK, [
        cell("""# AN2DL 2026–2027 | Original ensemble

**Ministry of Overfitting** · Ten galaxy morphology classes · Support-weighted F1

This notebook covers dataset integrity and EDA, the exact grouped validation split, preprocessing, transfer learning, error analysis, and submission generation. The original ensemble gives equal weight to **ConvNeXt-Tiny (E03, identity)** and **EfficientNet-B2 (E02, four rotations)**. It scored **0.83035 weighted F1** on the 866-image development fold. Checkpoint and ensemble choices used that fold, so the score can be optimistic.

The default run loads the original checkpoints and verifies that inference reproduces the staged CSV byte for byte. Set `RETRAIN = True` to fit both models from the mounted official TorchVision ImageNet-1K weights using the original recipes. Run on a Kaggle Tesla T4. The competition files, official weights, and archived experiment are attached as private Kaggle inputs.
""", "markdown"),
        cell("## 1. Setup and attached data", "markdown"),
        cell(sections[0]),
        cell(sections[1]),
        cell(f'''
from tempfile import TemporaryDirectory
from IPython.display import FileLink, display

RETRAIN = False
INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")
OUTPUT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda")
WORKERS = 4
MEMBERS = {members!r}
RECIPES = {{saved["name"]: Config(**saved) for saved in {configs!r}}}
SPLIT_SHA256 = {split_sha!r}
CHECKPOINT_SHA256 = {checkpoint_hashes!r}
SUBMISSION_SHA256 = {baseline['sha256']!r}
REFERENCE_WEIGHTED_F1 = {baseline['selection']['weighted_f1']!r}

if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
    raise RuntimeError("Select a Kaggle Tesla T4 accelerator for the original solution.")

data_root = find_data_root(INPUT)
train, sample = read_metadata(data_root, include_test=True)
if (len(train), len(sample)) != (4328, 14736):
    raise ValueError("Competition metadata has unexpected row counts.")

archives = [p.parent for p in sorted(INPUT.rglob("split.csv"))
            if hashlib.sha256(p.read_bytes()).hexdigest() == SPLIT_SHA256
            and all((p.parent / "runs" / name / "best.pt").is_file() for name in RECIPES)]
if len(archives) != 1:
    raise FileNotFoundError("Attach one copy of the original AN2DL Weighted F1 Training notebook output.")
archive = archives[0]
inference_cudnn_deterministic = torch.backends.cudnn.deterministic
print(f"GPU: {{torch.cuda.get_device_name(0)}} | Torch {{torch.__version__}} | TorchVision {{torchvision.__version__}}")
print(f"Competition data: {{data_root}}\\nArchived experiment: {{archive}}")
'''),
        cell("""## 2. Data integrity and cleaning

Check the metadata schema, unique IDs, missing values, allowed labels, image files, and decoded RGB dimensions. Convert images to RGB while decoding. Exact decoded-pixel hashes keep duplicates in the same partition if present. The original fit retained every labeled row. Test inputs receive a filename check here and are decoded only in the final inference stage.
""", "markdown"),
        cell('''
integrity = []
for folder, frame in (("train", train), ("test", sample)):
    expected = set(frame.id + ".png")
    present = {path.name for path in (data_root / folder).glob("*.png") if path.is_file()}
    missing = sorted(expected - present)
    if missing:
        raise FileNotFoundError(f"{folder} is missing {len(missing)} required images, including {missing[:3]}")
    integrity.append({"partition": folder, "metadata_rows": len(frame), "required_pngs_found": len(expected)})
display(pd.DataFrame(integrity))

pixels, groups = load_training_images(data_root, train)
duplicate_rows = pd.Series(groups).duplicated().sum()
print(f"Decoded {len(pixels):,} RGB images at {pixels.shape[1]} × {pixels.shape[2]}.")
print(f"Additional exact duplicate training images: {duplicate_rows:,}.")
display(train.head())
'''),
        cell("## 3. Explore labeled images", "markdown"),
        cell('''
counts = train.label.value_counts().sort_index().rename("images")
display(counts.to_frame().assign(percent=lambda table: 100 * table.images / len(train)).round(2))
sample_idx = np.random.default_rng(2627).choice(len(train), size=1000, replace=False)
brightness = np.array([pixels[i].mean() / 255 for i in sample_idx])

fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
bars = axes[0].bar(counts.index, counts.values, color="steelblue")
axes[0].bar_label(bars, fontsize=8, padding=3)
axes[0].set(xlabel="Class", ylabel="Labeled images", title="Class distribution", xticks=CLASSES,
            ylim=(0, counts.max() * 1.15))
axes[1].hist(brightness, bins=25, color="steelblue")
axes[1].set(xlabel="Mean pixel intensity (0–1)", ylabel="Images", title="Brightness of 1,000 training images")
plt.show()

fig, axes = plt.subplots(4, 5, figsize=(11, 8), layout="constrained")
for label, pair in enumerate(axes.reshape(10, 2)):
    examples = train.index[train.label.eq(label)].to_series().sample(2, random_state=2627 + label)
    for ax, index in zip(pair, examples):
        ax.imshow(pixels[index])
        ax.set_title(f"Class {label} · {train.id.iloc[index]}", fontsize=8)
        ax.axis("off")
fig.suptitle("Two labeled images per class")
plt.show()
'''),
        cell("""## 4. Grouped split and preprocessing

The archived stratified group split assigns 3,462 images to fitting and 866 to validation. Verify its checksum, image IDs, labels, pixel hashes, and group separation before fitting or evaluating. Both models resize to 224 × 224 and use the fixed ImageNet channel means and standard deviations. Fit-time transformations include orthogonal rotations, horizontal flips, gamma and color changes, and occasional blur. Validation and test share the deterministic resize and normalization. Inference views are applied separately.
""", "markdown"),
        cell('''
split = pd.read_csv(archive / "split.csv", dtype={"id": str, "group": str})
expected_rows = train.assign(group=groups)[["id", "label", "group"]]
pd.testing.assert_frame_equal(split[["id", "label", "group"]], expected_rows)
if set(split.split) != {"train", "validation"} or split.groupby("group").split.nunique().max() != 1:
    raise ValueError("Invalid grouped fit and validation assignment.")
fit = np.flatnonzero(split.split.eq("train"))
held = np.flatnonzero(split.split.eq("validation"))
if (len(fit), len(held)) != (3462, 866):
    raise ValueError("Unexpected fold sizes.")
display(pd.crosstab(split.label, split.split))
split.to_csv(OUTPUT / "grouped_split.csv", index=False)

seed_process(2627)
example = fit[:1]
fig, axes = plt.subplots(1, 4, figsize=(10, 3), layout="constrained")
axes[0].imshow(pixels[example[0]])
axes[0].set_title("Original RGB")
for ax, augment in zip(axes[1:], (False, True, True)):
    dataset = GalaxyDataset(train.id.iloc[example], 224, images=pixels[example], augment=augment)
    x, _, _ = dataset[0]
    rgb = x.permute(1, 2, 0).numpy() * np.array(STD) + np.array(MEAN)
    ax.imshow(rgb.clip(0, 1))
    ax.set_title("Fit augmentation" if augment else "Validation preprocessing")
for ax in axes:
    ax.axis("off")
plt.show()
'''),
        cell("""## 5. Transfer learning and checkpoint selection

Each model replaces its classifier with a ten-class head. AdamW uses a larger learning rate for the head than for the backbone, cosine decay after the head warmup, and cross-entropy with 0.05 label smoothing. The best checkpoint is selected by identity-view weighted F1 on the held-out fold. The learning curves show the saved training history from the selected mode.
""", "markdown"),
        cell(sections[2]),
        cell('''
if RETRAIN:
    experiment = OUTPUT / "trained_models"
else:
    scratch = TemporaryDirectory()
    experiment = Path(scratch.name)
(experiment / "runs").mkdir(parents=True, exist_ok=True)

for name, cfg in RECIPES.items():
    destination = experiment / "runs" / name
    if RETRAIN:
        train_one(cfg, train.iloc[fit], pixels[fit], train.iloc[held], pixels[held],
                  destination, DEVICE, WORKERS, INPUT)
    else:
        saved = archive / "runs" / name
        with (saved / "best.pt").open("rb") as fp:
            digest = hashlib.file_digest(fp, "sha256").hexdigest()
        if digest != CHECKPOINT_SHA256[name] or Config(**json.loads((saved / "config.json").read_text())) != cfg:
            raise ValueError(f"Archived checkpoint or recipe mismatch for {name}.")
        destination.symlink_to(saved, target_is_directory=True)

rows = []
fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
for name, cfg in RECIPES.items():
    run = experiment / "runs" / name
    history = pd.read_csv(run / "history.csv")
    history.to_csv(OUTPUT / f"{name}_history.csv", index=False)
    training = json.loads((run / "summary.json").read_text())
    ax.plot(history.epoch, history.weighted_f1, marker="o", markersize=3, label=cfg.backbone)
    ax.axvline(training["best_epoch"], linestyle=":", color=ax.lines[-1].get_color(), alpha=0.65)
    rows.append({"model": cfg.backbone, "input_pixels": cfg.image_size, "batch_size": cfg.batch_size,
                 "frozen_epochs": cfg.frozen_epochs, "best_epoch": training["best_epoch"],
                 "epochs_run": training["epochs_run"], "training_seconds": training["training_seconds"]})
ax.set(xlabel="Epoch", ylabel="Identity weighted F1", title="Validation learning curves")
ax.legend()
plt.show()
display(pd.DataFrame(rows))
'''),
        cell("""## 6. Validation and error analysis

Evaluate both checkpoints on the exact development IDs. The original ensemble averages ConvNeXt-Tiny's identity probabilities with EfficientNet-B2's probabilities averaged over rotations of 0°, 90°, 180°, and 270°. Report weighted and macro F1, per-class support and F1, a confusion matrix, and a class-stratified bootstrap interval. The interval describes resampling of this development fold and does not account for model selection.
""", "markdown"),
        cell('''
validation = train.iloc[held].reset_index(drop=True)
y = validation.label.to_numpy()
scores, member_probabilities = [], []
for name, view in MEMBERS:
    model, cfg = load_checkpoint(experiment / "runs" / name / "best.pt", DEVICE)
    if cfg != RECIPES[name]:
        raise ValueError(f"Checkpoint config mismatch for {name}.")
    dataset = GalaxyDataset(validation.id, cfg.image_size, images=pixels[held], labels=y)
    loader = make_loader(dataset, cfg.batch_size, DEVICE, WORKERS, cfg.seed)
    rotated, targets, ids, plain = predict(model, loader, DEVICE, FOUR_VIEWS, return_identity=True)
    if ids != validation.id.tolist() or not np.array_equal(targets, y):
        raise ValueError(f"Validation rows are misaligned for {name}.")
    if not (np.isfinite(plain).all() and np.isfinite(rotated).all()):
        raise ValueError(f"Invalid probabilities for {name}.")
    scores.extend({"model": cfg.backbone, "view": mode, **weighted_macro(y, prob)}
                  for mode, prob in (("identity", plain), ("rotate4", rotated)))
    member_probabilities.append(plain if view == "identity" else rotated)
    del model, loader, dataset
    torch.cuda.empty_cache()

blend = np.mean(member_probabilities, axis=0)
pred = blend.argmax(axis=1)
ensemble = weighted_macro(y, blend)
if not RETRAIN and not np.isclose(ensemble["weighted_f1"], REFERENCE_WEIGHTED_F1, atol=1e-12, rtol=0):
    raise ValueError("Archived checkpoint validation did not reproduce the original weighted F1.")
scores.append({"model": "equal-weight ensemble", "view": "ConvNeXt identity + EfficientNet rotate4", **ensemble})
score_table = pd.DataFrame(scores)
display(score_table)
score_table.to_csv(OUTPUT / "validation_metrics.csv", index=False)
dump_json(experiment / "selection.json", {"winner": {"members": MEMBERS, **ensemble}})
validation.assign(prediction=pred, **{f"p{i}": blend[:, i] for i in CLASSES}).to_csv(
    OUTPUT / "validation_predictions.csv", index=False)

rng = np.random.default_rng(2627)
by_class = [np.flatnonzero(y == label) for label in CLASSES]
bootstrap = []
for _ in range(2000):
    draw = np.concatenate([rng.choice(idx, size=len(idx), replace=True) for idx in by_class])
    bootstrap.append(f1_score(y[draw], pred[draw], average="weighted", zero_division=0))
ci = np.quantile(bootstrap, [0.025, 0.975])
print(f"Weighted F1 {ensemble['weighted_f1']:.5f} | 95% bootstrap interval [{ci[0]:.5f}, {ci[1]:.5f}]")
dump_json(OUTPUT / "validation_bootstrap.json", {"weighted_f1_ci95": ci.tolist(), "draws": 2000, "seed": 2627})

matrix = confusion_matrix(y, pred, labels=CLASSES)
per_class = pd.DataFrame({"class": CLASSES, "support": matrix.sum(1),
                          "f1": f1_score(y, pred, labels=CLASSES, average=None, zero_division=0)})
display(per_class)
per_class.to_csv(OUTPUT / "validation_per_class.csv", index=False)
pd.DataFrame(matrix, index=CLASSES, columns=CLASSES).to_csv(OUTPUT / "validation_confusion.csv")
fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
heat = ax.imshow(matrix / matrix.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
ax.set(xlabel="Predicted class", ylabel="True class", title="Development fold confusion matrix",
       xticks=CLASSES, yticks=CLASSES)
fig.colorbar(heat, ax=ax, label="Fraction of true class")
plt.show()
del pixels, groups
gc.collect()
'''),
        cell("""## 7. Test inference and Kaggle submission

Run the fixed ensemble on the test images and export `submission.csv` in the sample submission's exact ID order. Validate the header, row count, uniqueness, and label range. In the archived-checkpoint mode, verify the complete CSV against the original SHA-256 digest.
""", "markdown"),
        cell("\n\n\n".join(functions[name] for name in ("validate_submission", "run_inference"))),
        cell('''
torch.backends.cudnn.deterministic = inference_cudnn_deterministic
submission = run_inference(data_root, experiment, OUTPUT, device=DEVICE, workers=WORKERS,
                           cache_test=True, include_label_counts=False)
verification = json.loads((OUTPUT / "submission_validation.json").read_text())
if not RETRAIN:
    if verification["sha256"] != SUBMISSION_SHA256:
        raise ValueError(f"CSV differs from the original checksum: {verification['sha256']}")
    print("Reproduced the original submission byte for byte.")
    scratch.cleanup()
display(pd.DataFrame([{"rows": verification["rows"], "sha256": verification["sha256"],
                       "mode": "retrained" if RETRAIN else "verified original checkpoints"}]))
display(FileLink(submission.name), FileLink("submission_validation.json"))
'''),
        export_cell("OUTPUT", "AN2DL_Original_Ensemble.executed.ipynb"),
    ])
    if folder is not None:
        stage(folder, NOTEBOOK, SLUG, TITLE, [DATASET, WEIGHTS], [f"{OWNER}/{TRAIN_SLUG}"])
    return NOTEBOOK


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, help="also stage a private Kaggle CLI upload")
    print(build(parser.parse_args().stage))
