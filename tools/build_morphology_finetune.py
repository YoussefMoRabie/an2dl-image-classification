"""Fine-tune the archived fold-0 model for faint structure at higher resolution."""
from pathlib import Path
from build_notebooks import ROOT, DATASET, OWNER, TRAIN_SLUG, cell, common_cells, stage, write_notebook

slug = "an2dl-morphology-finetune"
notebook = ROOT / "notebooks/morphology_finetune.ipynb"
code = '''

if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
    raise RuntimeError("Kaggle Tesla T4 required")
inputs = Path("/kaggle/input")
out = Path("/kaggle/working")
archive_file = next(p for p in inputs.rglob("split.csv")
                    if hashlib.sha256(p.read_bytes()).hexdigest() == "c6f82f1664ccf693faac4c429228d3bdad68a3a149277e6f2f1db5f13dd92535")
archive = archive_file.parent
split = pd.read_csv(archive_file)
root = find_data_root(inputs)
rows = read_metadata(root)
images, groups = load_training_images(root, rows)
pd.testing.assert_frame_equal(rows.assign(group=groups), split[["id", "label", "group"]])
fit, held = grouped_split(rows.label.to_numpy(), groups)
assert np.array_equal(fit, np.flatnonzero(split.split.eq("train")))
assert np.array_equal(held, np.flatnonzero(split.split.eq("validation")))
start = archive / "runs/e03_convnext_full/best.pt"
with start.open("rb") as fp:
    assert hashlib.file_digest(fp, "sha256").hexdigest() == "33756836bcd50eab8379eac1e260be30e88425a9708f6cddf59b0b6ab886dbc6"
levels = np.arange(256) / 255
lut = np.rint(255 * np.arcsinh(3 * levels) / np.arcsinh(3)).astype(np.uint8)
cfg = replace(BENCHMARK[2], name="e15_morphology", pretrained=False, epochs=6, frozen_epochs=0,
              batch_size=16, image_size=320, backbone_lr=0.000025, head_lr=0.0001)
run = out / "runs" / cfg.name
summary = train_one(cfg, rows.iloc[fit], lut[images[fit]], rows.iloc[held], lut[images[held]],
                    run, torch.device("cuda"), 4, inputs, start, report_dihedral=True)
val = rows.iloc[held].reset_index(drop=True)
other = pd.read_csv(archive / "runs/e02_effnet_full/validation_rotate4.csv")
ours = pd.read_csv(run / "validation_dihedral8.csv")
for table in [ours, other]:
    pd.testing.assert_frame_equal(val, table[["id", "label"]])
cols = [f"p{i}" for i in CLASSES]
p = (ours[cols].to_numpy() + other[cols].to_numpy()) / 2
val[cols] = p
val.to_csv(out / "ensemble_validation.csv", index=False)
print(weighted_macro(val.label, p), flush=True)
dump_json(out / "preprocessing.json", {"mapping":"asinh", "strength":3,"resize":320, "applies_to":"e15_morphology"})
'''
if __name__ == "__main__":
    write_notebook(notebook, [cell("# Fine-tuning for faint galaxy structure\n\nContinue E03 on its original fit rows using a fixed intensity stretch and a 320-pixel resize. Score the fixed equal-weight pair with the original EfficientNet on the 866-image development fold.", "markdown"), *common_cells(), cell(code)])
    stage(Path("/tmp") / slug, notebook, slug, "AN2DL Morphology Finetune", [DATASET], [f"{OWNER}/{TRAIN_SLUG}"])
