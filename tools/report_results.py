"""Populate official report tables and figures from a completed Kaggle experiment."""
import argparse
import csv
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {
    "e00_effnet_cached": ("E00", "Frozen EfficientNet-B2, cached features",
                          r"We extract pooled EfficientNet-B2 features~\cite{tan2019efficientnet} once at 160 pixels and fit a linear classifier. This provides a CPU reference while preserving the same held-out fold."),
    "e01_effnet_frozen": ("E01", "Frozen EfficientNet-B2",
                          r"We train a ten-class head on TorchVision's ImageNet-1K EfficientNet-B2~\cite{tan2019efficientnet}. Freezing the backbone isolates the value of its fixed representation."),
    "e02_effnet_full": ("E02", "Full EfficientNet-B2 fine-tuning",
                        "We start from the same pretrained backbone and unfreeze it after two head-only epochs. This lets the spatial features adapt to galaxy morphology and the competition's image artifacts."),
    "e03_convnext_full": ("E03", "Full ConvNeXt-Tiny fine-tuning",
                          r"We fine-tune TorchVision's ImageNet-1K ConvNeXt-Tiny~\cite{liu2022convnext} after one head-only epoch. Its convolutional stages offer a second way to learn morphology from the same data and a candidate for probability averaging."),
    "e04_effnet_partial": ("E04", "EfficientNet-B2 with partial fine-tuning",
                            "After a one-epoch warmup, we unfreeze the last three feature stages and retain pretrained weights and normalization statistics in the earlier stages."),
    "e05_effnet_augmented": ("E05", "Augmented features and a nonlinear head",
                             "The frozen EfficientNet-B2 sees each fit image in its standard form and with a sampled orientation and photometric transform. A 256-unit head with layer normalization, GELU and dropout can combine the pooled features nonlinearly. The augmentation and head change are measured jointly."),
    "e06_convnext_cached": ("E06", "Frozen ConvNeXt-Tiny",
                             r"We use cached 160-pixel features from an ImageNet-1K ConvNeXt-Tiny~\cite{liu2022convnext} with a linear classifier, providing a second backbone for comparison and possible ensembling."),
    "e07_effnet_photometric": ("E07", "Stronger photometric augmentation",
                               "The darker test images motivated wider brightness, contrast and gamma ranges. We retain the E02 architecture, optimizer, schedule and split to isolate this change."),
}
VIEWS = {"identity": "identity", "rotate4": "four rotations"}
RUN_ORDER = ("e00_effnet_cached", "e05_effnet_augmented", "e06_convnext_cached",
             "e01_effnet_frozen", "e02_effnet_full", "e03_convnext_full",
             "e04_effnet_partial", "e07_effnet_photometric")


def load(path):
    return json.loads(path.read_text())


def table(rows):
    return "\n".join([r"\begin{results}", *[f"    {name} & {score:.4f} & -- " + r"\\" for name, score in rows],
                      r"\end{results}"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--reference", type=Path, help="Optional completed CPU reference")
    args = parser.parse_args()
    audit = load(args.experiment / "dataset_audit.json")
    results = load(args.experiment / "experiment_summary.json")
    if args.reference:
        reference_audit = load(args.reference / "dataset_audit.json")
        if reference_audit["fold"] != audit["fold"] or (args.reference / "split.csv").read_bytes() != (args.experiment / "split.csv").read_bytes():
            raise ValueError("The CPU reference does not use the same sample assignments")
        results = load(args.reference / "experiment_summary.json") + results
    results.sort(key=lambda row: RUN_ORDER.index(row["name"]))
    selection = load(args.experiment / "selection.json")
    winner = selection["winner"]
    sections = [
        f"The fold contains {audit['fit_rows']:,} fit and {audit['validation_rows']:,} validation images. "
        f"The audit found {audit['duplicate_rows_beyond_first']} exact duplicate rows beyond first occurrences "
        f"and {audit['conflicting_label_groups']} groups with conflicting labels. "
        "We report one held-out run per variant. Public leaderboard scores are unavailable."
    ]
    if all(run["name"] in {"e00_effnet_cached", "e05_effnet_augmented", "e06_convnext_cached"} for run in results):
        sections.append("The completed experiments use frozen backbones on Kaggle CPU. GPU fine-tuning was prepared separately.")
    for run in results:
        name = run["name"]
        exp, title, reason = VARIANTS[name]
        sections.append(
            r"\subsection{" + f"{exp}: {title}" + "}\n" + reason + "\n"
            + f"The best identity checkpoint was epoch {run['best_epoch']} of {run['epochs_run']}.\n"
            + table([(VIEWS[v], run[v]["weighted_f1"]) for v in VIEWS])
        )
    ensemble = [item for item in selection["candidates"] if len(item["members"]) > 1]
    if ensemble:
        sections.append(r"\subsection{Probability averaging}" + "\n"
                        "We average the best validated configuration of each backbone with equal weights. "
                        "The ensemble must improve weighted F1 by at least 0.002 over the best single model.\n"
                        + table([("Equal-weight ensemble", item["weighted_f1"]) for item in ensemble]))
    by_variant = {entry["name"]: entry for entry in results}
    if "e02_effnet_full" in by_variant and "e07_effnet_photometric" in by_variant:
        regular = by_variant["e02_effnet_full"]["rotate4"]["weighted_f1"]
        stronger = by_variant["e07_effnet_photometric"]["rotate4"]["weighted_f1"]
        sections.append(
            f"Under four-rotation inference, stronger photometric augmentation changed EfficientNet-B2 "
            f"weighted F1 by {stronger - regular:+.4f} on the development fold."
        )
    chosen = " + ".join(f"{VARIANTS[name][0]} ({VIEWS[view]})" for name, view in winner["members"])
    with (args.experiment / "per_class.csv").open(newline="") as fp:
        classes = list(csv.DictReader(fp))
    weakest = min(classes, key=lambda row: float(row["f1"]))
    with (args.experiment / "confusion_matrix.csv").open(newline="") as fp:
        raw = list(csv.reader(fp))[1:]
    pairs = [(int(count), i, j) for i, row in enumerate(raw) for j, count in enumerate(row[1:]) if i != j]
    count, true, pred = max(pairs)
    bootstrap_path = args.experiment / "selection_bootstrap.json"
    if bootstrap_path.is_file():
        bootstrap = load(bootstrap_path)
        low, high = bootstrap["weighted_f1_interval"]
        uncertainty = f"The stratified bootstrap interval on this fold is {low:.3f} to {high:.3f}. "
    else:
        uncertainty = ""
    sections.append(
        r"\paragraph{Selection and limitations.} "
        f"We select {chosen}, with validation weighted F1 {winner['weighted_f1']:.4f} "
        f"and macro F1 {winner['macro_f1']:.4f}. Class {weakest['label']} has the lowest F1 "
        f"({float(weakest['f1']):.2f}, support {weakest['support']}). "
        + (f"The most frequent off-diagonal error is class {true} predicted as {pred} ({count} images). " if count else "")
        + uncertainty
        + "Model and inference choices share the same development fold, so the winning offline score may be optimistic. "
        "Exact hashes cannot detect transformed near-duplicates. The brightness shift and unavailable test labels leave test generalization uncertain."
    )
    report = ROOT / "report"
    (report / "experiment_results.tex").write_text("\n\n".join(sections) + "\n")
    figures = report / "figures"
    figures.mkdir(exist_ok=True)
    for name in ("learning_curves.png", "confusion_matrix.png"):
        shutil.copyfile(args.experiment / name, figures / name)
    print(f"Report results populated from {args.experiment}. Selected {chosen}.")


if __name__ == "__main__":
    main()
