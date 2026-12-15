"""Update the official three-page report using measured recipe and OOF output only."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from followup import ROOT, STUDY, VIEWS, run_meta

REPORT = ROOT / "report"
DISPLAY_NAMES = {
    "e03": "E03 control",
    "e10": "E10 continuous rotation",
    "e11-192": "E11 center crop 192 px",
    "e11-176": "E11 center crop 176 px",
    "e12": "E12 rotation and crop",
    "e13-ema": "E13 EMA",
    "e13-llrd": "E13 EMA and layer-wise decay",
    "e14": "E14 ConvNeXt-Small",
}


def results(rows):
    return "\n".join([r"\begin{results}", *[f"{name} & {score} & -- " + r"\\" for name, score in rows],
                      r"\end{results}"])


def fmt(ci):
    return f"[{ci[0]:.4f}, {ci[1]:.4f}]"


def plot_oof(result):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    figures = REPORT / "figures"
    figures.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.2, 2.7), layout="constrained")
    for fold, job in enumerate(result["fold_jobs"]):
        cfg, folder, _ = run_meta(job)
        frame = pd.read_csv(folder / "runs" / cfg.name / "history.csv")
        ax.plot(frame.epoch, frame.weighted_f1, marker=".", lw=1.3, label=f"Fold {fold}")
    ax.set(xlabel="Epoch", ylabel="Weighted F1", title="Validation curves for the final recipe")
    ax.legend(ncol=5, fontsize=8)
    fig.savefig(figures / "learning_curves.png", dpi=180)
    plt.close(fig)

    picked = result["selected_view"]
    counts = pd.read_csv(STUDY / f"oof/confusion_{picked}.csv", index_col=0).to_numpy()
    value = counts / counts.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.2, 3.8), layout="constrained")
    c = ax.imshow(value, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(c, ax=ax, label="Fraction of true class")
    ax.set(xlabel="Predicted class", ylabel="True class", title="Five-fold OOF confusion",
           xticks=range(10), yticks=range(10))
    fig.savefig(figures / "confusion_matrix.png", dpi=180)
    plt.close(fig)


def main():
    result = json.loads((STUDY / "oof/summary.json").read_text())
    decisions = {}
    for p in sorted((STUDY / "decisions").glob("*.json")):
        d = json.loads(p.read_text())
        key = d["candidate"]
        decisions.setdefault(key, []).append(d)
    anchor = [
        r"\subsection{Control and promotion}",
        r"E03 uses ConvNeXt-Tiny~\cite{liu2022convnext}. Its original equal-weight ensemble "
        "with EfficientNet-B2 scored 0.8303 on fold 0. That is a single-fold historical "
        "reference. For each recipe, the evaluation keeps the original E03 split and reports "
        "identity inference followed by D4 (four rotations and their reflections). A recipe advances "
        "on a gain of at least 0.005 with a nonnegative lower bound in a paired stratified "
        "bootstrap of 2,000 draws. Each model uses its better view for the promotion check.",
        results([("E03 control (identity / D4)", "0.8199 / 0.8191"),
                 ("Historical E03 + E02 ensemble", "0.8303")]),
    ]
    groups = [
        ("E10--E12 Geometry", ("e10", "e11-192", "e11-176", "e12"),
         "E10 samples arbitrary rotation angles with reflected padding. E11 compares two centered crops. "
         "E12 combines the transforms only when each clears the promotion rule on its own."),
        ("E13 Weight averaging and stage learning rates", ("e13-ema", "e13-llrd"),
         "The EMA uses decay 0.998 on each successful optimizer step. Layer-wise learning rate decay "
         "multiplies each earlier backbone stage by 0.75 relative to the next. The classifier retains its larger learning rate."),
        ("E14 Backbone capacity", ("e14",),
         "ConvNeXt-Small changes the backbone and retains the selected training recipe. "
         "Both ConvNeXt checkpoints are official TorchVision ImageNet-1K weights."),
    ]
    for title, jobs, description in groups:
        anchor += [r"\subsection{" + title + "}", description]
        rows = []
        notes = []
        for k in jobs:
            if k not in decisions:
                notes.append(("E12 was skipped under the independence gate." if k == "e12" else
                              f"{DISPLAY_NAMES[k]} did not produce a valid completed result."))
                continue
            d = decisions[k][0]
            a, b = (d["scores"][v]["weighted_f1"] for v in VIEWS)
            rows.append((DISPLAY_NAMES[k], f"{a:.4f} / {b:.4f}"))
            for d in decisions[k]:
                gain = d["gain"]
                notes.append(f"{DISPLAY_NAMES[k]} vs. {DISPLAY_NAMES[d['control']]} "
                             f"{gain:+.4f}, 95\\% CI {fmt(d['ci'])}, {d['status']}.")
        if rows:
            anchor.append(results(rows))
        anchor.append("\n".join([r"\begin{samepage}", " ".join(notes) + r"\par", r"\end{samepage}"]))
    shown = {"identity": "identity", "dihedral8": "D4"}
    pick = result["selected_view"]
    pick_stats = result["views"][pick]
    per_class = pd.read_csv(STUDY / f"oof/per_class_{pick}.csv")
    lowest = per_class.loc[per_class.f1.idxmin()]
    confusion = pd.read_csv(STUDY / f"oof/confusion_{pick}.csv", index_col=0).to_numpy()
    miss = confusion.copy()
    np.fill_diagonal(miss, 0)
    row, col = np.unravel_index(miss.argmax(), miss.shape)
    anchor += [
        r"\subsection{Grouped five-fold OOF}",
        f"The locked recipe is {DISPLAY_NAMES[result['fold_jobs'][0]]}. Each of the 4,328 labels "
        "is scored by a model trained on the other four folds. The fold 0 checkpoint is reused "
        "from its verified recipe run. Early stopping uses identity "
        "weighted F1 on each held-out fold. The test prediction averages the five model probability "
        "vectors with equal weights, using the view selected on OOF.",
        results([(f"OOF {shown[v]} (weighted / macro)",
                  f"{result['views'][v]['weighted_f1']:.4f} / {result['views'][v]['macro_f1']:.4f}")
                 for v in VIEWS]),
        f"The selected {shown[pick]} weighted F1 is {pick_stats['weighted_f1']:.4f}, "
        f"with a class-stratified bootstrap 95\\% interval {fmt(pick_stats['weighted_ci'])}. "
        f"Class {int(lowest.label)} has the lowest F1 ({lowest.f1:.3f}). The largest "
        f"confusion is class {row} predicted as {col} ({int(miss[row,col])} images).",
        r"\paragraph{Limitations.} Spiral morphology labels can be ambiguous, and a brightness "
        "shift could affect test transfer. Fold 0 informed recipe selection, held-out folds informed "
        "early stopping, and the full OOF result informed the view choice. The interval conditions "
        "on these predictions and does not account for this selection.",
    ]
    (REPORT / "experiment_results.tex").write_text("\n\n".join(anchor) + "\n")
    plot_oof(result)
    print("Updated official report results and figures from measured outputs.")


if __name__ == "__main__":
    main()
