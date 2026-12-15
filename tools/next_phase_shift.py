"""CPU image-shift measurements from the competition ZIP and cleaned metadata."""

import argparse
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/next-phase"
METRICS = ("hue_angle", "laplacian_variance", "border_median", "border_std")
BORDER = np.ones((256, 256), dtype=bool)
BORDER[12:-12, 12:-12] = False
IQ = np.array([[.595716, -.274453, -.321263], [.211456, -.522591, .311135]])


def image_statistics(rgb):
    rgb = np.asarray(rgb, dtype=np.float32) / 255
    y = .299 * rgb[:, :, 0] + .587 * rgb[:, :, 1] + .114 * rgb[:, :, 2]
    bright = y > np.median(y) + .05
    count = int(bright.sum())
    angle = np.nan
    if count >= 20:
        i, q = IQ @ rgb[bright].mean(axis=0)
        angle = float(np.degrees(np.arctan2(q, i)))
    laplacian = y[:-2, 1:-1] + y[2:, 1:-1] + y[1:-1, :-2] + y[1:-1, 2:] - 4 * y[1:-1, 1:-1]
    border = y[BORDER]
    return angle, float(laplacian.var()), float(np.median(border)), float(border.std()), count


def read_stats(archive, partition, ids):
    files = {Path(name).stem: name for name in archive.namelist()
             if Path(name).parent.name == partition and name.endswith(".png")}
    assert len(files) == len(ids) and set(files) == set(ids)

    def measure(ident):
        with Image.open(io.BytesIO(archive.read(files[ident]))) as image:
            rgb = np.asarray(image.convert("RGB"))
            assert rgb.shape == (256, 256, 3)
            return image_statistics(rgb)

    with ThreadPoolExecutor(max_workers=5) as pool:
        stats = list(pool.map(measure, ids))
    return pd.DataFrame(stats, columns=[*METRICS, "bright_pixels"]).assign(id=list(ids))


def angle_coordinates(train, test):
    radians = np.deg2rad(train.dropna())
    center = float(np.degrees(np.angle(np.mean(np.exp(1j * radians)))))
    return (train - center + 180) % 360 - 180, (test - center + 180) % 360 - 180, center


def summarize(series):
    values = series.dropna()
    return dict(rows=len(values), skipped=int(series.isna().sum()),
                percentiles=dict(zip(("p01", "p10", "p50", "p90", "p99"),
                                     map(float, values.quantile([.01, .10, .50, .90, .99])))))


def save_hue_plot(train, test, center, path):
    figure, axes = plt.subplots(3, 4, figsize=(15, 9), sharex=True)
    panels = [("All train", train), *((f"Class {label}", train.loc[train.label.eq(label)]) for label in range(10))]
    bins = np.linspace(-180, 180, 73)
    for ax, (title, rows) in zip(axes.flat, panels):
        ax.hist(test.dropna(), bins=bins, density=True, histtype="step", color="#a84e33", label="Test overall")
        ax.hist(rows.hue_plot.dropna(), bins=bins, density=True, alpha=.65, color="#326583", label="Train")
        ax.set_title(f"{title} · {rows.hue_plot.notna().sum():,}")
        ax.grid(axis="y", alpha=.2)
    axes.flat[0].legend(frameon=False)
    axes.flat[-1].set_visible(False)
    figure.supxlabel(f"YIQ hue angle relative to the train circular centre of {center:.1f}°")
    figure.supylabel("Probability density")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def save_shift_plots(groups, path):
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for axis, key, title in zip(axes, METRICS[1:], ("Laplacian variance", "Border median", "Border standard deviation")):
        for label, frame in groups.items():
            x = np.sort(frame[key].dropna())
            axis.step(x, np.arange(1, len(x) + 1) / len(x), where="post", label=f"{label} ({len(x):,})")
        axis.set(xlabel=title, ylabel="Cumulative fraction" if key == METRICS[1] else None)
        axis.grid(alpha=.2)
    axes[0].legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--meta", type=Path, help="December 4's exact 3,995-row train_list.csv")
    parser.add_argument("--aug-stats", type=Path, help="Statistics for at least 5,000 samples from the actual trainer's augmentation")
    args = parser.parse_args()
    if args.aug_stats and not args.meta:
        parser.error("The exact cleaned metadata is required for the augmentation comparison.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.archive) as archive:
        names = {Path(name).name: name for name in archive.namelist() if name.endswith(".csv")}
        train_labels = pd.read_csv(archive.open(names["train.csv"]), dtype={"id": str})
        sample = pd.read_csv(archive.open(names["sample_submission.csv"]), dtype={"id": str})
        assert len(train_labels) == 4328 and len(sample) == 14736
        train = train_labels.merge(read_stats(archive, "train", train_labels.id), on="id", validate="one_to_one")
        test = read_stats(archive, "test", sample.id)
        print(f"Measured {len(train):,} train and {len(test):,} test images", flush=True)
    scope = "raw"
    if args.meta:
        clean = pd.read_csv(args.meta, dtype={"id": str})
        assert len(clean) == 3995 and clean.id.is_unique and set(clean.fold) == set(range(5))
        assert set(clean.id) <= set(train.id) and set(clean.label) == set(range(10))
        train = clean[["id", "label"]].merge(train.drop(columns="label"), on="id", validate="one_to_one")
        scope = "cleaned"
    hue_train, hue_test, center = angle_coordinates(train.hue_angle, test.hue_angle)
    lower, upper = hue_train.dropna().quantile([.01, .99])
    outside = hue_test.lt(lower) | hue_test.gt(upper)
    tail_counts, tail_edges = np.histogram(hue_test.loc[outside], bins=np.arange(-180, 181, 10))
    groups = {f"Train ({scope})": train, "Test": test}
    if args.aug_stats:
        augmented = pd.read_csv(args.aug_stats)
        assert len(augmented) >= 5000 and np.isfinite(augmented[list(METRICS[1:])]).all().all()
        groups["Train (actual augmentation)"] = augmented
    stats = {"scope": scope, "hue_center_degrees": center, "train_hue_range_relative_degrees": [float(lower), float(upper)],
             "test_hue_outside": int(outside.sum()), "test_hue_eligible": int(hue_test.notna().sum()),
             "test_hue_below": int(hue_test.lt(lower).sum()), "test_hue_above": int(hue_test.gt(upper).sum()),
             "largest_hue_tail_bins": [[int(tail_edges[i]), int(tail_edges[i + 1]), int(tail_counts[i])]
                                       for i in np.argsort(tail_counts)[::-1][:5] if tail_counts[i]],
             "metrics": {name: {metric: summarize(rows[metric]) for metric in rows.columns if metric in METRICS}
                         for name, rows in groups.items()}}
    (OUTPUT / f"shift_{scope}.json").write_text(json.dumps(stats, indent=2) + "\n")
    train.to_csv(OUTPUT / f"train_shift_{scope}.csv", index=False)
    test.assign(hue_outside=outside).to_csv(OUTPUT / f"test_shift_{scope}.csv", index=False)
    eda = ROOT / "eda" if args.meta else OUTPUT
    eda.mkdir(exist_ok=True)
    suffix = "" if args.meta else "_raw_provisional"
    save_hue_plot(train.assign(hue_plot=hue_train), hue_test, center, eda / f"hue_angle_train_vs_test{suffix}.png")
    save_shift_plots(groups, eda / f"blur_background_noise{suffix}.png")
    print(json.dumps({key: value for key, value in stats.items() if key != "metrics"}), flush=True)


if __name__ == "__main__":
    main()
