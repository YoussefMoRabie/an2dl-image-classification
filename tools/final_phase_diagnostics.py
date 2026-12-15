"""CPU-only OOF, distribution, and full-resolution duplicate diagnostics."""

import argparse
import io
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score

from build_notebooks import ROOT
from final_phase_label_audit import border_mask, dihedral, table


LABELS = ROOT / "artifacts/label_fix"
OUTPUT = ROOT / "artifacts/final-phase"
CLASSES = list(range(10))
PROBABILITY_COLUMNS = [f"p{i}" for i in CLASSES]
NEAR_MAE = .03
COSINE_CUTOFF = .96


def read_predictions(file, expected):
    frame = pd.read_csv(file, dtype={"id": str})
    pd.testing.assert_frame_equal(frame[["id", "label"]], expected[["id", "label"]].reset_index(drop=True))
    probs = frame[PROBABILITY_COLUMNS].to_numpy()
    assert np.isfinite(probs).all() and np.allclose(probs.sum(1), 1, atol=1e-5)
    return frame[["id", "label"]].assign(prediction=probs.argmax(1))


def oof_diagnostics(plan, v1):
    v1_paths = {0: OUTPUT / "kaggle/comparison/V1/held_dihedral8.csv"}
    v1_paths.update({fold: OUTPUT / f"kaggle/v1-folds/V1_f{fold}/held_dihedral8.csv" for fold in (2, 3)})
    clean = pd.concat([read_predictions(path, v1.loc[v1.fold.eq(fold)]) for fold, path in v1_paths.items()], ignore_index=True)
    h1 = pd.concat([read_predictions(ROOT / f"artifacts/cv-study/h1-r4-cv-f{fold}/cv/fold{fold}/oof_dihedral8.csv",
                                    plan.loc[plan.fold.eq(fold)]) for fold in range(5)], ignore_index=True)
    assert clean.id.is_unique and h1.id.is_unique
    same = h1.set_index("id").loc[clean.id].reset_index()
    pd.testing.assert_frame_equal(clean[["id", "label"]], same[["id", "label"]])
    return {"V1 clean, folds 0/2/3": clean, "H1, same V1 rows": same, "H1, all folds": h1}


def classification_lines(oof):
    matrices = {name: confusion_matrix(rows.label, rows.prediction, labels=CLASSES) for name, rows in oof.items()}
    per_class = {name: f1_score(rows.label, rows.prediction, labels=CLASSES, average=None, zero_division=0)
                 for name, rows in oof.items()}
    supports = {name: np.bincount(rows.label, minlength=10) for name, rows in oof.items()}
    lines = ["## OOF classification", "",
             *table(["Cohort", "Rows", "Errors", "Weighted F1"],
                    [(name, len(rows), int(rows.label.ne(rows.prediction).sum()),
                      f"{f1_score(rows.label, rows.prediction, average='weighted'):.5f}") for name, rows in oof.items()]),
             "", "The matched H1 cohort uses the exact V1 holdout IDs and original labels. F1 by class is shown with its support.", "",
             *table(["Class", *oof], [(k, *(f"{per_class[name][k]:.4f} ({supports[name][k]})" for name in oof)) for k in CLASSES])]
    for name, matrix in matrices.items():
        pairs = sorted(((int(matrix[a, b] + matrix[b, a]), a, b) for a in CLASSES for b in range(a + 1, 10)), reverse=True)
        errors = int(matrix.sum() - matrix.trace())
        swaps = int(matrix[2, 3] + matrix[3, 2] + matrix[5, 6] + matrix[6, 5])
        top = [(f"{a} ↔ {b}", int(matrix[a, b]), int(matrix[b, a]), n, f"{n / errors:.1%}") for n, a, b in pairs[:6]]
        lines.extend(["", f"### {name}", "", "Rows are true labels and columns are predicted labels.", "",
                      *table(["True \\ predicted", *map(str, CLASSES)], [(k, *matrix[k].tolist()) for k in CLASSES]),
                      "", *table(["Pair", "First → second", "Second → first", "Errors", "Share"], top),
                      "", f"2↔3 and 5↔6 together account for **{swaps}/{errors} errors ({swaps / errors:.1%})**."])
    return lines


def read_rgb(data, entries, ids):
    def read(ident):
        with Image.open(io.BytesIO(data.read(entries[ident]))) as image:
            rgb = np.asarray(image.convert("RGB"))
            assert rgb.shape == (256, 256, 3)
            return rgb

    result = np.empty((len(ids), 256, 256, 3), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=5) as pool:
        for index, rgb in enumerate(pool.map(read, ids)):
            result[index] = rgb
    return result


def rgb_block_means(images):
    return images.reshape(len(images), 32, 8, 32, 8, 3).mean(axis=(2, 4), dtype=np.float32)


def grayscale_feature(images):
    gray = np.stack([np.asarray(Image.fromarray(rgb).convert("L").resize((32, 32), Image.Resampling.BOX)) for rgb in images]).astype(np.float32)
    bg = np.median(gray[:, border_mask(32, 2)], axis=1)
    values = np.maximum(gray - bg[:, None, None], 0)
    norms = np.linalg.norm(values.reshape(len(values), -1), axis=1)
    return values / np.maximum(norms[:, None, None], 1e-10)


def aligned_mae(left, right):
    a, b = left.astype(np.int16), right.astype(np.int16)
    best = np.full(len(a), np.inf)
    direct = None
    for view in dihedral(b):
        errors = np.abs(a - view).mean(axis=(1, 2, 3)) / 255
        if direct is None:
            direct = errors.copy()
        np.minimum(best, errors, out=best)
    return best, direct


def clean_duplicates(clean, pixels):
    pairs = pd.read_csv(LABELS / "clean_pairs.csv", dtype={"left_id": str, "right_id": str})
    assert len(pairs) == 6297 and pairs.similarity.gt(COSINE_CUTOFF).all()
    lookup = pd.Series(np.arange(len(clean)), index=clean.id)
    left = lookup.loc[pairs.left_id].to_numpy()
    right = lookup.loc[pairs.right_id].to_numpy()
    np.testing.assert_array_equal(clean.label.to_numpy()[left], pairs.left_label)
    np.testing.assert_array_equal(clean.label.to_numpy()[right], pairs.right_label)
    mae = np.empty(len(pairs))
    direct = np.empty(len(pairs))
    for start in range(0, len(pairs), 32):
        block = slice(start, start + 32)
        mae[block], direct[block] = aligned_mae(pixels[left[block]], pixels[right[block]])
    pairs["rgb_mae"] = mae
    pairs["direct_mae"] = direct
    return pairs


def cross_duplicates(data, entries, sample, clean_pixels):
    # The channel sum is invariant to D4. It prunes the exhaustive exact check
    # without losing any exact RGB matches, independently of the cosine filter.
    sum_index = defaultdict(list)
    for idx, value in enumerate(clean_pixels.sum(axis=(1, 2, 3), dtype=np.uint64)):
        sum_index[int(value)].append(idx)
    clean_gray = grayscale_feature(clean_pixels)
    clean_views = [np.ascontiguousarray(v.reshape(len(v), -1)).T for v in dihedral(clean_gray)]
    clean_blocks = rgb_block_means(clean_pixels)
    exact, near = {}, {}
    candidates = 0
    for start in range(0, len(sample), 192):
        ids = sample.id.iloc[start:start + 192].tolist()
        pixels = read_rgb(data, entries, ids)
        sums = pixels.sum(axis=(1, 2, 3), dtype=np.uint64)
        for i, total in enumerate(sums):
            indexes = sum_index.get(int(total), ())
            if indexes:
                other = clean_pixels[list(indexes)]
                errors, direct = aligned_mae(np.broadcast_to(pixels[i], other.shape), other)
                for j in np.flatnonzero(errors == 0):
                    exact.setdefault(ids[i], {})[indexes[j]] = float(direct[j])

        gray = grayscale_feature(pixels).reshape(len(ids), -1)
        scores = np.full((len(ids), len(clean_pixels)), -1, dtype=np.float32)
        for view in clean_views:
            np.maximum(scores, gray @ view, out=scores)
        left, right = np.where(scores > COSINE_CUTOFF)
        candidates += len(left)
        blocks = rgb_block_means(pixels)
        for offset in range(0, len(left), 128):
            a, b = left[offset:offset + 128], right[offset:offset + 128]
            # MAE of RGB block means is a lower bound for pixel MAE under each view.
            # Prune pairs only if all eight lower bounds exceed the near-copy threshold.
            bounds = np.minimum.reduce([np.abs(blocks[a] - view).mean(axis=(1, 2, 3)) / 255
                                       for view in dihedral(clean_blocks[b])])
            a, b = a[bounds <= NEAR_MAE + 1e-7], b[bounds <= NEAR_MAE + 1e-7]
            for small_offset in range(0, len(a), 32):
                ai, bi = a[small_offset:small_offset + 32], b[small_offset:small_offset + 32]
                errors, _ = aligned_mae(pixels[ai], clean_pixels[bi])
                for index in np.flatnonzero(errors <= NEAR_MAE):
                    near.setdefault(ids[ai[index]], {})[int(bi[index])] = float(errors[index])
        if start % (192 * 10) == 0 or start + 192 >= len(sample):
            print(f"Test duplicate scan {min(start + 192, len(sample)):,}/{len(sample):,}", flush=True)
    return exact, near, candidates


def duplicate_lines(pairs, exact, near, screened, clean, v1):
    identical = pairs.loc[pairs.rgb_mae.eq(0)]
    strict = pairs.loc[pairs.rgb_mae.gt(0) & pairs.rgb_mae.le(.01)]
    approximate = pairs.loc[pairs.rgb_mae.gt(0) & pairs.rgb_mae.le(NEAR_MAE)]
    lines = ["## Full-resolution duplicates", "",
             "Aligned MAE is the minimum mean absolute difference over all eight dihedral transforms of the decoded 256 × 256 RGB pixels, scaled to [0,1]. Exact copies have MAE 0. A nonzero MAE can reflect compression, brightness changes, or noise, so near matches are reported separately.",
             "", "### Clean train ↔ clean train", "",
             *table(["Among 6,297 cosine candidates", "Pairs", "Conflicting labels"],
                    [("Exact RGB dihedral copies", len(identical), int((~identical.label_agrees).sum())),
                     ("Non-exact, MAE ≤ 0.01", len(strict), int((~strict.label_agrees).sum())),
                     ("Non-exact, MAE ≤ 0.03", len(approximate), int((~approximate.label_agrees).sum()))]),
             "", f"Of the exact pairs, **{int(identical.direct_mae.gt(0).sum())}** require a rotation or flip to align."]
    for description, group in (("Exact conflicting pairs", identical), ("Near conflicting pairs at MAE ≤ 0.03", approximate)):
        conflicts = group.loc[~group.label_agrees]
        counts = Counter(tuple(sorted((a, b))) for a, b in zip(conflicts.left_label, conflicts.right_label))
        labels = ", ".join(f"{a}↔{b} ({n})" for (a, b), n in sorted(counts.items())) or "none"
        lines.extend(["", f"**{description}** by label pair — {labels}."])
        if 0 < len(conflicts) <= 20:
            lines.extend(["", *table(["Image A", "Image B", "Labels", "Aligned RGB MAE"],
                                     [(r.left_id, r.right_id, f"{r.left_label}↔{r.right_label}", f"{r.rgb_mae:.5f}")
                                      for r in conflicts.itertuples()])])
    blur_example = pairs.loc[pairs.left_id.eq("train_00503") & pairs.right_id.eq("train_02011")].iloc[0]
    lines.extend(["", f"The illustrated 5↔6 blur pair (`train_00503` / `train_02011`) has raw RGB MAE **{blur_example.rgb_mae:.5f}**. The prior blur fit evaluates an additional degradation beyond rotation or reflection. [Example images](../haseeb/clean_conflicting_dups.png)"])

    v1_indices = set(np.flatnonzero(clean.id.isin(v1.id)))
    lines.extend(["", "### Test ↔ clean train", "",
                  f"The exact RGB search is exhaustive against all {len(clean):,} clean-sky images. The near-copy search evaluated {screened:,} test–train pairs above 0.96 grayscale cosine; blocks that could not reach the full-resolution MAE threshold were skipped.", ""])
    cross_rows = []
    for name, allowed in (("All clean-sky train", set(range(len(clean)))), ("Retained V1 train", v1_indices)):
        matches = [list(value for idx, value in values.items() if idx in allowed) for values in exact.values()]
        tested_near = {key: min(value for idx, value in values.items() if idx in allowed)
                       for key, values in near.items() if any(idx in allowed and value > 0 for idx, value in values.items())
                       and not any(idx in allowed for idx in exact.get(key, {}))}
        cross_rows.append((name, sum(bool(values) for values in matches), sum(bool(values) and min(values) > 0 for values in matches),
                           sum(value <= .01 for value in tested_near.values()), len(tested_near)))
    lines.extend(table(["Train reference", "Exact test images", "Exact, needs a rotation/flip", "Non-exact test images ≤ 0.01", "Non-exact test images ≤ 0.03"], cross_rows))
    lines.extend(["", "Counts are unique test IDs. The rotation/flip column requires that every exact match for that test ID has nonzero identity-view MAE."])
    return lines


def distribution_lines(clean, v1, sample):
    prediction = pd.read_csv(OUTPUT / "submissions/submission_BL18.csv", dtype={"id": str})
    pd.testing.assert_series_equal(prediction.id, sample.id)
    probs = np.load(OUTPUT / "BL18_test_dihedral8.npy", allow_pickle=False)
    assert probs.shape == (len(sample), 10) and np.isfinite(probs).all() and np.allclose(probs.sum(1), 1, atol=1e-5)
    np.testing.assert_array_equal(prediction.label, probs.argmax(1))
    counts = [np.bincount(labels, minlength=10) for labels in (clean.label, v1.label, prediction.label)]
    shares = [values / values.sum() for values in counts]
    rows = [(k, *(f"{values[k]:,} ({share[k]:.2%})" for values, share in zip(counts, shares)),
             f"{100 * (shares[2][k] - shares[0][k]):+.2f} pp") for k in CLASSES]
    rows.append(("Total", *[f"{count.sum():,}" for count in counts], "—"))
    return ["## Clean-train labels and BL18 test predictions", "",
            *table(["Class", "Clean-sky train", "Retained V1 train", "BL18 test", "BL18 minus clean-sky"], rows)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    plan = pd.read_csv(ROOT / "artifacts/recipe-study/fold_plan.csv", dtype={"id": str})
    observed = pd.read_csv(LABELS / "train_diagnostics.csv", dtype={"id": str})
    pd.testing.assert_frame_equal(observed[plan.columns], plan)
    v1 = pd.read_csv(LABELS / "V1.csv", dtype={"id": str})
    clean = observed.loc[observed.sky_bg.le(.20)].reset_index(drop=True)
    reports = classification_lines(oof_diagnostics(plan, v1))
    print("OOF confusion matrices and per-class F1 verified", flush=True)
    with ZipFile(args.archive) as archive:
        members = archive.namelist()
        sample_csv, = (name for name in members if Path(name).name == "sample_submission.csv")
        sample = pd.read_csv(archive.open(sample_csv), dtype={"id": str})
        image_paths = {Path(name).stem: name for name in members if name.endswith(".png")}
        clean_pixels = read_rgb(archive, image_paths, clean.id.tolist())
        pairs = clean_duplicates(clean, clean_pixels)
        print(f"Aligned {len(pairs):,} clean pairs under all eight full-resolution RGB views", flush=True)
        exact, near, screened = cross_duplicates(archive, image_paths, sample, clean_pixels)
    reports.extend(["", *duplicate_lines(pairs, exact, near, screened, clean, v1), "", *distribution_lines(clean, v1, sample)])
    file = OUTPUT / "DIAGNOSTICS.md"
    file.write_text("# CPU diagnostics\n\n" + "\n".join(reports) + "\n")
    print(file, flush=True)


if __name__ == "__main__":
    main()
