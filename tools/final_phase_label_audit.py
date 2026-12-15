"""Analyze label noise using the original competition images and grouped fold plan."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from sklearn.metrics import f1_score

from build_notebooks import ROOT


OUT = ROOT / "artifacts/label_fix"
SCORE_CUTOFF = 0.96
CLASSES = list(range(10))
FOLD4 = ROOT / "artifacts/final-investment/kaggle/an2dl-final-investment-fold4/seed2627"


def dihedral(images):
    for base in (images, np.flip(images, axis=2)):
        for rotation in range(4):
            yield np.rot90(base, rotation, axes=(1, 2))


def border_mask(size, width):
    mask = np.ones((size, size), dtype=bool)
    mask[width:-width, width:-width] = False
    return mask


def read_images(archive, plan):
    border = border_mask(256, 12)
    feature_border = border_mask(32, 2)
    sky, blur, noise = (np.empty(len(plan)) for _ in range(3))
    features = np.empty((len(plan), 32, 32), dtype=np.float32)
    full_size = np.empty((len(plan), 256, 256), dtype=np.uint8)
    test_sky = []
    with ZipFile(archive) as data:
        members = {Path(name).stem: name for name in data.namelist()
                   if Path(name).parent.name == "train" and name.endswith(".png")}
        train_csv, = (name for name in data.namelist() if Path(name).name == "train.csv")
        pd.testing.assert_frame_equal(pd.read_csv(data.open(train_csv), dtype={"id": str}), plan[["id", "label"]])
        sample_csv, = (name for name in data.namelist() if Path(name).name == "sample_submission.csv")
        sample = pd.read_csv(data.open(sample_csv), dtype={"id": str})
        saved_order = pd.read_csv(ROOT / "artifacts/final/submission.csv", dtype={"id": str})
        pd.testing.assert_series_equal(sample.id, saved_order.id)
        assert set(members) == set(plan.id)
        for row, ident in enumerate(plan.id):
            with Image.open(io.BytesIO(data.read(members[ident]))) as source:
                gray = source.convert("L")
                full_size[row] = np.asarray(gray)
                pixels = full_size[row].astype(np.float32) / 255
                small = np.asarray(gray.resize((32, 32), Image.Resampling.BOX), dtype=np.float32) / 255
            sky[row] = pixels[border].mean()
            laplacian = (pixels[:-2, 1:-1] + pixels[2:, 1:-1] + pixels[1:-1, :-2]
                         + pixels[1:-1, 2:] - 4 * pixels[1:-1, 1:-1])
            blur[row] = laplacian.var()
            noise[row] = np.median(np.abs(laplacian[border[1:-1, 1:-1]]))
            small = np.maximum(small - np.median(small[feature_border]), 0)
            norm = np.linalg.norm(small)
            features[row] = small / norm if norm else small
        test_members = {Path(name).stem: name for name in data.namelist()
                        if Path(name).parent.name == "test" and name.endswith(".png")}
        assert set(test_members) == set(sample.id)
        for ident in sample.id:
            with Image.open(io.BytesIO(data.read(test_members[ident]))) as source:
                test_sky.append(float(np.asarray(source.convert("L"))[border].mean() / 255))
    return plan.assign(sky_bg=sky, laplacian_variance=blur, border_noise=noise), features, full_size, np.asarray(test_sky)


def cosine(left, right):
    left = left.reshape(len(left), -1)
    best = np.full((len(left), len(right)), -1, dtype=np.float32)
    for view in dihedral(right):
        score = left @ np.ascontiguousarray(view.reshape(len(right), -1)).T
        np.maximum(best, score, out=best)
    np.clip(best, 0, 1, out=best)
    return best


def clean_pairs(clean, features, pixels):
    scores = np.triu(cosine(features, features), k=1)
    left, right = np.where(scores > SCORE_CUTOFF)
    a = clean.iloc[left].reset_index(drop=True)
    b = clean.iloc[right].reset_index(drop=True)
    floor = 1 / 255
    sharp_a, sharp_b = a.laplacian_variance.to_numpy(), b.laplacian_variance.to_numpy()
    noise_a, noise_b = a.border_noise.to_numpy(), b.border_noise.to_numpy()
    blurry = np.where(sharp_a < sharp_b, a.id, b.id)
    noisy = np.where(noise_a > noise_b, a.id, b.id)
    blur_ratio = np.maximum(sharp_a, sharp_b) / np.maximum(np.minimum(sharp_a, sharp_b), 1e-10)
    noise_ratio = (np.maximum(noise_a, noise_b) + floor) / (np.minimum(noise_a, noise_b) + floor)
    # Noise itself increases Laplacian variance. Apply the noise criterion first.
    degraded = np.where(noise_ratio >= 1.5, noisy, np.where(blur_ratio >= 1.35, blurry, ""))
    agrees = a.label.eq(b.label)
    mae = np.empty(len(a), dtype=np.float32)
    for start in range(0, len(a), 64):
        batch = slice(start, start + 64)
        x, y = pixels[left[batch]].astype(np.int16), pixels[right[batch]].astype(np.int16)
        mae[batch] = np.minimum.reduce([np.abs(x - view).mean(axis=(1, 2)) for view in dihedral(y)]) / 255
    # Low-resolution cosine also pairs unrelated galaxies with similar silhouettes.
    # A blur copy can have larger raw error, but should align after smoothing the sharper member.
    smoothed_mae = np.full(len(a), np.nan, dtype=np.float32)
    possible_blur = (scores[left, right] >= .975) & (mae <= .07) & (blur_ratio >= 2.5)
    for index in np.flatnonzero(possible_blur):
        sharper, softer = (left[index], right[index]) if sharp_a[index] > sharp_b[index] else (right[index], left[index])
        blurred = Image.fromarray(pixels[sharper]).filter(ImageFilter.GaussianBlur(2))
        x = np.asarray(blurred, dtype=np.int16)[None, :, :]
        y = pixels[softer].astype(np.int16)[None, :, :]
        smoothed_mae[index] = min(np.abs(x - view).mean() for view in dihedral(y)) / 255
    blur_match = (smoothed_mae <= .04) & (smoothed_mae <= .75 * mae)
    verified = (mae <= .03) | blur_match
    degraded = np.where(blur_match, blurry, degraded)
    evidence = pd.DataFrame(dict(left_id=a.id, right_id=b.id, left_label=a.label, right_label=b.label,
                                 similarity=scores[left, right], label_agrees=agrees, blurrier_id=blurry,
                                 noisier_id=noisy, blur_ratio=blur_ratio, noise_ratio=noise_ratio,
                                 aligned_mae=mae, smoothed_aligned_mae=smoothed_mae, blur_match=blur_match,
                                 verified_copy=verified, degraded_id=degraded))
    return evidence, set(degraded[~agrees & verified & (degraded != "")])


def scores_by_sky(observed, v1):
    entries = []
    for model, folds in (("H1", range(5)), ("H2", (0, 2, 4))):
        values = []
        for fold in folds:
            path = ROOT / f"artifacts/cv-study/{model.lower()}-r4-cv-f{fold}/cv/fold{fold}/oof_dihedral8.csv"
            if model == "H2" and fold == 4:
                path = FOLD4 / "oof_dihedral8.csv"
            oof = pd.read_csv(path, dtype={"id": str})
            pd.testing.assert_frame_equal(oof[["id", "label", "fold"]], observed.loc[observed.fold.eq(fold), ["id", "label", "fold"]].reset_index(drop=True))
            oof["pred"] = oof[[f"p{i}" for i in CLASSES]].to_numpy().argmax(1)
            values.append(oof[["id", "label", "fold", "pred"]])
        oof = pd.concat(values).merge(observed[["id", "sky_bg"]], on="id", validate="one_to_one")
        subsets = {"clean": oof.sky_bg.le(.20), "high-sky": oof.sky_bg.gt(.20)}
        if model == "H2":
            subsets["fold 0 V1"] = oof.fold.eq(0) & oof.id.isin(v1.id)
        for subset, mask in subsets.items():
            rows = oof.loc[mask]
            entries.append((model, subset, len(rows), f1_score(rows.label, rows.pred, average="weighted") if len(rows) else None))
    return entries


def table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    plan = pd.read_csv(ROOT / "artifacts/recipe-study/fold_plan.csv", dtype={"id": str})
    observed, features, pixels, test_sky = read_images(args.archive, plan)
    high_mask = observed.sky_bg.gt(.20).to_numpy()
    clean, high = observed.loc[~high_mask].copy(), observed.loc[high_mask].copy()
    print(f"Read {len(clean)} clean and {len(high)} high-sky images", flush=True)
    matches = cosine(features[high_mask], features[~high_mask])
    nearest = matches.argmax(1)
    source = clean.iloc[nearest]
    high = high.assign(source_id=source.id.to_numpy(), source_label=source.label.to_numpy(),
                       source_fold=source.fold.to_numpy(), similarity=matches[np.arange(len(high)), nearest])
    strong = high.loc[high.similarity.gt(SCORE_CUTOFF)]
    all_counts = pd.crosstab(high.source_label, high.label).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    matrix = pd.crosstab(strong.source_label, strong.label).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    support = matrix.sum(axis=1)
    identity = pd.Series(CLASSES, index=CLASSES)
    mapping = matrix.idxmax(axis=1).where(support.gt(0), identity)
    share = matrix.max(axis=1).div(support.replace(0, np.nan))
    affected = mapping.ne(identity)
    permutation = mapping.is_unique and affected.any() and share.loc[affected].ge(.90).all()

    pairs, drop = clean_pairs(clean, features[~high_mask], pixels[~high_mask])
    pairs.to_csv(OUT / "clean_pairs.csv", index=False)
    high.to_csv(OUT / "high_sky_matches.csv", index=False)
    observed.to_csv(OUT / "train_diagnostics.csv", index=False)

    v1 = clean.loc[~clean.id.isin(drop), ["id", "label", "fold", "group"]].assign(source_id="", source_fold=-1)
    trusted = strong.loc[:, ["id", "label", "fold", "group", "source_id", "source_fold"]].copy()
    trusted["label"] = strong.source_label.to_numpy()
    v2 = pd.concat([v1, trusted], ignore_index=True)
    variants = {"V1": v1, "V2": v2}
    if permutation:
        reverse = dict(zip(mapping.to_numpy(), mapping.index))
        unmatched = high.loc[~high.index.isin(strong.index), ["id", "label", "fold", "group"]].copy()
        unmatched = unmatched.assign(label=unmatched.label.map(reverse), source_id="", source_fold=-1)
        variants["V3"] = pd.concat([v2, unmatched], ignore_index=True)
    for name, frame in variants.items():
        assert frame.id.is_unique and frame.label.between(0, 9).all()
        frame.to_csv(OUT / f"{name}.csv", index=False)
    counts = pd.crosstab(observed.label, high_mask).reindex(index=CLASSES, columns=[False, True], fill_value=0)
    oof = scores_by_sky(observed, v1)
    fold_scores = {f"{model} {subset}": {"rows": count, "weighted_f1": score} for model, subset, count, score in oof}
    confirmed = pairs.loc[pairs.verified_copy]
    audit = {"clean": len(clean), "high_sky": len(high), "strong_matches": len(strong), "clean_pairs": len(pairs),
             "clean_confirmed_pairs": len(confirmed), "confirmed_pairs_agree": int(confirmed.label_agrees.sum()),
             "clean_pairs_agree": int(pairs.label_agrees.sum()), "dropped": len(drop), "permutation": bool(permutation),
             "variants": {key: len(value) for key, value in variants.items()}, "oof": fold_scores,
             "test_brighter_than_threshold": int((test_sky > .20).sum()), "test_max_sky_bg": float(test_sky.max())}
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    lines = ["# Label-noise audit", "", "## Border brightness", "",
             *table(["Label", "Clean", "High sky"], [*counts.itertuples(), ("Total", len(clean), len(high))]),
             "", f"The border is the outer 12 pixels of the 256 px grayscale image. {len(strong)} of {len(high)} high-sky rows matched a clean source above 0.96 cosine similarity after contrast normalization and eight dihedral views.",
             "", f"The same rule flags **{audit['test_brighter_than_threshold']} of {len(test_sky)} test images** ({(test_sky > .20).mean():.2%}). The maximum test border mean is {test_sky.max():.5f}. This measures brightness and cannot establish label corruption in unlabeled test data.",
             "", "## Confident match counts by source label and observed label", "",
             *table(["Source", *map(str, CLASSES), "Dominant label", "Share"],
                    [(*row, int(mapping[row[0]]) if support[row[0]] else "—", f"{share[row[0]]:.1%}" if support[row[0]] else "—")
                     for row in matrix.itertuples()]),
             "", "### All nearest matches, including cosine scores at or below 0.96", "",
             *table(["Source", *map(str, CLASSES)], all_counts.itertuples()),
             "", "## Clean-sky duplicates", "",
             f"{int(pairs.label_agrees.sum())} of {len(pairs)} pairs above 0.96 agree on the label. Of {len(confirmed)} corroborated pairs, {int(confirmed.label_agrees.sum())} agree. Corroboration requires raw aligned grayscale MAE ≤0.03 or a blur fit that reduces aligned MAE by at least 25% to ≤0.04. The blur fit checks only pairs with cosine ≥0.975 and at least a 2.5× difference in Laplacian variance. V1 dropped {len(drop)} degraded members of corroborated conflicts. For raw matches without a blur fit, the degradation flags require a 1.5× stabilized border-noise ratio or a 1.35× Laplacian-variance ratio. Unresolved conflicts remain in V1.",
             "", "## Out-of-fold scores on original labels", "",
             *table(["Model", "Subset", "Rows", "Weighted F1"], [(m, part, n, f"{f:.5f}" if f is not None else "—") for m, part, n, f in oof]),
             "", "H1 covers all five folds. H2 covers completed folds 0, 2, and 4. The fold-0 V1 row uses exactly the Step 3 validation IDs.",
             "", "## Label tables", "", *table(["Variant", "Rows"], [(name, len(frame)) for name, frame in variants.items()]),
             "", "## Conclusion", "",
             f"The brightness rule isolates {len(high)} rows and finds {len(strong)} with strong clean matches. "
             + ("The matched labels support a fixed permutation, so V3 includes inverse-mapped unmatched rows. " if permutation else
                "The confident matches do not support a fixed permutation at the required 90% consistency per affected class, so V3 was skipped. ")
             + "The training comparison will score both recipes on the same clean fold-0 rows.",
             "", "[High-sky examples](../haseeb/high_sky_vs_clean_matches.png) · [Clean conflicting examples](../haseeb/clean_conflicting_dups.png)"]
    (OUT / "AUDIT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
