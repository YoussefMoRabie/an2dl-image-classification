"""Exhaustive hue-invariant candidate search with CPU ConvNeXt confirmation."""
import argparse
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image

from dec5_label_shift import ARTIFACTS, CV_ARM, RECOVERED, em, export, normalized
from run_dec4_d1 import append_report

THRESHOLD = .97


def read_image(archive, paths, ident):
    with Image.open(io.BytesIO(archive.read(paths[ident]))) as image:
        return np.asarray(image.convert("RGB"))


def grayscale(archive, paths, ids):
    values = np.empty((len(ids), 64, 64), np.float32)
    border = np.ones((64, 64), bool)
    border[3:-3, 3:-3] = False
    for i, ident in enumerate(ids):
        rgb = read_image(archive, paths, ident)
        gray = np.asarray(Image.fromarray(rgb).convert("L").resize((64, 64), Image.Resampling.BOX), dtype=np.float32)
        values[i] = np.maximum(gray - np.median(gray[border]), 0)
    return values / np.maximum(np.linalg.norm(values.reshape(len(ids), -1), axis=1), 1e-12)[:, None, None]


def search(values, test_count):
    # 16x16 block projections bound the full 64x64 cosine by Cauchy-Schwarz.
    coarse = values.reshape(len(values), 16, 4, 16, 4).sum(axis=(2, 4)) / 4
    coarse = coarse.astype(np.float32)
    query = coarse[:test_count].reshape(test_count, -1)
    residual = np.sqrt(np.maximum(0, 1 - np.square(coarse).sum(axis=(1, 2))))
    best = {}
    base = values.reshape(len(values), -1)
    for flip in (False, True):
        for rotation in range(4):
            coarse_view = np.rot90(coarse, rotation, axes=(1, 2))
            full_view = np.rot90(values, rotation, axes=(1, 2))
            if flip:
                coarse_view = np.flip(coarse_view, axis=2)
                full_view = np.flip(full_view, axis=2)
            coarse_view = np.ascontiguousarray(coarse_view.reshape(len(values), -1))
            for start in range(0, test_count, 384):
                end = min(start + 384, test_count)
                upper_bound = query[start:end] @ coarse_view.T
                upper_bound += residual[start:end, None] * residual[None, :]
                rows, cols = np.nonzero(upper_bound > THRESHOLD - 2e-6)
                rows += start
                valid = rows < cols
                rows, cols = rows[valid], cols[valid]
                for offset in range(0, len(rows), 256):
                    i, j = rows[offset:offset+256], cols[offset:offset+256]
                    similarity = np.einsum("ij,ij->i", base[i], full_view[j].reshape(len(j), -1))
                    hit = similarity > THRESHOLD
                    for a, b, sim in zip(i[hit], j[hit], similarity[hit]):
                        if (a, b) not in best or sim > best[a, b]:
                            best[a, b] = float(sim)
            print(f"Gray descriptor flip={flip} rotation={rotation * 90}: {len(best):,} pairs", flush=True)
    return best


def embeddings(archive, paths, ids, cache):
    import timm
    import torch

    from dec5_inference import image_batch, imagenet_norm, views

    torch.set_num_threads(6)
    model = timm.create_model("convnext_small.fb_in22k_ft_in1k", pretrained=False, num_classes=10)
    model.load_state_dict(torch.load(CV_ARM / "model_fold0.pt", weights_only=True, map_location="cpu"))
    model = model.to(memory_format=torch.channels_last).eval()
    cache.mkdir(parents=True, exist_ok=True)
    saved_ids = cache / "ids.npy"
    if saved_ids.exists():
        np.testing.assert_array_equal(np.load(saved_ids, allow_pickle=False), ids.astype(str))
    else:
        np.save(saved_ids, ids.astype(str))
    with torch.inference_mode():
        for start in range(0, len(ids), 16):
            path = cache / f"chunk_{start:05d}.npy"
            if path.exists():
                feature = np.load(path, allow_pickle=False)
                assert feature.shape == (len(ids[start:start+16]), model.num_features)
                yield feature
                continue
            raw = np.stack([read_image(archive, paths, ident) for ident in ids[start:start+16]])
            acc = 0
            for view in views(image_batch(raw, "cpu"), 8):
                vector = model.forward_head(model.forward_features(imagenet_norm(view)), pre_logits=True)
                acc += torch.nn.functional.normalize(vector, dim=1)
            feature = torch.nn.functional.normalize(acc, dim=1).numpy()
            temporary = path.with_suffix(".part")
            with temporary.open("wb") as stream:
                np.save(stream, feature)
            temporary.replace(path)
            yield feature
            if start % 160 == 0:
                print(f"CPU features {min(start+16, len(ids)):,}/{len(ids):,}", flush=True)


def groups(pairs):
    parent = {}

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        parent.setdefault(a, a)
        parent.setdefault(b, b)
        parent[root(b)] = root(a)
    out = {}
    for value in parent:
        out.setdefault(root(value), []).append(value)
    return list(out.values())


def figure(archive, paths, ids, rows, name):
    if not len(rows):
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for i, (a, b, gray, feature) in enumerate(rows[:3], 1):
        fig, axes = plt.subplots(1, 2, figsize=(6, 3.2))
        for axis, ident in zip(axes, (ids[a], ids[b])):
            axis.imshow(read_image(archive, paths, ident))
            axis.set_title(ident)
            axis.axis("off")
        status = "Passes both thresholds" if feature > THRESHOLD else "Below ConvNeXt threshold"
        fig.suptitle(f"{status}\nGrayscale cosine {gray:.4f}  ·  ConvNeXt cosine {feature:.4f}")
        fig.tight_layout()
        fig.savefig(RECOVERED.parent / "eda" / f"r7_{name}_{i}.png", dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    sample = pd.read_csv(ARTIFACTS / "sample_submission.csv", dtype={"id": str})
    train = pd.read_csv(RECOVERED / "meta/train_list.csv")
    ids = np.concatenate([sample.id.to_numpy(), train.id.to_numpy()])
    test_count = len(sample)
    with ZipFile(args.archive) as archive:
        paths = {Path(path).stem: path for path in archive.namelist() if path.endswith(".png")}
        cache = ARTIFACTS / "r7_gray_pairs.npz"
        if cache.exists():
            stored = np.load(cache, allow_pickle=False)
            np.testing.assert_array_equal(stored["ids"], ids.astype(str))
            gray_pairs = {(int(a), int(b)): s for a, b, s in stored["pairs"]}
        else:
            gray_pairs = search(grayscale(archive, paths, ids), test_count)
            np.savez(cache, ids=ids.astype(str), pairs=np.array([(a, b, s) for (a, b), s in gray_pairs.items()]))
        print(f"Grayscale candidates {len(gray_pairs):,}", flush=True)
        indexes = sorted({i for pair in gray_pairs for i in pair})
        features = (dict(zip(indexes, np.concatenate(list(embeddings(archive, paths, ids[indexes], args.archive.parent / "r7_features")))))
                    if indexes else {})
        rows = [(a, b, gray, float(features[a] @ features[b])) for (a, b), gray in gray_pairs.items()]
        rows.sort(key=lambda x: (min(x[2:]), x[2]), reverse=True)
        test_pairs = [pair for pair in rows if pair[1] < test_count and pair[3] > THRESHOLD]
        train_pairs = [pair for pair in rows if pair[1] >= test_count and pair[3] > THRESHOLD]
        figure(archive, paths, ids, [pair for pair in rows if pair[1] < test_count], "test_test")
        figure(archive, paths, ids, [pair for pair in rows if pair[1] >= test_count], "train_test")
    components = groups([(a, b) for a, b, _, _ in test_pairs])
    teacher = np.load(RECOVERED / "out/teacher_r7.npy", allow_pickle=False)
    source = np.bincount(train.loc[~train.is_high, "label"], minlength=10)
    source = source / source.sum()
    prior, _ = em(teacher, source)
    adjusted = normalized(teacher * (prior / source))
    reconciled = {}
    for a, b, _, _ in train_pairs:
        reconciled.setdefault(a, set()).add(int(train.label.iloc[b - test_count]))
    unique = {a: next(iter(labels)) for a, labels in reconciled.items() if len(labels) == 1}
    matches = sum(teacher[a].argmax() == y for a, y in unique.items())
    pair_matches = sum(teacher[a].argmax() == train.label.iloc[b - test_count] for a, b, _, _ in train_pairs)
    print(f"Test-test {len(test_pairs)} pairs across {len(components)} groups and {sum(map(len, components))} images.")
    print(f"Train-test {len(train_pairs)} pairs, {len(reconciled)} distinct test IDs, {len(unique)} with consistent labels, teacher agreement {matches}/{len(unique)} by ID and {pair_matches}/{len(train_pairs)} by pair.")
    report = ["", "## Phase 2 — CPU duplicate audit", "",
              f"Exhaustive grayscale screening found {len(gray_pairs):,} candidate pairs. The follow-up used D1-A fold-0 ConvNeXt pooled features averaged over eight views on CPU. Both descriptors had to exceed 0.97 cosine.", "",
              f"Test-to-test: **{len(test_pairs)} pairs**, **{len(components)} groups**, **{sum(map(len, components))} test images**.",
              f"Train-to-test: **{len(train_pairs)} pairs**, **{len(reconciled)} test IDs**, **{len(unique)} with consistent train labels**. The r7 argmax agrees on {matches}/{len(unique)} consistent IDs and {pair_matches}/{len(train_pairs)} pairs."]
    pd.DataFrame([(ids[a], ids[b], g, f) for a, b, g, f in test_pairs+train_pairs],
                 columns=["test_id", "matched_id", "gray_cosine", "convnext_cosine"]).to_csv(ARTIFACTS / "r7_confirmed_pairs.csv", index=False)
    if components:
        merged = adjusted.copy()
        for component in components:
            merged[component] = merged[component].mean(axis=0)
        outcome = export(sample, "r7_em_dedup.csv", merged)
        print(f"Dedup changes {np.sum(outcome != adjusted.argmax(axis=1))} EM labels.")
        report.append(f"Group averaging changes {int(np.sum(outcome != adjusted.argmax(axis=1)))} labels. [r7 EM dedup](../../an2dl-dec4/subs/r7_em_dedup.csv)")
    if len(unique) >= 50:
        overrides = adjusted.copy()
        for a, y in unique.items():
            overrides[a] = np.eye(10)[y]
        outcome = export(sample, "r7_em_train_matches.csv", overrides)
        print(f"Train-match override changes {np.sum(outcome != adjusted.argmax(axis=1))} EM labels.")
        report.append(f"Train-match overrides change {int(np.sum(outcome != adjusted.argmax(axis=1)))} labels. [r7 EM with train matches](../../an2dl-dec4/subs/r7_em_train_matches.csv)")
    else:
        report.append("The consistent train-to-test matches fell below the 50-ID override gate.")
    report.append("[Confirmed pairs](r7_confirmed_pairs.csv). Example figures are saved in the project EDA folder.")
    append_report(report)
    (ARTIFACTS / "r7_duplicate_complete").touch()


if __name__ == "__main__":
    main()
