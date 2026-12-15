"""Validate completed r7 student seeds and build family-weighted final blends."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_dec5_r7_jobs import RUNS
from collect_dec4_d1 import probabilities
from dec5_duplicate_audit import groups
from dec5_label_shift import ARTIFACTS, RECOVERED, em, export, normalized

OUTPUT = RECOVERED / "out" / "r7"
FAMILY = {"an2dl-r7-cnxs-s01": "ConvNeXt-Small", "an2dl-r7-cnxs-s23": "ConvNeXt-Small",
          "an2dl-r7-effv2m": "EfficientNetV2-M", "an2dl-r7-cnxs-dinov3": "ConvNeXt-Small DINOv3"}


def collect(jobs, tta):
    sample = pd.read_csv(ARTIFACTS / "sample_submission.csv", dtype={"id": str})
    teacher = probabilities(RECOVERED / "out/teacher_r7.npy", len(sample))
    midpoints = {}
    lines = ["| Run | Seed | Agreement with r7 | Included |", "|---|---:|---:|---|"]
    for slug, (backbone, slots) in RUNS.items():
        job = jobs.get(slug, {})
        if not job.get("downloaded"):
            lines.append(f"| {slug} | — | — | {job.get('status', 'Skipped')} |")
            continue
        folder = OUTPUT / slug / f"v{job['ref'].split('/')[-1]}" / slug
        config = json.loads((folder / "cfg.json").read_text())
        assert config["seed"] == 42 and config["folds"] == slots
        assert config["backbone"] == backbone and config["tta"] == tta
        assert config["pseudo_file"] == "pseudo_r7.npy" and config["full_fit"] and config["save_weights"]
        ids = pd.read_csv(folder / "test_ids.csv", dtype={"id": str})
        pd.testing.assert_series_equal(ids.id, sample.id)
        recorded = json.loads((folder / "r7_agreement.json").read_text())
        for slot in slots:
            values = probabilities(folder / f"test_fold{slot}.npy", len(sample))
            agreement = float(np.mean(values.argmax(1) == teacher.argmax(1)))
            assert abs(agreement - recorded[str(42+slot)]) < 1e-12
            lines.append(f"| {slug} | {42+slot} | {agreement:.2%} | {'Yes' if agreement >= .90 else 'Below gate'} |")
            if agreement >= .90:
                midpoints.setdefault(FAMILY[slug], []).append(values)
    if not midpoints:
        return lines + ["", "No student passed the gate. The existing r7 exports remain available."]
    assert len(sample) == 14736
    matrices = [np.mean(seeds, axis=0, dtype=np.float64) for seeds in midpoints.values()]
    plain = np.mean([*matrices, teacher], axis=0, dtype=np.float64)
    train = pd.read_csv(RECOVERED / "meta/train_list.csv")
    source = np.bincount(train.loc[~train.is_high, "label"], minlength=10)
    source = source / source.sum()
    prior, iterations = em(plain, source)
    corrected = normalized(plain * (prior / source))
    prediction_a = export(sample, "FINAL_A.csv", plain)
    prediction_b = export(sample, "FINAL_B.csv", corrected)
    lines += ["", f"Equal-weight members are {', '.join(midpoints)} and r7. FINAL_B EM converged in {iterations} iterations; class 0 weight {(prior/source)[0]:.4f}×. It changes {int((prediction_a != prediction_b).sum())} labels versus FINAL_A."]
    pair_file = ARTIFACTS / "r7_confirmed_pairs.csv"
    has_final_c = False
    if pair_file.exists():
        pairs = pd.read_csv(pair_file)
        pair_index = {ident: i for i, ident in enumerate(sample.id)}
        test_pairs = [(pair_index[row.test_id], pair_index[row.matched_id]) for row in pairs.itertuples() if row.matched_id in pair_index]
        if test_pairs:
            dedup = corrected.copy()
            for group in groups(test_pairs):
                dedup[group] = dedup[group].mean(axis=0)
            prediction_c = export(sample, "FINAL_C.csv", dedup)
            has_final_c = True
            lines.append(f"FINAL_C changes {int((prediction_c != prediction_b).sum())} labels versus FINAL_B.")
    lines += ["", "### Ranked candidates", "",
              "1. Safe pick without prior correction. Equal family weights preserve the unadjusted decision rule. New students have no held-out score. [FINAL_A](../../an2dl-dec4/subs/FINAL_A.csv)",
              "2. EM pick. FINAL_B estimates priors from the final blend. Class 0 is sensitive to calibration and the leaderboard favored a boost. [FINAL_B](../../an2dl-dec4/subs/FINAL_B.csv)"]
    if has_final_c:
        lines.append("3. FINAL_C adds duplicate-group smoothing. The two cosine tests can still select visually similar galaxies. [FINAL_C](../../an2dl-dec4/subs/FINAL_C.csv)")
    lines += [f"{4 if has_final_c else 3}. r7 plain reproduces all labels of the public 0.8747 blend. It is the scored reference for this round. [r7 plain](../../an2dl-dec4/subs/r7_plain.csv)",
              f"{5 if has_final_c else 4}. Half EM shifts the teacher less than full EM. It remains unscored. [r7 half EM](../../an2dl-dec4/subs/r7_em_half.csv)"]
    return lines
