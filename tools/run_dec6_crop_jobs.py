"""Monitor prioritized crop jobs and update the equal-family blends."""
import json
import re
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from build_dec6_crop_jobs import JOBS, build
from build_dec6_multicrop import SLUG as INFERENCE, build as build_inference, passes_gate
from dec5_label_shift import ARTIFACTS, RECOVERED, REFERENCE, export, normalized, probabilities
from run_dec4_d1 import ACTIVE, CLI, append_report, command
from run_dec5_r7 import push
from run_dec5_r7c0 import CONTROL, STATE as FRAME_STATE, verified_seeds

STATE = ARTIFACTS / "crop_jobs.json"
INFERENCE_STATE = ARTIFACTS / "crop_multicrop_job.json"
OUTPUT = RECOVERED / "out" / "crop-students"
CPU_RESULTS = RECOVERED / "out" / "crop-oof" / "crop_metrics.json"
S23 = "an2dl-r7c0-cnxs-s23"
EFF, BALANCED, EFF_EXTRA = JOBS
TARGET_CLASS0 = 689


def persist(data):
    path = STATE.with_suffix(".part")
    path.write_text(json.dumps(data, indent=2) + "\n")
    path.replace(STATE)


def statuses(jobs, frames):
    refs = [job["ref"] for job in [*jobs.values(), *frames.values()] if "ref" in job and not job.get("downloaded")]
    response = command([CLI[0], "tools/kaggle_overnight_status.py", *refs])
    return None if response.returncode else json.loads(response.stdout)


def output_dir(slug, job):
    return OUTPUT / slug / ("v" + job["ref"].rsplit("/", 1)[1])


def download(slug, job):
    folder = output_dir(slug, job)
    response = command([*CLI, "kernels", "output", job["ref"], "-p", str(folder), "--file-pattern",
                       r"test_fold\d\.npy$|test_ids\.csv$|cfg\.json$|crop_metrics\.json$", "-q"], 300)
    return response.returncode == 0 and (folder / slug / "crop_metrics.json").is_file()


def verified_crop(slug, job, sample, teacher):
    folder = output_dir(slug, job) / slug
    cfg = json.loads((folder / "cfg.json").read_text())
    ids = pd.read_csv(folder / "test_ids.csv", dtype={"id": str})
    pd.testing.assert_series_equal(ids.id, sample.id)
    backbone, oversample, slots = JOBS[slug]
    assert cfg["backbone"] == backbone and cfg["folds"] == slots and cfg["seed"] == 42
    assert cfg["epochs"] == 30 and cfg["tta"] == 16 and cfg["save_weights"] and cfg["full_fit"]
    assert cfg["crop_fraction"] == job["crop"] and not cfg["fullframe_test"]
    assert cfg["oversample_labels"] == ([0, 4] if oversample else [])
    assert cfg["pseudo_file"] == "/kaggle/working/pseudo_best_c0x2.npy"
    saved = json.loads((folder / "crop_metrics.json").read_text())
    log = (folder.parent / f"{slug}.log").read_text()
    assert "worker exit codes [0, 0]" in log
    assert not re.search(r"Traceback \(|(?:Runtime|Memory|Value|Assertion|ModuleNotFound|FileNotFound)Error|CUDA out of memory|workers failed", log, re.I)
    for gpu, slot in enumerate(slots):
        epochs = re.findall(rf"\[gpu{gpu}\] f{slot} epoch=(\d+)", log)
        assert {int(epoch) for epoch in epochs} == set(range(30)) and f"[gpu{gpu}] done" in log
    parts = [probabilities(folder / f"test_fold{k}.npy", len(sample)) for k in slots]
    mean = np.mean(parts, axis=0, dtype=np.float64)
    summaries = []
    for key, matrix in zip([*(str(42 + slot) for slot in slots), "mean"], [*parts, mean]):
        labels = matrix.argmax(1)
        share = float((labels == 0).mean())
        agreement = float((labels == teacher.argmax(1)).mean())
        assert abs(share - saved[key]["class0_share"]) < 1e-12
        assert abs(agreement - saved[key]["agreement"]) < 1e-12
        summaries.append({"seed": key, "class0_share": share, "agreement": agreement})
    return mean, summaries


def match_class0(probabilities, target):
    other = probabilities[:, 1:].max(axis=1)
    p0 = probabilities[:, 0]
    thresholds = np.full(len(p0), np.inf)
    np.divide(other, p0, out=thresholds, where=p0 > 0)
    ordered = np.sort(thresholds)
    lo, hi = max(.5, ordered[target-1]), min(3., ordered[target])
    if lo > hi:
        raise ValueError(f"Cannot reach {target} class-0 rows with a multiplier in [0.5, 3].")
    multiplier = float(lo + (hi-lo)/2)
    adjusted = normalized(probabilities * np.r_[multiplier, np.ones(9)])
    if int((adjusted.argmax(1) == 0).sum()) != target:
        raise ValueError("Class-0 thresholds tie at the requested count or bound.")
    return multiplier, adjusted


def match_export(sample, reference, filename, values):
    multiplier, adjusted = match_class0(values, TARGET_CLASS0)
    predicted = export(sample, filename, adjusted)
    return {"multiplier": multiplier, "class0_count": int((predicted == 0).sum()),
            "class0_share": float((predicted == 0).mean()),
            "diff_vs_0.8787": int((predicted != reference.label.to_numpy()).sum())}


def refresh(jobs, frames, inference=None):
    sample = pd.read_csv(ARTIFACTS / "sample_submission.csv", dtype={"id": str})
    assert len(sample) == 14736 and list(sample) == ["id", "label"] and sample.id.is_unique
    reference = pd.read_csv(REFERENCE / "59401409.raw", dtype={"id": str})
    pd.testing.assert_series_equal(reference.id, sample.id)
    assert reference.label.between(0, 9).all() and reference.label.eq(0).sum() == TARGET_CLASS0
    teacher = probabilities(RECOVERED / "out/teacher_best.npy", len(sample))
    teacher_r7 = probabilities(RECOVERED / "out/teacher_r7.npy", len(sample))
    full_parts = [teacher]
    full_members = ["teacher r8"]
    for slug in (CONTROL, S23):
        if frames.get(slug, {}).get("downloaded"):
            _, parts = verified_seeds(slug, frames[slug], sample, teacher_r7)
            valid = [p for _, p, agreement, _ in parts if agreement >= .90]
            if valid:
                full_parts.append(np.mean(valid, axis=0, dtype=np.float64))
                full_members.append(slug)
    means, details = {}, {}
    for slug in JOBS:
        if jobs.get(slug, {}).get("downloaded"):
            means[slug], details[slug] = verified_crop(slug, jobs[slug], sample, teacher)
    used_multicrop = inference is not None and inference.get("downloaded")
    if used_multicrop:
        folder = output_dir(INFERENCE, inference) / "multicrop"
        ids = pd.read_csv(folder / "test_ids.csv", dtype={"id": str})
        pd.testing.assert_series_equal(ids.id, sample.id)
        manifest = json.loads((folder / "multicrop_manifest.json").read_text())
        assert manifest == {slug: JOBS[slug][2] for slug in means}
        for slug, slots in manifest.items():
            means[slug] = np.mean([probabilities(folder / slug / f"test_fold{slot}.npy", len(sample)) for slot in slots], axis=0, dtype=np.float64)
    assert len(full_parts) == 3, "S01 and S23 must both be verified before producing the full-frame family."
    full = np.mean(full_parts, axis=0, dtype=np.float64)
    result = {"full_members": full_members, "crop_runs": details, "used_multicrop_inference": used_multicrop, "csvs": {}}
    full_record = match_export(sample, reference, "full_family_match.csv", full)
    result["csvs"]["full_family_match.csv"] = full_record
    if not means:
        (ARTIFACTS / "crop_blend_selection.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)
        return False

    crop_families = {}
    efficient_parts = [means[slug] for slug in (EFF, EFF_EXTRA) if slug in means]
    if efficient_parts:
        crop_families["EfficientNetV2-M"] = np.mean(efficient_parts, axis=0, dtype=np.float64)
    if BALANCED in means:
        crop_families["ConvNeXt-S balanced crop"] = means[BALANCED]
        result["csvs"]["cnxs_crop_balanced_match.csv"] = match_export(sample, reference, "cnxs_crop_balanced_match.csv", means[BALANCED])
    crop_mean = np.mean(list(crop_families.values()), axis=0, dtype=np.float64)
    plain = (full + crop_mean) / 2
    combined = match_export(sample, reference, "blend_fullcrop_match.csv", plain)
    result["csvs"]["blend_fullcrop_match.csv"] = combined
    if BALANCED in means and EFF in means:
        standalone = pd.read_csv(RECOVERED / "subs/effv2m_crop_match.csv", dtype={"id": str})
        pd.testing.assert_series_equal(standalone.id, sample.id)
        full_div = (teacher + np.mean(full_parts[1:], axis=0, dtype=np.float64)) / 2
        for name, crop_weight in (("FINAL_div.csv", .5), ("FINAL_div60.csv", .6)):
            mixture = (1 - crop_weight) * full_div + crop_weight * crop_mean
            data = match_export(sample, reference, name, mixture)
            labels_out = pd.read_csv(RECOVERED / "subs" / name).label
            data["diff_vs_effv2m_crop_match"] = int(labels_out.ne(standalone.label).sum())
            data["crop_weight"] = crop_weight
            result["csvs"][name] = data
    (ARTIFACTS / "crop_blend_selection.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = ["", "### Current 50/50 full-frame and crop blend", "",
             f"The full-frame side averages {', '.join(full_members)}. The crop side averages {', '.join(crop_families)}.",
             "", "| Crop run | RNG seed | Class-0 share | Agreement with teacher r8 |", "|---|---:|---:|---:|"]
    for slug, rows in details.items():
        lines.extend(f"| {slug} | {r['seed']} | {r['class0_share']:.2%} | {r['agreement']:.2%} |" for r in rows)
    if used_multicrop:
        lines += ["", "The raw seed metrics above measure crop-only inference. The final blends use the saved-weight full-frame plus crop outputs."]
    lines += ["", f"The combined blend uses one class-0 multiplier of **{combined['multiplier']:.8f}×**, giving **{combined['class0_count']}** class-0 rows ({combined['class0_share']:.5%}). It differs from the scored reference on {combined['diff_vs_0.8787']} labels.",
              "[Matched full/crop blend](../../an2dl-dec4/subs/blend_fullcrop_match.csv)"]
    for name in ("cnxs_crop_balanced_match.csv", "FINAL_div.csv", "FINAL_div60.csv"):
        if name in result["csvs"]:
            row = result["csvs"][name]
            extra = f" and {row['diff_vs_effv2m_crop_match']} versus standalone EfficientNet crop" if "diff_vs_effv2m_crop_match" in row else ""
            lines.append(f"[{' '.join(name.removesuffix('.csv').split('_'))}](../../an2dl-dec4/subs/{name}) uses **{row['multiplier']:.8f}×**, exactly 689 class-0 rows, and changes {row['diff_vs_0.8787']} labels versus 0.8787{extra}.")
    append_report(lines)
    print("\n".join(lines), flush=True)
    return True


def main():
    jobs = json.loads(STATE.read_text())
    inference = json.loads(INFERENCE_STATE.read_text()) if INFERENCE_STATE.exists() else None
    previous_key = None
    last_report = 0
    misses = 0
    while True:
        frames = json.loads(FRAME_STATE.read_text())
        quota = statuses(jobs if inference is None else {**jobs, INFERENCE: inference}, frames)
        if quota is None:
            misses += 1
            if misses == 6:
                raise RuntimeError("Six consecutive Kaggle status requests failed.")
            time.sleep(50)
            continue
        misses = 0
        cpu = json.loads(CPU_RESULTS.read_text()) if CPU_RESULTS.exists() else {}
        for slug, job in jobs.items():
            current = quota["statuses"].get(job.get("ref"))
            if current is None:
                continue
            if current["status"] != job["status"]:
                print(f"{slug} {current['status']}", flush=True)
                job["status"] = current["status"]
                persist(jobs)
            if job["status"] == "COMPLETE" and not job.get("downloaded") and download(slug, job):
                job["downloaded"] = True
                persist(jobs)

        active = sum(result["status"] in ACTIVE for result in quota["statuses"].values())
        for slug in JOBS:
            if slug in jobs or active >= 2:
                continue
            if quota["remaining_hours"] < 3.5:
                jobs[slug] = {"status": "SKIPPED_QUOTA"}
                persist(jobs)
                continue
            fraction = .75 if slug == EFF_EXTRA else cpu.get("crop_fraction", .75)
            build(slug, fraction)
            job = push(slug)
            if job is None:
                break
            job["crop"] = fraction
            jobs[slug] = job
            persist(jobs)
            active += 1
            append_report([f"Queued {slug} at {fraction:.0%}. [Private notebook](https://www.kaggle.com/code/{job['ref'].rsplit('/',1)[0]})"])
            print(job["ref"], "queued", flush=True)

        training_finished = len(jobs) == len(JOBS) and all(j["status"] not in ACTIVE for j in jobs.values()) and all(j["status"] != "COMPLETE" or j.get("downloaded") for j in jobs.values())
        finished_runs = {slug: JOBS[slug][2] for slug, job in jobs.items() if job.get("downloaded")}
        wants_multicrop = passes_gate(cpu) and bool(finished_runs)
        if training_finished and wants_multicrop and inference is None and active < 2:
            if quota["remaining_hours"] < 3.5:
                inference = {"status": "SKIPPED_QUOTA"}
            else:
                build_inference(finished_runs)
                inference = push(INFERENCE)
            if inference is not None:
                INFERENCE_STATE.write_text(json.dumps(inference, indent=2) + "\n")
                print(f"Saved-weight multi-crop inference {inference['status']}", flush=True)
        if inference is not None and "ref" in inference and not inference.get("downloaded"):
            update = quota["statuses"].get(inference["ref"])
            if update is not None:
                inference["status"] = update["status"]
                if inference["status"] == "COMPLETE":
                    folder = output_dir(INFERENCE, inference)
                    response = command([*CLI, "kernels", "output", inference["ref"], "-p", str(folder), "-q"], 300)
                    if not response.returncode and (folder / "multicrop" / "multicrop_manifest.json").is_file():
                        inference["downloaded"] = True
                INFERENCE_STATE.write_text(json.dumps(inference, indent=2) + "\n")

        current_key = (tuple(k for k, v in jobs.items() if v.get("downloaded")),
                       tuple(k for k, v in frames.items() if v.get("downloaded")), bool(cpu), bool(inference and inference.get("downloaded")))
        if current_key != previous_key:
            available = refresh(jobs, frames, inference)
            previous_key = current_key
        now = time.time()
        if now-last_report >= 1800:
            when = datetime.now(ZoneInfo("Europe/Rome")).strftime("%H:%M %Z")
            names = [f"S23 {frames[S23]['status']}"] + [f"{slug} {jobs.get(slug, {}).get('status', 'waiting')}" for slug in JOBS]
            if inference is not None:
                names.append(f"multi-crop inference {inference['status']}")
            line = f"{when} · {' | '.join(names)} · {quota['remaining_hours']:.2f} GPU hours left"
            print(line, flush=True)
            append_report(["- " + line])
            last_report = now
        inference_finished = not wants_multicrop or (inference is not None and inference["status"] not in ACTIVE and (inference["status"] != "COMPLETE" or inference.get("downloaded")))
        if cpu and training_finished and inference_finished and frames[S23]["status"] not in ACTIVE:
            shortlist = ["", "### Ranked candidates", ""]
            if available and all(jobs.get(slug, {}).get("downloaded") for slug in (EFF, BALANCED)):
                shortlist += ["1. [Equal-family diversity blend](../../an2dl-dec4/subs/FINAL_div.csv)",
                              "2. [Crop-weighted diversity blend](../../an2dl-dec4/subs/FINAL_div60.csv)",
                              "3. Mohab’s scored 0.8787 file is the hedge. [Kaggle submissions](https://www.kaggle.com/competitions/an2dl2627/submissions)"]
            else:
                shortlist += ["1. [Class-0-matched full-frame](../../an2dl-dec4/subs/full_family_match.csv)",
                              "2. Mohab’s scored class-0 file is the hedge. [Kaggle submissions](https://www.kaggle.com/competitions/an2dl2627/submissions)"]
            if wants_multicrop:
                shortlist.append(f"Saved-weight multi-crop inference status is {inference['status']}.")
            else:
                shortlist.append("The honest 100%+75% OOF gate did not trigger a saved-weight inference run.")
            shortlist.append("No submission was made.")
            append_report(shortlist)
            print("Crop queue finished.", flush=True)
            return
        time.sleep(50)


if __name__ == "__main__":
    main()
