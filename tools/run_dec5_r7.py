"""Monitor the authorized r7 Kaggle queue and collect versioned outputs."""
import json
import re
import sys
import time

import numpy as np
import pandas as pd

from build_dec5_r7_jobs import ROTATION, RUNS, students
from collect_dec5_r7 import OUTPUT, collect
from dec5_label_shift import ARTIFACTS, CV_ARM, RECOVERED
from run_dec4_d1 import ACTIVE, CLI, append_report, command
from dec5_rotation_benchmark import summarize

STATE = ARTIFACTS / "r7_jobs.json"
OWNER = "youssefrabie22"
STUDENT_TIMEOUT = 12600


def persist(data):
    temporary = STATE.with_suffix(".part")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(STATE)


def status(jobs):
    refs = [job["ref"] for job in jobs.values() if "ref" in job and not job.get("downloaded")]
    for _ in range(5):
        result = command([CLI[0], "tools/kaggle_overnight_status.py", *refs])
        if not result.returncode:
            return json.loads(result.stdout)
        time.sleep(20)
    raise RuntimeError("Kaggle status repeatedly unavailable")


def push(slug):
    folder = RECOVERED / "staged-r7" / slug
    cmd = [*CLI, "kernels", "push", "-p", str(folder), "--accelerator", "NvidiaTeslaT4", "-t", str(STUDENT_TIMEOUT)]
    result = command(cmd, 125)
    output = result.stdout + result.stderr
    if "maximum batch gpu session count" in output.lower():
        return None
    match = re.search(r"Kernel version (\d+) successfully pushed", output)
    if not match:
        raise RuntimeError(f"No successful upload acknowledgment for {slug}, exit {result.returncode}")
    return {"ref": f"{OWNER}/{slug}/{match[1]}", "status": "QUEUED"}


def get_output(slug, job):
    folder = OUTPUT / slug / f"v{job['ref'].split('/')[-1]}"
    pattern = r"rotation_fold[01]\.(npy|csv)$|rotation_metrics\.json$" if slug == ROTATION else r"test_fold\d\.npy$|test_ids\.csv$|cfg\.json$|r7_agreement\.json$"
    marker = folder / ("rotation_metrics.json" if slug == ROTATION else f"{slug}/r7_agreement.json")
    for _ in range(3):
        result = command([*CLI, "kernels", "output", job["ref"], "-p", str(folder), "--file-pattern", pattern, "-q"], 300)
        if not result.returncode and marker.is_file():
            return folder
        time.sleep(25)
    raise RuntimeError(f"Could not collect {job['ref']}")


def update(jobs):
    quota = status(jobs)
    for slug, job in jobs.items():
        if job.get("downloaded") or "ref" not in job:
            continue
        now = quota["statuses"][job["ref"]]["status"]
        if now != job["status"]:
            job["status"] = now
            persist(jobs)
            print(f"{job['ref']} {now}", flush=True)
        if now == "COMPLETE":
            get_output(slug, job)
            job["downloaded"] = True
            persist(jobs)
            print(f"{job['ref']} downloaded", flush=True)
    return quota


def verify_tta(folder, cpu=False):
    expected = json.loads((folder / "rotation_metrics.json").read_text())
    actual = summarize(folder)
    assert expected["winner"] == actual["winner"]
    labels = pd.read_csv(RECOVERED / "meta/train_list.csv")
    comparison = []
    for fold in (0, 1):
        ids = np.load(CV_ARM / f"oof_idx_fold{fold}.npy", allow_pickle=False)
        held = labels.iloc[ids]
        mask = held.is_eval.astype(bool).to_numpy()
        saved_ids = pd.read_csv(folder / f"rotation_fold{fold}.csv")
        pd.testing.assert_frame_equal(saved_ids, held.loc[mask, ["id", "label"]].reset_index(drop=True))
        reference = np.load(CV_ARM / f"oof_fold{fold}.npy", allow_pickle=False)[mask]
        got = np.load(folder / f"rotation_fold{fold}.npy", allow_pickle=False)[0]
        comparison.extend(got.argmax(1) == reference.argmax(1))
    parity = np.mean(comparison)
    if parity < .999:
        raise RuntimeError(f"Reproduced D8 agreement {parity:.3%}; investigate before launching students.")
    scores = actual["scores"]
    lines = ["", "## Phase 3 — Rotation TTA", "",
             f"Both frozen D1-A models excluded their validation groups and trained without pseudo-labels. The rerun reproduces {parity:.2%} of stored D8 argmax labels on the same 1,199 flagged rows.",
             "", "| Views | Pooled weighted F1 | Per-class F1 (0–9) |", "|---|---:|---|"]
    if cpu:
        lines[3] = "The Kaggle benchmark was still unavailable. On the same 1,199 flagged rows, D8 uses the saved AMP probabilities, and the extra views were computed in FP32 on CPU. Both frozen D1-A models excluded their validation groups and trained without pseudo-labels."
    for count, values in scores.items():
        np.testing.assert_allclose(values["per_class_f1"], expected["scores"][str(count)]["per_class_f1"])
        assert abs(values["weighted_f1"] - expected["scores"][str(count)]["weighted_f1"]) < 1e-12
        per_class = ", ".join(f"{value:.4f}" for value in values["per_class_f1"])
        lines.append(f"| {count} | {values['weighted_f1']:.5f} | {per_class} |")
    lines += ["", f"Selected **{actual['winner']} views**. Extra views require at least +0.003 pooled weighted F1 with every class within 0.01 of D8 F1.", ""]
    append_report(lines)
    print("\n".join(lines), flush=True)
    return actual["winner"]


def main():
    jobs = json.loads(STATE.read_text())
    cpu_dir = OUTPUT / "rotation-cpu"
    cpu = False
    while not jobs[ROTATION].get("downloaded"):
        update(jobs)
        if (cpu_dir / "rotation_metrics.json").exists() and not jobs[ROTATION].get("downloaded"):
            cpu = True
            break
        if not jobs[ROTATION].get("downloaded"):
            time.sleep(50)
    rotation_dir = OUTPUT / ROTATION / f"v{jobs[ROTATION]['ref'].split('/')[-1]}"
    tta = verify_tta(cpu_dir if cpu else rotation_dir, cpu=cpu)
    students(tta)
    quota = status(jobs)
    append_report(["", "## Phase 4 — r7 students", "",
                   f"Before launching the sweep Kaggle reported {quota['remaining_hours']:.2f} GPU hours free, {quota['used_hours']:.2f} used, and {quota['reserved_hours']:.2f} reserved.",
                   "The four notebooks have 3.5-hour time limits, for a 14-hour maximum across student jobs. They use the original E13 augmentation, unchanged sharpened r7, all 3,995 cleaned rows, and saved EMA weights."])
    print(f"Before student launch: {quota['remaining_hours']:.2f} h remaining", flush=True)
    while True:
        quota = update(jobs)
        active = sum(job["status"] in ACTIVE for job in jobs.values())
        for slug in RUNS:
            if slug in jobs:
                continue
            if active >= 2:
                break
            if quota["remaining_hours"] < STUDENT_TIMEOUT / 3600:
                jobs[slug] = {"status": "Skipped due to quota"}
                persist(jobs)
                continue
            job = push(slug)
            if job is None:
                break
            jobs[slug] = job
            persist(jobs)
            active += 1
            url = f"https://www.kaggle.com/code/{job['ref'].rsplit('/', 1)[0]}"
            append_report([f"- {slug} v{job['ref'].split('/')[-1]}. [Kaggle notebook]({url})"])
            print(job["ref"], "queued", flush=True)
        if len(jobs) == 1 + len(RUNS) and not any(jobs[slug]["status"] in ACTIVE for slug in RUNS):
            break
        time.sleep(50)

    if not (ARTIFACTS / "r7_duplicate_complete").exists():
        print("Awaiting the CPU duplicate audit before final export", flush=True)
        while not (ARTIFACTS / "r7_duplicate_complete").exists():
            time.sleep(50)
    quota = status(jobs)
    lines = ["", "## Phase 5 — Final blends", "", *collect(jobs, tta),
             "", f"Kaggle quota after collection was {quota['used_hours']:.2f} hours used and {quota['remaining_hours']:.2f} remaining. No submission was made."]
    append_report(lines)
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
