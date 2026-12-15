"""Queue the two requested r7c0 commits and refresh FINAL after each result."""
import json
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from build_dec5_r7_jobs import CORRECTED_RUNS, RUNS
from collect_dec4_d1 import probabilities
from dec5_label_shift import ARTIFACTS, RECOVERED, export, normalized
from run_dec4_d1 import ACTIVE, CLI, append_report, command
from run_dec5_r7 import push

STATE = ARTIFACTS / "r7c0_jobs.json"
OUTPUT = RECOVERED / "out" / "r7c0"
CONTROL = "an2dl-r7-cnxs-s01"
ROME = ZoneInfo("Europe/Rome")


def persist(jobs):
    tmp = STATE.with_suffix(".part")
    tmp.write_text(json.dumps(jobs, indent=2) + "\n")
    tmp.replace(STATE)


def status(jobs):
    refs = [job["ref"] for job in jobs.values() if "ref" in job and not job.get("downloaded")]
    response = command([CLI[0], "tools/kaggle_overnight_status.py", *refs])
    if response.returncode:
        return None
    return json.loads(response.stdout)


def output_dir(slug, job):
    return OUTPUT / slug / ("v" + job["ref"].rsplit("/", 1)[1])


def download(slug, job):
    folder = output_dir(slug, job)
    pattern = r"test_fold\d\.npy$|test_ids\.csv$|cfg\.json$|r7_agreement\.json$|class0_share\.json$"
    response = command([*CLI, "kernels", "output", job["ref"], "-p", str(folder),
                        "--file-pattern", pattern, "-q"], 300)
    return response.returncode == 0 and (folder / slug / "r7_agreement.json").is_file()


def verified_seeds(slug, job, sample, teacher):
    normal = slug == CONTROL
    backbone, slots = (RUNS if normal else CORRECTED_RUNS)[slug]
    folder = output_dir(slug, job) / slug
    cfg = json.loads((folder / "cfg.json").read_text())
    ids = pd.read_csv(folder / "test_ids.csv", dtype={"id": str})
    pd.testing.assert_series_equal(ids.id, sample.id)
    assert cfg["seed"] == 42 and cfg["folds"] == slots and cfg["full_fit"]
    assert cfg["backbone"] == backbone and cfg["img_size"] == 320 and cfg["epochs"] == 30
    assert cfg["tta"] == (8 if normal else 16) and cfg["save_weights"]
    assert cfg["pseudo_file"] == ("pseudo_r7.npy" if normal else "pseudo_r7c0.npy")
    agreement = json.loads((folder / "r7_agreement.json").read_text())
    shares = None if normal else json.loads((folder / "class0_share.json").read_text())
    e13_cfg_path = RECOVERED / "an2dl-x-e13-cnxs320-full-pl5-s01/output/e13-cnxs320-full-pl5-s01/cfg.json"
    e13_cfg = json.loads(e13_cfg_path.read_text())
    for key in ("rot_aug", "color_aug", "blur_p", "hue_p", "sat_aug", "pedestal", "noise"):
        assert cfg[key] == e13_cfg[key]
    parts = []
    for slot in slots:
        values = probabilities(folder / f"test_fold{slot}.npy", len(sample))
        matched = float((values.argmax(1) == teacher.argmax(1)).mean())
        share = float((values.argmax(1) == 0).mean())
        seed = 42 + slot
        assert abs(matched - agreement[str(seed)]) < 1e-12
        if shares is not None:
            assert abs(share - shares[str(seed)]) < 1e-12
        parts.append((seed, values, matched, share))
    return backbone, parts


def refresh_final(jobs, completed):
    sample = pd.read_csv(ARTIFACTS / "sample_submission.csv", dtype={"id": str})
    assert len(sample) == 14736 and list(sample) == ["id", "label"] and sample.id.is_unique
    teacher = probabilities(RECOVERED / "out/teacher_r7.npy", len(sample))
    outcomes, families, run_summaries = [], {}, {}
    for slug, job in jobs.items():
        if not job.get("downloaded"):
            continue
        backbone, parts = verified_seeds(slug, job, sample, teacher)
        run_mean = np.mean([values for _, values, _, _ in parts], axis=0, dtype=np.float64)
        run_labels = run_mean.argmax(1)
        run_summaries[slug] = {"class0_share": float((run_labels == 0).mean()),
                               "agreement": float((run_labels == teacher.argmax(1)).mean())}
        if slug == CONTROL:
            class0 = np.r_[2, np.ones(9)]
            export(sample, "s01_r7_c0x2.csv", normalized(run_mean * class0))
            export(sample, "final_v1_c0x2.csv", normalized((run_mean + teacher) * class0))
        for seed, values, agreement, share in parts:
            included = agreement >= .90
            outcomes.append({"run": slug, "seed": seed, "agreement": agreement,
                             "class0_share": share, "included": included})
            if included:
                families.setdefault(backbone, []).append(values)
    lines = ["", f"### Verified outputs after {completed}", "",
             "| Run | RNG seed | Agreement with plain r7 | Predicted class 0 | Included in FINAL |",
             "|---|---:|---:|---:|---|"]
    for row in outcomes:
        reason = "Yes" if row["included"] else "Below 90% gate"
        lines.append(f"| {row['run']} | {row['seed']} | {row['agreement']:.2%} | {row['class0_share']:.2%} | {reason} |")
    for slug, summary in run_summaries.items():
        lines.append(f"The {slug} seed mean predicts class 0 on {summary['class0_share']:.2%} of the test set and agrees with plain r7 on {summary['agreement']:.2%}.")
    corrected = "an2dl-r7c0-cnxs-s23"
    if corrected in run_summaries and CONTROL in run_summaries:
        delta = run_summaries[corrected]["class0_share"] - run_summaries[CONTROL]["class0_share"]
        lines.append(f"The S23 class-0 share is {delta * 100:+.2f} percentage points relative to S01. The runs also differ in seed pair and inference TTA.")
    record = {"validated_seeds": outcomes, "seed_means": run_summaries}
    if families:
        means = {family: np.mean(seeds, axis=0, dtype=np.float64) for family, seeds in families.items()}
        plain = np.mean([teacher, *means.values()], axis=0, dtype=np.float64)
        included_runs = {row["run"] for row in outcomes if row["included"]}
        triggers = [slug for slug in CORRECTED_RUNS if slug in included_runs and run_summaries[slug]["class0_share"] >= .055]
        weight = 1.5 if triggers else 2
        boosted = normalized(plain * np.r_[weight, np.ones(9)])
        plain_labels = export(sample, "FINAL_plain.csv", plain)
        boosted_labels = export(sample, "FINAL_c0x2.csv", boosted)
        record.update(families=list(means), class0_multiplier=weight, cap_triggers=triggers,
                      label_changes=int((plain_labels != boosted_labels).sum()))
        lines.extend(["", f"Equal-weight members are plain r7 and {', '.join(means)}. Each architecture contributes its mean of accepted seeds.",
                      f"FINAL boost uses **{weight}×** and changes **{record['label_changes']}** labels relative to FINAL plain. "
                      + (f"The 5.5% cap was triggered by {', '.join(triggers)}." if triggers else "No included corrected run mean reached the 5.5% cap."),
                      "[FINAL plain](../../an2dl-dec4/subs/FINAL_plain.csv) · [FINAL with class-0 boost](../../an2dl-dec4/subs/FINAL_c0x2.csv)"])
    else:
        lines.extend(["", "No corrected student has passed validation yet. The r7 2× export remains the first pick."])
    (ARTIFACTS / "r7c0_final_selection.json").write_text(json.dumps(record, indent=2) + "\n")
    append_report(lines)
    print("\n".join(lines), flush=True)
    return bool(families)


def main():
    jobs = json.loads(STATE.read_text())
    last_report = 0
    misses = 0
    while True:
        quota = status(jobs)
        if quota is None:
            misses += 1
            if misses == 6:
                raise RuntimeError("Six consecutive Kaggle status requests failed.")
            time.sleep(50)
            continue
        misses = 0
        changed = False
        for slug, job in jobs.items():
            current = quota["statuses"].get(job.get("ref"))
            if current is None:
                continue
            if current["status"] != job["status"]:
                job["status"] = current["status"]
                persist(jobs)
                changed = True
                print(f"{slug} {job['status']}", flush=True)
            if job["status"] == "COMPLETE" and not job.get("downloaded"):
                if not download(slug, job):
                    print(f"{slug} completed, output download will be retried", flush=True)
                    continue
                try:
                    job["downloaded"] = True
                    refresh_final(jobs, slug)
                except (AssertionError, KeyError, ValueError, OSError) as exc:
                    job.pop("downloaded", None)
                    job["validation_error"] = type(exc).__name__
                    print(f"{slug} validation failed: {type(exc).__name__}", flush=True)
                persist(jobs)
                changed = True
        for slug in CORRECTED_RUNS:
            if slug in jobs or sum(job["status"] in ACTIVE for job in jobs.values()) >= 2:
                continue
            if quota["remaining_hours"] < 3.5:
                jobs[slug] = {"status": "SKIPPED_QUOTA"}
                persist(jobs)
                changed = True
                continue
            job = push(slug)
            if job is not None:
                jobs[slug] = job
                persist(jobs)
                changed = True
                append_report([f"Queued {slug} version {job['ref'].split('/')[-1]}. [Private notebook](https://www.kaggle.com/code/{job['ref'].rsplit('/', 1)[0]})"])
        now = time.time()
        if changed or now - last_report >= 1800:
            when = datetime.now(ROME).strftime("%H:%M %Z")
            states = [f"{slug} {jobs.get(slug, {}).get('status', 'waiting for a slot')}" for slug in (CONTROL, *CORRECTED_RUNS)]
            line = f"{when} · {' | '.join(states)} · {quota['remaining_hours']:.2f} GPU hours left"
            print(line, flush=True)
            append_report(["- " + line])
            last_report = now
        if len(jobs) == 1 + len(CORRECTED_RUNS) and all(job["status"] not in ACTIVE for job in jobs.values()):
            if all(job["status"] != "COMPLETE" or job.get("downloaded") or job.get("validation_error") for job in jobs.values()):
                available = refresh_final(jobs, "the final queue check")
                pick = "[FINAL with class-0 boost](../../an2dl-dec4/subs/FINAL_c0x2.csv)" if available else "[r7 with class-0 2×](../../an2dl-dec4/subs/r7_c0x2.csv)"
                append_report(["", "### Final selection", "", f"1. {pick}",
                               "2. Mohab’s public 0.8769 class-0 file, submission 59387878. [Kaggle submissions](https://www.kaggle.com/competitions/an2dl2627/submissions)",
                               "", f"Kaggle quota at collection was {quota['used_hours']:.2f} hours used and {quota['remaining_hours']:.2f} remaining. No submission was made."])
                print("Corrected r7 queue finished.", flush=True)
                break
        time.sleep(50)


if __name__ == "__main__":
    main()
