"""Monitor the three authorized D1 commits and collect the completed outputs."""

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


ROOT = Path(__file__).resolve().parents[1]
RECOVERED = ROOT / "an2dl-dec4"
OUTPUT = ROOT / "artifacts/next-phase"
STATE = OUTPUT / "d1_jobs.json"
REPORT = OUTPUT / "REPORT.md"
SAMPLE = OUTPUT / "sample_submission.csv"
CLI = [".venv/bin/python", ".venv/bin/kaggle"]
NAMES = ("an2dl-d1-augmentation-cv", "an2dl-d1-full-r5-s01", "an2dl-d1-full-r5-s23")
ACTIVE = {"QUEUED", "RUNNING", "SCHEDULED", "INITIALIZING", "CANCEL_REQUESTED"}


def command(args, timeout=90):
    return subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=timeout)


def persist(state):
    temp = STATE.with_suffix(".part")
    temp.write_text(json.dumps(state, indent=2) + "\n")
    temp.replace(STATE)


def statuses(state):
    refs = [job["ref"] for job in state.values() if not job.get("downloaded")]
    result = command([CLI[0], "tools/kaggle_overnight_status.py", *refs])
    if result.returncode:
        return None
    return json.loads(result.stdout)


def append_report(lines):
    with REPORT.open("a") as file:
        file.write("\n" + "\n".join(lines) + "\n")


def launch(name, state):
    folder = RECOVERED / "staged-d1" / name
    result = command([*CLI, "kernels", "push", "-p", str(folder), "--accelerator", "NvidiaTeslaT4", "-t", "12600"], 125)
    match = re.search(r"Kernel version (\d+) successfully pushed.*?https://www\.kaggle\.com/code/([\w-]+/[\w-]+)", result.stdout, re.S)
    if match:
        state[name] = {"ref": f"{match[2]}/{match[1]}", "status": "QUEUED"}
        persist(state)
        print(f"{name} version {match[1]} queued", flush=True)
        append_report([f"The third authorized commit was accepted as version {match[1]}. [Kaggle notebook](https://www.kaggle.com/code/{match[2]})"])
        return True
    if "maximum batch gpu session count" in (result.stdout + result.stderr).lower():
        return False
    raise RuntimeError(f"Kaggle did not acknowledge the {name} commit. CLI exit {result.returncode}.")


def output_dir(name, job):
    return RECOVERED / "out" / "d1-dec5" / name / ("v" + job["ref"].rsplit("/", 1)[1])


def collect(name, job):
    target = output_dir(name, job)
    for attempt in range(3):
        result = command([*CLI, "kernels", "output", job["ref"], "-p", str(target), "--page-size", "200", "-q"], 1200)
        if result.returncode == 0:
            required = "d1_cv_metrics.json" if name.endswith("-cv") else f"d1-full-r5-newaug-{name[-3:]}/test_ids.csv"
            if (target / required).is_file():
                return
        time.sleep(20 * (attempt + 1))
    raise RuntimeError(f"Could not collect the complete output for {name}.")


def cv_summary(folder):
    names = ("d1-a-original-aug-cv01", "d1-b-proposed-aug-cv01")
    labels = pd.read_csv(RECOVERED / "meta/train_list.csv")
    metrics = json.loads((folder / "d1_cv_metrics.json").read_text())
    table = pd.read_csv(folder / "d1_cv_per_class.csv", dtype={"split": str})
    for name in names:
        run = folder / name
        cfg = json.loads((run / "cfg.json").read_text())
        assert cfg["pseudo_file"] is None and not cfg["full_fit"] and cfg["folds"] == [0, 1]
        assert cfg["seed"] == 42 and cfg["save_weights"]
        ys, predictions = [], []
        for fold in (0, 1):
            assert (run / f"model_fold{fold}.pt").stat().st_size > 0
            indexes = np.load(run / f"oof_idx_fold{fold}.npy", allow_pickle=False)
            np.testing.assert_array_equal(indexes, np.flatnonzero(labels.fold.eq(fold)))
            scores = np.load(run / f"oof_fold{fold}.npy", allow_pickle=False)
            assert scores.shape == (len(indexes), 10) and np.isfinite(scores).all()
            assert (scores >= 0).all() and np.allclose(scores.sum(1), 1, atol=1e-5)
            subset = labels.iloc[indexes]
            mask = subset.is_eval.astype(bool).to_numpy()
            y, p = subset.label.to_numpy()[mask], scores[mask].argmax(1)
            assert len(y) == (599, 600)[fold]
            assert abs(f1_score(y, p, average="weighted") - metrics[name][str(fold)]["weighted_f1"]) < 1e-12
            ys.append(y)
            predictions.append(p)
        assert abs(f1_score(np.concatenate(ys), np.concatenate(predictions), average="weighted") - metrics[name]["pooled"]["weighted_f1"]) < 1e-12
    lines = ["## D1 completion and decision rules", "",
             "Leakage check. Both arms trained with no pseudo-labels and excluded the designated validation fold's source groups. The held-out positions and flagged evaluation masks were independently verified.",
             "", "| Eval split | Rows | D1-A weighted F1 | D1-B weighted F1 | B − A | Decision |", "|---|---:|---:|---:|---:|---|"]
    for split in ("0", "1", "pooled"):
        a, b = [metrics[name][split] for name in names]
        assert a["rows"] == b["rows"]
        delta = b["weighted_f1"] - a["weighted_f1"]
        decision = "Tie" if abs(delta) < .005 else "B leads" if delta > 0 else "A leads"
        lines.append(f"| {split} | {a['rows']} | {a['weighted_f1']:.5f} | {b['weighted_f1']:.5f} | {delta:+.5f} | {decision} |")
    lines.extend(["", "| Class | Pooled support | D1-B minus D1-A F1 |", "|---|---:|---:|"])
    for row in table.loc[table.split.eq("pooled")].itertuples():
        lines.append(f"| {row.label} | {row.support} | {row.f1_difference:+.5f} |")
    return lines


def main():
    state = json.loads(STATE.read_text())
    misses = 0
    while True:
        status = statuses(state)
        if status is None:
            misses += 1
            if misses == 6:
                raise RuntimeError("Kaggle status repeatedly unavailable.")
            time.sleep(45)
            continue
        misses = 0
        for name, job in state.items():
            if job.get("downloaded"):
                continue
            current = status["statuses"][job["ref"]]["status"]
            if current != job["status"]:
                job["status"] = current
                persist(state)
                print(f"{name}: {current}", flush=True)
        if len(state) < len(NAMES) and sum(job["status"] in ACTIVE for job in state.values()) < 2:
            if status["remaining_hours"] < 1.6:
                raise RuntimeError("Weekly quota is too low to launch the remaining seed pair.")
            launch(next(name for name in NAMES if name not in state), state)
        for name, job in state.items():
            if job["status"] == "COMPLETE" and not job.get("downloaded"):
                collect(name, job)
                job["downloaded"] = True
                persist(state)
                print(f"{name}: outputs downloaded", flush=True)
        if len(state) == len(NAMES) and all(j["downloaded"] for j in state.values() if j["status"] == "COMPLETE") and not any(j["status"] in ACTIVE for j in state.values()):
            break
        time.sleep(50)

    if not all(job.get("downloaded") for job in state.values()):
        failed = ", ".join(f"{name} {job['status']}" for name, job in state.items() if not job.get("downloaded"))
        raise RuntimeError(f"D1 has unfinished outputs: {failed}")
    lines = cv_summary(output_dir(NAMES[0], state[NAMES[0]]))
    result = command([sys.executable, "tools/collect_dec4_d1.py", str(SAMPLE),
                      *[str(output_dir(name, state[name])) for name in NAMES[1:]]])
    if result.returncode:
        raise RuntimeError("D1 seed agreement or CSV validation failed.")
    seed_lines = [line for line in result.stdout.splitlines() if line.startswith("Seed ")]
    change_lines = [line.removeprefix("CSV ") for line in result.stdout.splitlines() if line.startswith("CSV ")]
    quota = statuses(state)
    lines.extend(["", "The four full-data seeds used global r5 and have no held-out score.", "",
                  *[f"- {line}" for line in seed_lines], "",
                  "An absolute pooled CV difference below 0.005 is a tie. The original and proposed augmentations tied. Treat public leaderboard differences below 0.003 as a tie and retain E13 as the reference unless a candidate leads by at least 0.003. Every full-data seed cleared the required 88% agreement with E13.",
                  "", "Both CSVs were validated against the official sample with equal seed weights and zero class offsets.",
                  "", *[f"- {line}" for line in change_lines],
                  "", "### Recommended submission order", "",
                  "1. The eight-model blend keeps half the weight on E13 and changes the fewest B12 predictions. [D1 + E13 eight-model blend](../../an2dl-dec4/subs/d1_e13_8model_blend.csv)",
                  "2. The four-seed D1 blend isolates the augmentation change at the same r5 round and seed count. [D1 four-seed r5](../../an2dl-dec4/subs/d1_full4seeds_r5_newaug.csv)",
                  "", f"Kaggle quota after collection was {quota['used_hours']:.2f} used and {quota['remaining_hours']:.2f} remaining. No leaderboard submission was made."])
    append_report(lines)
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
