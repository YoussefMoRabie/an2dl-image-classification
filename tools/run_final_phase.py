"""Launch private final-phase jobs, audit their outputs, and stage submissions."""

import argparse
import json
import re
import subprocess
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from build_final_phase import INVESTMENT, LABELS, OUT, build
from build_notebooks import OWNER, ROOT
from final_phase_blends import SOURCE, save_candidate
from investment_inputs import SAMPLE, checked_probs, digest
from run_cv_study import CLI
from src.an2dl import select_hard_pseudo, validate_submission


REPORT = OUT / "REPORT.md"
STATE = OUT / "jobs.json"
DECISION = OUT / "clean_decision.json"
ACTIVE = {"QUEUED", "RUNNING", "CANCEL_REQUESTED", "SCHEDULED", "INITIALIZING"}


def quota(ref=None):
    cmd = [CLI[0], "tools/kaggle_overnight_status.py"]
    if ref:
        cmd.append(ref)
    for attempt in range(4):
        try:
            result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True, timeout=45)
            return json.loads(result.stdout)
        except (subprocess.SubprocessError, json.JSONDecodeError):
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))


def save_state(state):
    temp = STATE.with_suffix(".part")
    temp.write_text(json.dumps(state, indent=2) + "\n")
    temp.replace(STATE)


def report(lines, stats, heading):
    body = "\n".join(lines)
    with REPORT.open("a") as file:
        file.write(f"\n## {heading}\n\n{body}\n\n"
                   f"Kaggle GPU quota at this check was **{stats['used_hours']:.2f} used and "
                   f"{stats['remaining_hours']:.2f} remaining**.\n")
    print(f"{heading}\n{body}", flush=True)


def launch(phase, folder, state, min_hours, max_seconds=39600):
    while True:
        stats = quota()
        if stats["remaining_hours"] < min_hours:
            return None
        result = subprocess.run([*CLI, "kernels", "push", "-p", str(folder), "--accelerator", "NvidiaTeslaT4",
                                 "-t", str(max_seconds)], cwd=ROOT, capture_output=True, text=True, timeout=120)
        match = re.search(r"Kernel version (\d+) successfully pushed.*?https://www\.kaggle\.com/code/([\w-]+/[\w-]+)",
                          result.stdout, flags=re.DOTALL)
        if match:
            ref = f"{match[2]}/{match[1]}"
            state[phase] = {"ref": ref, "status": "QUEUED"}
            save_state(state)
            report([f"[Private dual-T4 notebook](https://www.kaggle.com/code/{match[2]}) version {match[1]} committed."],
                   stats, f"{phase.title()} launch")
            return ref
        if "maximum batch gpu session count" not in (result.stdout + result.stderr).lower():
            raise RuntimeError(f"Kaggle rejected {phase} commit (CLI exit {result.returncode}).")
        time.sleep(55)


def collect(ref, phase, state):
    previous = None
    while True:
        stats = quota(ref)
        current = stats["statuses"][ref]["status"]
        if current != previous:
            print(f"{phase} {current} | {stats['remaining_hours']:.2f} hours remaining", flush=True)
            state[phase]["status"] = current
            save_state(state)
            previous = current
        if current == "COMPLETE":
            folder = OUT / "kaggle" / phase
            subprocess.run([*CLI, "kernels", "output", ref, "-p", str(folder), "--page-size", "200", "-q"],
                           cwd=ROOT, check=True, timeout=180)
            return folder, stats
        if current not in ACTIVE:
            report([f"Kaggle returned **{current}** for commit {ref}."], stats, f"{phase.title()} ended")
            return None, stats
        time.sleep(50)


def read_test(folder, metrics, name):
    sample_ids = pd.read_csv(folder / "test_ids.csv", dtype=str).id
    pd.testing.assert_series_equal(sample_ids, SAMPLE.id)
    path = folder / "test_dihedral8.npy"
    assert digest(path) == metrics["test_sha256"]
    values = checked_probs(np.load(path, allow_pickle=False))
    file = folder / f"submission_{name}.csv"
    assert validate_submission(file, SAMPLE, include_label_counts=False) == metrics["submission"]
    np.testing.assert_array_equal(pd.read_csv(file).label, values.argmax(1))
    return values


def comparison_outputs(folder, stats):
    result = json.loads((folder / "metrics.json").read_text())
    audit = json.loads((LABELS / "audit.json").read_text())
    v1 = pd.read_csv(LABELS / "V1.csv", dtype={"id": str})
    expected = v1.loc[v1.fold.eq(0), ["id", "label"]].reset_index(drop=True)
    baseline = audit["oof"]["H2 fold 0 V1"]["weighted_f1"]
    scores = {}
    lines = [f"The existing H2 fold-0 model scored **{baseline:.5f}** weighted F1 on the same {len(expected)} V1 holdout rows.",
             "", "| Variant | Training rows | Clean fold-0 dihedral8 weighted F1 |", "|---|---:|---:|"]
    for name, metrics in result.items():
        if metrics.get("collapse") or metrics["exit_code"]:
            lines.append(f"| {name} | — | Excluded after worker failure or collapse |")
            continue
        assert metrics["epochs"] == 22
        held = pd.read_csv(folder / name / "held_dihedral8.csv", dtype={"id": str})
        pd.testing.assert_frame_equal(held[["id", "label"]], expected)
        probs = held[[f"p{i}" for i in range(10)]].to_numpy()
        score = f1_score(held.label, probs.argmax(1), average="weighted")
        assert abs(score - metrics["validation"]["weighted_f1"]) < 1e-12
        save_candidate(f"CLEAN_{name}_fold0", read_test(folder / name, metrics, name))
        scores[name] = score
        lines.append(f"| [{name}](submissions/submission_CLEAN_{name}_fold0.csv) | {metrics['training_rows']} | {score:.5f} |")
    minimum = round(baseline, 4) + .005
    complete = set(result) == set(scores) and "V1" in scores
    alternative = next((name for name in scores if name != "V1"), None)
    winner = None
    if complete and max(scores.values()) >= minimum:
        winner = alternative if alternative and scores[alternative] - scores["V1"] >= .005 else "V1"
    if winner:
        lines.extend(["", f"Selected **{winner}**. The alternative must beat V1 by at least 0.005 to displace it. The selected model's paired difference from the H2 reference is {scores[winner]-baseline:+.5f}."])
    elif not complete:
        lines.extend(["", "The comparison is incomplete. CLEAN remains stopped."])
    else:
        lines.extend(["", f"Neither model reached **{minimum:.4f}**, the prespecified practical threshold for a clear gain over 0.8157. CLEAN remains stopped."])
    ranked = ["BL12", "BL13"] if (OUT / "haseeb_new_audit.json").is_file() else ["BL10", "BL11"]
    if winner:
        ranked.append(f"CLEAN_{winner}_fold0")
    lines.extend(["", "### Ranked unscored candidates", "",
                  *(f"{rank}. [{name}](submissions/submission_{name}.csv)" for rank, name in enumerate(ranked, 1))])
    report(lines, stats, "Step 3 · Clean-label fold-0 comparison")
    DECISION.write_text(json.dumps(dict(winner=winner, scores=scores, baseline=baseline, minimum=minimum), indent=2) + "\n")


def pseudo_preflight(winner):
    data = pd.read_csv(LABELS / f"{winner}.csv")
    teacher = checked_probs(np.load(OUT / "BL11_test_dihedral8.npy", allow_pickle=False))
    selected = select_hard_pseudo(teacher, data.label.to_numpy(), .099,
                                  np.nextafter(5250 / len(data), np.inf), 1.5)
    assert len(selected) == 5250
    labels = teacher[selected].argmax(1)
    return dict(rows=5250, cap=1.5, cutoff=float(teacher[selected].max(1).min()),
                counts=np.bincount(labels, minlength=10).tolist())


def full_outputs(folder, stats, winner):
    result = json.loads((folder / "metrics.json").read_text())
    assert json.loads((folder / "teacher.json").read_text()) == pseudo_preflight(winner)
    accepted = []
    reference = np.load(INVESTMENT / "BL9_test_dihedral8.npy", allow_pickle=False)
    lines = [f"Trained on {winner} plus 5,250 BL11 pseudo-labels. Effective cutoff **{pseudo_preflight(winner)['cutoff']:.5f}** with class cap 1.5."]
    for name, metrics in result.items():
        if metrics.get("collapse") or metrics["exit_code"]:
            lines.append(f"- {name} failed or triggered the collapse guard.")
            continue
        assert metrics["epochs"] == 22
        probabilities = read_test(folder / name, metrics, name)
        agreement = float(np.mean(probabilities.argmax(1) == reference.argmax(1)))
        assert abs(agreement-metrics["agreement"]) < 1e-12 and metrics["accepted"] == (agreement >= .85)
        if metrics["accepted"]:
            accepted.append(probabilities)
        lines.append(f"- {name} agreed with BL9 on {agreement:.2%} of test rows and was {'accepted' if metrics['accepted'] else 'excluded'}.")
    if accepted:
        comparison = np.load(OUT / f"CLEAN_{winner}_fold0_test_dihedral8.npy", allow_pickle=False)
        teammates = [np.load(next(SOURCE.glob(f"run_{n}_*/test_probs.npy")), allow_pickle=False) for n in ("02", "03")]
        references = [np.load(INVESTMENT / f"{name}_test_dihedral8.npy", allow_pickle=False) for name in ("H1", "H2_3f")]
        blends = {"CLEAN_C": [*accepted, comparison, *teammates, *references], "CLEAN_B": [*accepted, comparison, *teammates]}
        if len(accepted) == 2:
            blends["CLEAN_A"] = accepted
        for name, values in blends.items():
            save_candidate(name, np.mean(values, axis=0))
        lines.extend(["", "### Ranked new candidates", "",
                      *(f"{index}. [{name}](submissions/submission_{name}.csv)" for index, name in enumerate(blends, 1))])
    report(lines, stats, "Step 4 · Full-data clean models")


def team_handoff(winner, folder, stats):
    path = ROOT / "TEAM_RUNS.md"
    with path.open("a") as file:
        file.write(f"\n## Final phase clean full-data fit\n\n"
                   f"Winning label table **{winner}**. Use [the private dual-T4 notebook](notebooks/{folder.name}.ipynb) "
                   "in the account of a registered teammate with competition-data access. Attach the same authorized competition files, "
                   "enable internet for the pinned ImageNet weights, and run on T4 ×2. The notebook includes the selected labels, "
                   "BL11 teacher, canonical test IDs, and BL9 agreement reference. Keep the notebook and its outputs private.\n")
    report(["The full-data notebook is staged in [TEAM_RUNS.md](../../TEAM_RUNS.md). The conservative quota gate requires 5.5 hours for this dual-T4 fit."],
           stats, "Step 4 · Teammate handoff")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-models", type=int, choices=(1, 2), default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--launch-full", action="store_true", help="Launch CLEAN after communicating the decision and GPU budget.")
    mode.add_argument("--v1-folds", action="store_true", help="Run the two largest remaining V1 training folds on two T4s.")
    args = parser.parse_args()
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    if args.v1_folds:
        phase = "v1-folds"
        ref = state.get(phase, {}).get("ref") or launch(phase, build(phase), state, 2.5, max_seconds=10800)
        if ref is None:
            report(["Fewer than 2.5 GPU hours remain."], quota(), "V1 additional folds · Quota limit")
            return
        folder, stats = collect(ref, phase, state)
        if folder is None:
            return
        metrics = json.loads((folder / "metrics.json").read_text())
        labels = pd.read_csv(LABELS / "V1.csv", dtype={"id": str})
        lines = []
        for name, result in metrics.items():
            if result["exit_code"] or result.get("collapse"):
                lines.append(f"- {name} was excluded after worker failure or collapse.")
                continue
            assert result["epochs"] == 22
            fold = int(name.removeprefix("V1_f"))
            expected = labels.loc[labels.fold.eq(fold), ["id", "label"]].reset_index(drop=True)
            held = pd.read_csv(folder / name / "held_dihedral8.csv", dtype={"id": str})
            pd.testing.assert_frame_equal(held[["id", "label"]], expected)
            score = f1_score(held.label, held[[f"p{k}" for k in range(10)]].to_numpy().argmax(1), average="weighted")
            assert abs(score - result["validation"]["weighted_f1"]) < 1e-12
            save_candidate(name, read_test(folder / name, result, name))
            lines.append(f"- [{name}](submissions/submission_{name}.csv) scored {score:.5f} on {len(expected)} clean holdout rows.")
        report(lines, stats, "V1 additional folds · Results")
        return
    if not args.launch_full:
        ref = state.get("comparison", {}).get("ref")
        if ref is None:
            folder = build("comparison", comparison_models=args.comparison_models)
            ref = launch("comparison", folder, state, 2.0)
        if ref is None:
            report(["Fewer than 2 GPU hours remain for the comparison."], quota(), "Step 3 · Quota limit")
            return
        outputs, stats = collect(ref, "comparison", state)
        if outputs is not None:
            comparison_outputs(outputs, stats)
        return
    winner = json.loads(DECISION.read_text())["winner"]
    if winner is None:
        return
    stats = quota()
    folder = build("full", winner=winner)
    pseudo = pseudo_preflight(winner)
    report([f"The {winner} full-data notebook uses 5,250 pseudo-labels at cutoff {pseudo['cutoff']:.5f}.",
            f"Counts by class 0–9 are {pseudo['counts']}."], stats, "Step 4 · Pseudo-label preflight")
    ref = state.get("full", {}).get("ref") or launch("full", folder, state, 5.5)
    if ref is None:
        team_handoff(winner, folder, quota())
        return
    outputs, stats = collect(ref, "full", state)
    if outputs is not None:
        full_outputs(outputs, stats, winner)


if __name__ == "__main__":
    main()
