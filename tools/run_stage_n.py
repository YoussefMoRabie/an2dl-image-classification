"""Run and stage the fold-local Noisy Student experiments on Kaggle T4."""
import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from build_notebooks import OWNER, ROOT
from run_cv_study import OUT, PLAN, PY, run
from run_semisupervised_suite import (EXP, PLAN_SHA, PUBLIC, SAMPLE, SUITE, VIEW, read_json,
                                     report_weighted, training_flags, update_ledger, write_json)
from score_cv import COLS, metrics
from src.an2dl import Config, validate_submission

TEACHERS = ("D1", "B7")
N1 = "n1-noisy-hard-full"
N2_SCREEN = "n2-noisy-soft-screen"
N2 = "n2-noisy-soft-full"
N3 = "n3-noisy-tiny-full"
N_MEMBERS = ("N1", "N2", "N3")
STATE = SUITE / "stage_n_status.json"
LIMIT = 10 * 3600


def job_spec(exp, backbone, mode, epochs=22, seed=2627, folds=None, resume=None, full=False):
    base = "B7" if backbone == "convnext_small" else "D1"
    flags, config, hashes = training_flags(exp, base, TEACHERS, epochs, seed)
    cfg = asdict(Config(**config, stochastic_depth_prob=.2))
    settings = ",".join(f"{key}={value!r}" for key, value in cfg.items())
    flags = list(flags)
    flags[flags.index("--settings") + 1] = settings
    flags += ["--pseudo-mode", mode]
    if folds is not None:
        flags += ["--folds", *map(str, folds)]
    if resume is not None:
        flags += ["--resume-from", f"{OWNER}/an2dl-cv-{resume}"]
    if full:
        flags += ["--full-data"]
    return flags, cfg, hashes


def audit(folder, cfg, hashes, mode, fold):
    item = read_json(folder / "completed.json")
    assert item["config"] == cfg and item["test"] and item["fold"] == fold
    assert item["plan_sha256"] == PLAN_SHA
    assert item["inputs"]["teacher_arrays"] == (hashes if fold is None else hashes[str(fold)])
    key = {"config": cfg, "inputs": item["inputs"], "fold": fold}
    sha = hashlib.sha256(json.dumps(key, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert item["fingerprint"] == sha
    rules = item["training_signature"]
    assert (rules["mode"], rules["threshold"], rules["max_ratio"], rules["class_cap"]) == (mode, .90, 0, 1.5)
    pd.testing.assert_series_equal(pd.read_csv(folder / "test_ids.csv", dtype=str).id, SAMPLE.id)
    counts = read_json(folder / "pseudo_counts.json")["per_class"]
    assert len(counts) == 10 and all(isinstance(n, int) and n >= 0 for n in counts)
    if mode == "soft":
        assert sum(counts) == len(SAMPLE)
    return counts


def run_student(exp, slug, backbone, mode, *, folds=None, resume=None):
    flags, cfg, hashes = job_spec(exp, backbone, mode, folds=folds, resume=resume)
    folder = run(slug, flags, limit=LIMIT if folds is None else 4 * 3600)
    counts = [audit(folder / "cv" / f"fold{fold}", cfg, hashes, mode, fold)
              for fold in (range(5) if folds is None else folds)]
    if folds is not None:
        return folder
    subprocess.run([PY, "tools/package_cv_experiment.py", exp, str(folder), "--view", VIEW,
                    "--parent", "D1/B7", "--change", f"Noisy Student {backbone}, {mode} targets"], check=True)
    out = EXP / exp
    results = read_json(out / "metrics.json")
    diagnostic = report_weighted(np.load(out / "oof_probs.npy", allow_pickle=False))
    results.update(diagnostic, pseudo_per_fold=counts)
    write_json(out / "metrics.json", results)
    write_json(out / "selection.json", {
        "members": [[exp, VIEW]], "weights": [1.0], "log_probability_offsets": [0] * 10,
        "teacher": list(TEACHERS), "teacher_weights": [.5, .5], "pseudo_mode": mode,
    })
    update_ledger(exp, diagnostic)
    print(exp, results["weighted"], results["fold_std"], results["validation"], flush=True)
    return folder


def screen_n2(hard, soft):
    base = PLAN.loc[PLAN.fold.isin([0, 1]), ["id", "label", "fold"]].reset_index(drop=True)
    def predictions(root):
        table = pd.concat([pd.read_csv(root / "cv" / f"fold{k}" / f"oof_{VIEW}.csv") for k in (0, 1)])
        aligned = base.merge(table, on=["id", "label", "fold"], validate="one_to_one")
        assert len(aligned) == len(base)
        return aligned[COLS].to_numpy().argmax(1)
    def score(labels, selected=None):
        mask = base.fold.eq(selected) if selected is not None else slice(None)
        return float(f1_score(base.label[mask], labels[mask], average="weighted"))
    hard_pred, soft_pred = predictions(hard), predictions(soft)
    fold_delta = [score(soft_pred,k) - score(hard_pred,k) for k in (0,1)]
    hard_f1, soft_f1 = score(hard_pred), score(soft_pred)
    diagnostic = dict(hard_pooled=hard_f1, soft_pooled=soft_f1, pooled_delta=soft_f1-hard_f1,
                      paired_fold_deltas=fold_delta, advance=soft_f1-hard_f1 >= -.003)
    write_json(SUITE / "N2_screen.json", dict(parent="N1", change="Noisy Student soft targets",
               fold_gains=fold_delta, **diagnostic))
    if not diagnostic["advance"]:
        update_ledger("N2", dict(parent="N1", change="Noisy Student soft targets",
                                 notes=f"Folds 0–1 pooled weighted F1 {soft_f1:.5f}, delta {soft_f1-hard_f1:+.5f}."))
    print("N2 screen", diagnostic, flush=True)
    return diagnostic["advance"]


def export_probabilities(exp, probs, members, score):
    assert probs.shape == (len(SAMPLE),10) and np.isfinite(probs).all()
    assert (probs >= 0).all() and np.allclose(probs.sum(1),1,atol=1e-5)
    out = EXP / exp
    out.mkdir(exist_ok=True)
    np.save(out / "test_probs.npy", probs)
    file = f"submission_{exp}.csv"
    frame = SAMPLE.assign(label=probs.argmax(1))
    overrides = pd.read_csv(ROOT/"artifacts/cv-study/duplicate-audit/duplicate_label_overrides.csv",
                            dtype={"id":str}).set_index("id").label
    assert overrides.index.is_unique and overrides.index.isin(frame.id).all()
    match = frame.id.isin(overrides.index)
    frame.loc[match,"label"] = frame.id[match].map(overrides).to_numpy(dtype=int)
    frame.to_csv(out/file,index=False)
    score["validation"] = validate_submission(out/file,SAMPLE,include_label_counts=False)
    (SUITE/"submissions"/file).write_bytes((out/file).read_bytes())
    write_json(out/"metrics.json",score)
    write_json(out/"selection.json",dict(members=[[m,VIEW] for m in members],
               weights=[1/len(members)]*len(members),log_probability_offsets=[0]*10))
    update_ledger(exp, dict(parent="/".join(members), change="Equal dihedral8 probabilities",
                  oof_weighted_f1=score.get("weighted"), oof_macro_f1=score.get("macro"),
                  fold_std=score.get("fold_std"), f1_class7=score.get("class7"),
                  minutes=score.get("minutes",0), submission_file=file))
    print(exp, score["validation"], flush=True)


def train_full(best, backbone, mode):
    sources = read_json(EXP/"sources.json")
    cv = OUT / sources[best] / "cv"
    epochs = round(np.mean([read_json(cv/f"fold{fold}"/"summary.json")["best_epoch"] for fold in range(5)]))
    members, predictions, counts, seconds = [], [], {}, 0
    for seed in (2627, 4817):
        exp = f"N4_seed{seed}"
        flags, cfg, hashes = job_spec(exp,backbone,mode,epochs=epochs,seed=seed,full=True)
        folder = run(f"n4-full-data-{seed}",flags,limit=3*3600) / "exp" / exp
        counts[str(seed)] = audit(folder,cfg,hashes,mode,None)
        score = read_json(folder/"metrics.json")
        assert score["labeled_rows"] == len(PLAN) and score["epochs_run"] == epochs and score["best_epoch"] is None
        assert validate_submission(folder/f"submission_{exp}.csv",SAMPLE,include_label_counts=False) == score["validation"]
        predictions.append(np.load(folder/"test_probs.npy",allow_pickle=False))
        members.append(exp)
        seconds += score["training_seconds"]
    export_probabilities("N4",np.mean(predictions,axis=0),members,
                         dict(recipe=best,epochs=epochs,pseudo_per_seed=counts,minutes=seconds/60,
                              reason_oof_unavailable="Trained on every labeled image"))


def make_blend(exp, members):
    def average(filename):
        return np.mean([np.load(EXP/m/filename,allow_pickle=False) for m in members],axis=0)
    score = {}
    if "N4" not in members:
        oof = average("oof_probs.npy")
        folder = EXP/exp
        folder.mkdir(exist_ok=True)
        np.save(folder/"oof_probs.npy",oof)
        score = metrics(PLAN.label.to_numpy(),oof,PLAN.fold.to_numpy())
        score.update(report_weighted(oof))
    else:
        score["reason_oof_unavailable"] = "Full-data member trained on every labeled image"
    export_probabilities(exp,average("test_probs.npy"),members,score)


def update_order(state):
    lines = ["# Submit order", "", "Team-reported public scores rank the tested candidates.", "",
             "| Rank | Candidate | Public weighted F1 |", "|---:|---|---:|"]
    for rank, exp in enumerate(sorted(("D1","B7","B1"),key=PUBLIC.get,reverse=True),1):
        lines.append(f"| {rank} | [submission_{exp}.csv](submissions/submission_{exp}.csv) | {PUBLIC[exp]:.4f} |")
    lines += ["", "## Staged candidates awaiting a public score", "",
              "| Candidate | OOF weighted F1 ± fold SD | Status |", "|---|---:|---|"]
    names = dict.fromkeys(("E1",state.get("best"),"N5_e1","N5_students","N5_full",*N_MEMBERS,"N4"))
    for exp in filter(None,names):
        p = EXP/exp/"metrics.json"
        if p.is_file():
            score = read_json(p)
            oof = f"{score['weighted']:.5f} ± {score['fold_std']:.5f}" if "weighted" in score else "—"
            lines.append(f"| [submission_{exp}.csv](submissions/submission_{exp}.csv) | {oof} | Validated |")
        else:
            lines.append(f"| {exp} | — | {state.get(exp,'Pending')} |")
    lines += ["", "D1’s original ConvNeXt-Tiny training used a B1/B8 teacher. Stage N combines the frozen D1 and B7 ConvNeXt predictions with zero class offsets.", ""]
    (SUITE/"SUBMIT_ORDER.md").write_text("\n".join(lines))
    write_json(STATE,state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-only",action="store_true")
    args = parser.parse_args()
    if args.stage_only:
        preview = [("N1",N1,"convnext_small","hard",{}),
                   ("N2",N2_SCREEN,"convnext_small","soft",{"folds":(0,1)})]
        for exp, slug, backbone, mode, options in preview:
            flags, _, _ = job_spec(exp,backbone,mode,**options)
            subprocess.run([PY,"tools/build_cv.py",slug,*flags],check=True)
        return

    state = read_json(STATE) if STATE.is_file() else {}

    def publish():
        update_order(state)
        subprocess.run([PY,"tools/export_suite_to_kaggle.py"],check=True)

    state["N1"] = "Kaggle T4 run launched"
    publish()
    hard = run_student("N1",N1,"convnext_small","hard")
    state["N1"] = "Validated"
    publish()
    state["N2"] = "Screening folds 0–1"
    update_order(state)
    soft = run_student("N2",N2_SCREEN,"convnext_small","soft",folds=(0,1))
    eligible = {"N1":"hard"}
    if screen_n2(hard,soft):
        run_student("N2",N2,"convnext_small","soft",resume=N2_SCREEN)
        eligible["N2"] = "soft"
        state["N2"] = "Validated"
    else:
        state["N2"] = "Below the folds 0–1 gate"
        state["N5_students"] = "Requires qualified N2"
    def best_oof():
        return max(eligible,key=lambda name:read_json(EXP/name/"metrics.json")["weighted"])
    mode = eligible[best_oof()]
    state["N3"] = f"Tiny student using {mode} targets"
    publish()
    run_student("N3",N3,"convnext_tiny",mode)
    eligible["N3"] = mode
    best = best_oof()
    state.update(best=best,N3="Validated",N4=f"Full-data fit using {best}")
    publish()
    backbone = "convnext_tiny" if best == "N3" else "convnext_small"
    train_full(best,backbone,eligible[best])
    make_blend("N5_e1",(best,*TEACHERS))
    if "N2" in eligible:
        make_blend("N5_students",N_MEMBERS)
    make_blend("N5_full",(best,"N4"))
    publish()


if __name__ == "__main__":
    main()
