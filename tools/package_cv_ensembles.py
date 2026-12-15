"""Build C1–C3 from finished OOF and test arrays, then rank staged submissions."""
import argparse
import json
import subprocess
import sys
from itertools import combinations_with_replacement

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from followup import ROOT, interval
from score_cv import metrics, offsets
from src.an2dl import validate_submission

SUITE = ROOT / "artifacts/experiment-suite"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-semisupervised",action="store_true")
    a = parser.parse_args()
    ledger = SUITE / "results.csv"
    results = pd.read_csv(ledger)
    ranked = results.dropna(subset=["oof_weighted_f1"]).sort_values("oof_weighted_f1", ascending=False)
    names = ranked.loc[ranked.exp_id.str.startswith("B"), "exp_id"].head(3).tolist()
    if a.with_semisupervised:
        names = names[:2] + ranked.loc[ranked.exp_id.str.startswith("D"),"exp_id"].head(1).tolist()
    assert len(names) >= 2
    dirs = [SUITE / "exp" / n for n in names]
    oof = np.stack([np.load(d / "oof_probs.npy") for d in dirs])
    test = np.stack([np.load(d / "test_probs.npy") for d in dirs])
    plan = pd.read_csv(ROOT / "artifacts/recipe-study/fold_plan.csv")
    y, folds = plan.label.to_numpy(), plan.fold.to_numpy()
    sample = pd.read_csv(ROOT / "artifacts/final/submission.csv", dtype={"id":str})
    uniform = np.repeat(1/len(names),len(names))
    grid = [uniform] + [np.bincount(items,minlength=len(names))/10
                        for items in combinations_with_replacement(range(len(names)),10)]
    def fit(mask):
        score = lambda w: f1_score(y[mask], np.average(oof[:,mask],axis=0,weights=w).argmax(1),average="weighted")
        best = max(grid,key=score)
        return best if score(best)-score(uniform)>=.003 else uniform

    all_rows = np.ones(len(plan),dtype=bool)
    weights = fit(all_rows)
    nested, nested_control = np.empty(len(y),int), np.empty(len(y),int)
    nested_probabilities = np.empty((len(y), 10), dtype=float)
    nested_fits = []
    for fold in range(5):
        mask = folds!=fold
        fold_weights = uniform if np.array_equal(weights, uniform) else fit(mask)
        cross = np.average(oof,axis=0,weights=fold_weights)
        adjustment = offsets(y[mask], cross[mask])
        logits = np.log(cross[~mask].clip(min=1e-9)) + adjustment
        posterior = np.exp(logits - logits.max(axis=1, keepdims=True))
        nested_probabilities[~mask] = posterior / posterior.sum(axis=1, keepdims=True)
        nested[~mask] = logits.argmax(1)
        nested_control[~mask] = cross[~mask].argmax(1)
        nested_fits.append({"fold":fold,"weights":fold_weights.tolist(),"offsets":adjustment.tolist()})
    calibrated = metrics(y,nested,folds)
    reference = metrics(y,nested_control,folds)
    paired_interval = interval(y, nested, nested_control)
    offset = offsets(y,np.average(oof,axis=0,weights=weights)) if calibrated["weighted"] > reference["weighted"] else np.zeros(10)
    entries = [("C1","/".join(names),uniform,np.zeros(10),"Equal weights"),
               ("C2","C1",weights,np.zeros(10),"Coarse OOF weight search"),
               ("C3","C2",weights,offset,"Cross-validated score for class offsets")]
    if a.with_semisupervised:
        entries=[("D7","/".join(names),weights,offset,"Best supervised and semi-supervised models")]
    for exp,parent,w,adj,change in entries:
        result_dir = SUITE / "exp" / exp
        result_dir.mkdir(exist_ok=True)
        a,b = [np.average(data,axis=0,weights=w) for data in (oof,test)]
        if exp in ("C3","D7") and np.any(adj):
            score=calibrated
        else:
            score=metrics(y,a,folds)
        use_nested = exp in ("C3","D7") and bool(np.any(adj))
        np.save(result_dir/"oof_probs.npy",nested_probabilities if use_nested else a)
        if use_nested:
            np.save(result_dir/"raw_oof_probs.npy",a)
        np.save(result_dir/"test_probs.npy",b)
        if exp in ("C3","D7"):
            np.save(result_dir/"nested_oof_labels.npy",nested)
            np.save(result_dir/"nested_uncalibrated_labels.npy",nested_control)
        path = result_dir / f"submission_{exp}.csv"
        sample.assign(label=(np.log(b.clip(min=1e-9))+adj).argmax(1)).to_csv(path,index=False)
        audit=validate_submission(path,sample,include_label_counts=False)
        (SUITE/"submissions"/path.name).write_bytes(path.read_bytes())
        selection = {"winner":{"members":[[name,json.loads((d/"metrics.json").read_text())["view"]] for name,d in zip(names,dirs)],
                               "weights":w.tolist(),"log_probability_offsets":adj.tolist(),
                               "oof_fold_fits":nested_fits if use_nested else []}}
        pseudo_counts = {
            name: json.loads((directory/"metrics.json").read_text()).get("pseudo_per_fold", [])
            for name, directory, weight in zip(names, dirs, w) if name.startswith("D") and weight > 0
        }
        (result_dir/"selection.json").write_text(json.dumps(selection,indent=2)+"\n")
        (result_dir/"metrics.json").write_text(json.dumps({**score,"nested_calibration":calibrated,
             "nested_uncalibrated":reference,"nested_offset_gain_interval":paired_interval,
             "validation":audit,"member_pseudo_per_class_by_fold":pseudo_counts},indent=2)+"\n")
        pd.DataFrame(score["confusion"]).to_csv(result_dir/"confusion.csv")
        row = dict(exp_id=exp,parent=parent,change=change,oof_weighted_f1=score["weighted"],
                   oof_macro_f1=score["macro"],fold_std=score["fold_std"],f1_class7=score["per_class"][7],
                   f1_class0=score["per_class"][0],f1_class4=score["per_class"][4],minutes=0,
                   n_pseudo=sum(sum(sum(fold) for fold in member) for member in pseudo_counts.values()),
                   submission_file=path.name,notes="Model choices reuse the same OOF development folds.")
        if exp in ("C3","D7") and abs(calibrated["weighted"]-reference["weighted"]) < reference["fold_std"]:
            row["notes"] += " The offset gain is smaller than the reference fold standard deviation."
        results=pd.concat([results[results.exp_id!=exp],pd.DataFrame([row])],ignore_index=True)
    results=results.sort_values("oof_weighted_f1",ascending=False)
    results.to_csv(ledger,index=False)
    duplicate_audit = ROOT/"artifacts/cv-study/duplicate-audit"
    if (duplicate_audit/"duplicate_label_overrides.csv").is_file():
        subprocess.run([sys.executable,str(ROOT/"tools/apply_duplicate_overrides.py"),str(duplicate_audit)],check=True)
    ranked=["# Submit order","","Up to five entries per day. Scores are OOF weighted F1 ± fold standard deviation.",""]
    seen=set()
    remaining = []
    for row in results.dropna(subset=["submission_file"]).itertuples():
        path=SUITE/"submissions"/row.submission_file
        checksum=validate_submission(path,sample,include_label_counts=False)["sha256"]
        if checksum in seen:
            continue
        seen.add(checksum)
        remaining.append((row, pd.read_csv(path).label.to_numpy()))
    selected = []
    while remaining:
        near = [entry for entry in remaining
                if remaining[0][0].oof_weighted_f1 - entry[0].oof_weighted_f1 <= .003]
        if selected:
            choice = max(near, key=lambda entry: min(np.mean(entry[1] != p) for p in selected))
            reason = f" Minimum disagreement with earlier files was {min(np.mean(choice[1] != p) for p in selected):.1%}."
        else:
            choice, reason = near[0], ""
        index = next(i for i, entry in enumerate(remaining) if entry is choice)
        row, labels = remaining.pop(index)
        selected.append(labels)
        ranked.append(f"{len(selected)}. `{row.submission_file}` ({row.oof_weighted_f1:.5f} ± {row.fold_std:.5f}) — {row.change}.{reason}")
    (SUITE/"ARCHIVED_OOF_ORDER.md").write_text("\n".join(ranked)+"\n")


if __name__=="__main__":
    main()
