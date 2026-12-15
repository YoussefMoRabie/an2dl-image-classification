"""Assemble aligned CV predictions and select a cross-validated ensemble."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

COLS = [f"p{i}" for i in range(10)]
VIEWS = ("identity", "rotate4", "dihedral8")


def metrics(y, p, folds):
    labels = p.argmax(1) if p.ndim == 2 else p
    fold_scores = [f1_score(y[folds == f], labels[folds == f], average="weighted") for f in range(5)]
    fold_class_scores = np.array([
        f1_score(y[folds == f], labels[folds == f], average=None, labels=range(10), zero_division=0)
        for f in range(5)
    ])
    classes = f1_score(y, labels, average=None, labels=range(10), zero_division=0)
    return dict(weighted=f1_score(y, labels, average="weighted"), macro=classes.mean(),
                accuracy=float(np.mean(y == labels)),
                fold_mean=np.mean(fold_scores), fold_std=np.std(fold_scores), fold_scores=fold_scores,
                macro_std=np.std(fold_class_scores.mean(axis=1)),
                class7=classes[7], class7_std=np.std(fold_class_scores[:, 7]), per_class=classes.tolist(),
                confusion=confusion_matrix(y, labels, labels=range(10)).tolist())


def read_run(roots, plan):
    first = next(root / "cv" / "fold0" for root in roots if (root / "cv" / "fold0" / "completed.json").exists())
    views = [p.stem.removeprefix("oof_") for p in sorted(first.glob("oof_*.csv"))]
    assert set(VIEWS).issubset(views)
    probabilities = {view: np.empty((len(plan), 10)) for view in views}
    seconds = []
    for fold in range(5):
        folder = next(root / "cv" / f"fold{fold}" for root in roots
                      if (root / "cv" / f"fold{fold}" / "completed.json").exists())
        mask = plan.fold.eq(fold)
        record = json.loads((folder / "completed.json").read_text())
        assert record["fold"] == fold and record["plan_sha256"] == "5aca09b9aa3fa54576c9073095751580f059a08e8139a8d7fd3e121bfea693be"
        seconds.append(json.loads((folder / "summary.json").read_text())["training_seconds"])
        for view in views:
            held = pd.read_csv(folder / f"oof_{view}.csv")
            pd.testing.assert_frame_equal(held[["id","label","fold"]],
                                          plan.loc[mask,["id","label","fold"]].reset_index(drop=True))
            p = held[COLS].to_numpy()
            assert np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(1),1,atol=1e-5)
            probabilities[view][mask] = p
    return probabilities, seconds


def offsets(y, p):
    log = np.log(p.clip(min=1e-9))
    current = np.zeros(10)
    score = f1_score(y, p.argmax(1), average="weighted")
    for _ in range(2):
        for k in range(10):
            for v in np.arange(-1,1.01,.2):
                trial = current.copy()
                trial[k] = v
                s = f1_score(y,(log+trial).argmax(1),average="weighted")
                if s > score + 1e-8:
                    current, score = trial, s
    return current


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("runs",nargs="+",help="name=folder[,folder...]")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    plan=pd.read_csv("artifacts/recipe-study/fold_plan.csv")
    y, folds = plan.label.to_numpy(),plan.fold.to_numpy()
    rows, arrays, names, views = [], [], [], []
    args.output.mkdir(parents=True,exist_ok=True)
    for arg in args.runs:
        name, folders = arg.split("=", 1)
        runs, seconds = read_run([Path(p) for p in folders.split(",")], plan)
        measured = {v: metrics(y,p,folds) for v,p in runs.items()}
        for v,m in measured.items():
            rows.append(dict(experiment=name,view=v,minutes=sum(seconds)/60,
                             fold_minutes=[s/60 for s in seconds],**m))
            np.save(args.output/f"{name}_{v}_oof.npy",runs[v])
        view=max(measured,key=lambda v: measured[v]["weighted"])
        views.append(view)
        arrays.append(runs[view])
        names.append(name)
    equal=np.full(len(names),1/len(names))
    # Include each single model and the uniform mixture on the coarse simplex.
    from itertools import combinations_with_replacement
    choices=[equal]+[np.bincount(v,minlength=len(names))/10
                     for v in combinations_with_replacement(range(len(names)),10)]
    def combine(w):
        return np.average(arrays,axis=0,weights=w)
    def score(w, mask):
        return f1_score(y[mask], combine(w)[mask].argmax(1), average="weighted")
    def fit_weights(mask):
        best = max(choices, key=lambda w: score(w, mask))
        return best if score(best, mask) > score(equal, mask) + .003 else equal
    all_rows = np.ones(len(y), dtype=bool)
    equal_metrics = metrics(y, combine(equal), folds)
    nested_labels = np.empty(len(y), dtype=int)
    for fold in range(5):
        fit = folds != fold
        nested_labels[~fit] = combine(fit_weights(fit))[~fit].argmax(1)
    nested_weights = metrics(y, nested_labels, folds)
    weight_gains = np.subtract(nested_weights["fold_scores"], equal_metrics["fold_scores"])
    use_weights = (nested_weights["weighted"] - equal_metrics["weighted"]
                   > max(.003, weight_gains.std(ddof=1)/np.sqrt(5)))
    weights = fit_weights(all_rows) if use_weights else equal
    p=combine(weights)
    cv=np.zeros(len(y),dtype=int)
    for fold in range(5):
        fit=folds!=fold
        fold_prob = combine(fit_weights(fit)) if use_weights else p
        cv[~fit]=(np.log(fold_prob[~fit].clip(min=1e-9))+offsets(y[fit],fold_prob[fit])).argmax(1)
    base, calibrated=metrics(y,p,folds),metrics(y,cv,folds)
    reference = nested_weights if use_weights else equal_metrics
    delta=np.array(calibrated["fold_scores"])-reference["fold_scores"]
    use_offsets = calibrated["weighted"]-reference["weighted"] > max(.003,delta.std(ddof=1)/np.sqrt(5)) and (delta>0).sum()>=4
    selection=dict(members=list(zip(names,views)),weights=weights.tolist(),
                   log_probability_offsets=offsets(y,p).tolist() if use_offsets else [0.]*10,
                   uncalibrated=base,equal_weight_metrics=equal_metrics,
                   cross_validated_weights=nested_weights,cross_validated_offsets=calibrated)
    (args.output/"selection.json").write_text(json.dumps({"winner":selection},indent=2)+"\n")
    (args.output/"metrics.json").write_text(json.dumps(rows,indent=2)+"\n")
    pd.DataFrame(rows).drop(columns=["per_class","confusion"]).to_csv(args.output/"results.csv",index=False)


if __name__=="__main__":
    main()
