"""Merge the verified Experiment S results into the project suite."""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from followup import ROOT
from src.an2dl import validate_submission

SUITE = ROOT / "artifacts/experiment-suite"
PATH = ROOT / "artifacts/cv-study/s-prototypes"


def paired_gain(y, candidate, baseline, weights):
    rng = np.random.default_rng(2627)
    groups = [np.flatnonzero(y == label) for label in range(10)]
    def weighted_score(pred, idx):
        matrix = np.bincount(10*y[idx]+pred[idx],weights=weights[idx],minlength=100).reshape(10,10)
        support = matrix.sum(1)
        denom = support + matrix.sum(0)
        per_class = np.divide(2*matrix.diagonal(),denom,out=np.zeros(10),where=denom>0)
        return float(np.average(per_class,weights=support))
    values = np.empty(2000)
    for draw in range(len(values)):
        idx = np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])
        values[draw] = weighted_score(candidate,idx)-weighted_score(baseline,idx)
    return np.quantile(values,[.025,.975]).tolist()


def main():
    data = json.loads((PATH/"exp/S/metrics.json").read_text())
    table = pd.read_csv(PATH/"results.csv")
    assert len(table)==24 and table.exp_id.is_unique
    index = pd.read_csv(PATH/"exp/S/oof_index.csv")
    plan = pd.read_csv(ROOT/"artifacts/recipe-study/fold_plan.csv")
    pd.testing.assert_frame_equal(index[["id","label","fold"]],plan[["id","label","fold"]])
    best = data["best"]
    with np.load(PATH/"exp/S/oof_variants.npz",allow_pickle=False) as arrays:
        np.testing.assert_allclose(arrays["B1"],np.load(SUITE/"exp/B1/oof_probs.npy"),atol=1e-7)
        data["best_paired_testlike_gain_ci"] = paired_gain(plan.label.to_numpy(),
            arrays[best].argmax(1), arrays["B1"].argmax(1),index.testlike_weight.to_numpy())
    features = ROOT/"artifacts/cv-study/s-features/prototype_features"
    embedding_minutes = sum(json.loads((features/f"fold{f}.json").read_text())["seconds"]
                            for f in range(5))/60
    table["minutes"] = embedding_minutes + data["seconds"]/60
    table["notes"] += " Runtime is shared across the sweep."
    data["minutes"] = {"feature_extraction":embedding_minutes,"cpu_sweep":data["seconds"]/60}
    store = SUITE/"exp/S"
    store.mkdir(parents=True,exist_ok=True)
    (store/"metrics.json").write_text(json.dumps(data,indent=2)+"\n")
    shutil.copy2(PATH/"exp/S/oof_index.csv",store)
    shutil.copy2(PATH/"exp/S/oof_variants.npz",store)
    shutil.copy2(PATH/"exp/S/group_purity.csv",store)
    table.to_csv(store/"results.csv",index=False)
    if data["cleared_gate"]:
        source = PATH/"exp"/best
        target = SUITE/"exp"/best
        shutil.copytree(source,target,dirs_exist_ok=True)
        sample = pd.read_csv(ROOT/"artifacts/final/submission.csv",dtype={"id":str})
        filename = f"submission_{best}.csv"
        audit = validate_submission(target/filename,sample,include_label_counts=False)
        assert audit == data["validation"]
        shutil.copy2(target/filename,SUITE/"submissions"/filename)
        path = SUITE/"exp/sources.json"
        registry=json.loads(path.read_text())
        registry[best]="s-prototypes"
        path.write_text(json.dumps(registry,indent=2)+"\n")
        ranking = SUITE/"SUBMIT_ORDER.md"
        note = ("\n### Test-like OOF candidate\n\n"
                f"`{filename}` gained {data['testlike_gain']:+.5f} on importance-weighted OOF. "
                "The main list uses unweighted OOF.\n")
        body = ranking.read_text()
        ranking.write_text(body.split("\n### Test-like OOF candidate")[0].rstrip()+"\n"+note)
    ledger=SUITE/"results.csv"
    previous=pd.read_csv(ledger)
    merged=pd.concat([previous[~previous.exp_id.isin(table.exp_id)],table],ignore_index=True)
    staged=ledger.with_suffix(".part")
    merged.sort_values("oof_weighted_f1",ascending=False).to_csv(staged,index=False)
    staged.replace(ledger)
    print("Experiment S updated the ledger:",best,data["testlike_gain"],data["cleared_gate"],flush=True)


if __name__ == "__main__":
    main()
