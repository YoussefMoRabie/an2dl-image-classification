"""Audit the fixed H1/H2 teachers and stage the CPU-only BL8 submission."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

from build_notebooks import ROOT
from run_cv_study import PLAN
from run_semisupervised_suite import SAMPLE, PLAN_SHA, VIEW
from src.an2dl import select_hard_pseudo, validate_submission
from sklearn.metrics import f1_score

DEST = ROOT/"artifacts/final-investment"


def digest(file):
    with file.open("rb") as source:
        return hashlib.file_digest(source,"sha256").hexdigest()


def checked_probs(values):
    assert values.shape==(len(SAMPLE),10) and np.isfinite(values).all()
    assert (values >= 0).all() and np.allclose(values.sum(1),1,atol=1e-5)
    return values


def write_csv(name, values):
    file = DEST/"submissions"/f"submission_{name}.csv"
    SAMPLE.assign(label=checked_probs(values).argmax(1)).to_csv(file,index=False)
    return validate_submission(file,SAMPLE,include_label_counts=False)


def prepare():
    state=json.loads((ROOT/"artifacts/final-plan/jobs.json").read_text())
    sources, h1_audit, blocks = {}, [], {}
    for exp,folds in (("H1",range(5)),("H2",(0,2))):
        values=[]
        for f in folds:
            job=next(j for j in state["jobs"] if (j["exp"],j["phase"],j["fold"])==(exp,"cv",f))
            assert job["status"]=="collected"
            folder=ROOT/job["folder"]/"cv"/f"fold{f}"
            rec=json.loads((folder/"completed.json").read_text())
            assert rec["fold"]==f and rec["plan_sha256"]==PLAN_SHA and rec["test"] and not rec["teachers"]
            assert rec["spec"]["exp"]==exp and rec["spec"]==job["spec"]
            pd.testing.assert_series_equal(pd.read_csv(folder/"test_ids.csv",dtype=str).id,SAMPLE.id)
            file=folder/f"test_{VIEW}.npy"
            assert digest(file)==rec["test_sha"]
            values.append(checked_probs(np.load(file,allow_pickle=False)))
            sources[job["slug"]]=dict(exp=exp,fold=f,test_sha=rec["test_sha"])
            if exp=="H1":
                table=pd.read_csv(folder/"oof_dihedral8.csv")
                held=PLAN.loc[PLAN.fold.eq(f),["id","label","fold"]].reset_index(drop=True)
                pd.testing.assert_frame_equal(table[held.columns],held)
                metrics=json.loads((folder/"summary.json").read_text())
                identity=pd.read_csv(folder/"history.csv")
                dihedral=f1_score(table.label,table[[f"p{i}" for i in range(10)]].to_numpy().argmax(1),average="weighted")
                assert abs(dihedral-metrics["dihedral8"]["weighted_f1"])<1e-12
                assert abs(identity.weighted_f1.max()-metrics["identity"]["weighted_f1"])<1e-12
                h1_audit.append(dict(fold=f,best_epoch=metrics["best_epoch"],best_identity_f1=identity.weighted_f1.max(),
                                     checkpoint_dihedral8_f1=dihedral,minutes=metrics["training_seconds"]/60))
        blocks[exp]=np.mean(values,axis=0)
        np.save(DEST/f"{exp}_test_dihedral8.npy",blocks[exp])
    teacher=(blocks["H1"]+blocks["H2"])*.5
    indices=select_hard_pseudo(teacher,PLAN.label.to_numpy(),.099,np.nextafter(5250/len(PLAN),np.inf),1.5)
    assert len(indices)==5250
    audit=write_csv("BL8",teacher)
    pd.DataFrame(h1_audit).to_csv(DEST/"H1_fold_audit.csv",index=False)
    metadata=dict(sources=sources,rows=5250,cap=1.5,cutoff=float(teacher[indices].max(1).min()),
                  pseudo_counts=np.bincount(teacher[indices].argmax(1),minlength=10).tolist(),
                  teacher_weights={"H1":.5,"H2":.5},BL8=audit,offsets=[0]*10)
    np.save(DEST/"teacher_test_dihedral8.npy",teacher)
    (DEST/"teacher.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(json.dumps(metadata,indent=2))


if __name__=="__main__":
    prepare()
