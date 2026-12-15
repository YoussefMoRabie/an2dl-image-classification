"""Collect the dual-T4 artifacts and launch the optional repair when quota permits."""
import argparse
import json
import re
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from build_notebooks import OWNER
from build_investment import FULL, EXTRA, build
from investment_inputs import DEST, SAMPLE, checked_probs, write_csv, digest
from run_cv_study import CLI, command
from run_overnight import ACTIVE, checked
from src.an2dl import validate_submission

REPORT=DEST/"REPORT.md"
OLD="an2dl-h2-r4-cv-f4"


def snapshot(*slugs):
    return json.loads(checked([CLI[0],"tools/kaggle_overnight_status.py",*(f"{OWNER}/{x}" for x in slugs)]))


def note(step,message,quota=None):
    quota=snapshot() if quota is None else quota
    print(step,message,flush=True)
    with REPORT.open("a") as out:
        out.write(f"| {step} | {quota['used_hours']:.2f} | {quota['remaining_hours']:.2f} | {message} |\n")


def wait(slug,version):
    until=time.monotonic()+13*3600
    while time.monotonic()<until:
        quota=snapshot(f"{slug}/{version}")
        record=quota["statuses"][f"{OWNER}/{slug}/{version}"]
        if record["status"]=="COMPLETE":
            folder=DEST/"kaggle"/slug/f"v{version}"
            ref=f"{OWNER}/{slug}/{version}"
            checked([*CLI,"kernels","output",ref,"-p",str(folder),"--page-size","200","-q"])
            return folder,quota
        if record["status"] not in ACTIVE:
            note(slug,"Kaggle ended the notebook with "+(record["failure"] or record["status"]),quota)
            return None,quota
        time.sleep(45)
    raise TimeoutError(slug)


def read_seed(folder,seed,summary,extra=False,fold=4):
    seed_out=folder/f"seed{seed}"
    if summary.get("exit_code") or summary.get("collapse"):
        return None
    assert summary["epochs"]==22
    pd.testing.assert_series_equal(pd.read_csv(seed_out/"test_ids.csv",dtype=str).id,SAMPLE.id)
    values=checked_probs(np.load(seed_out/"test_dihedral8.npy",allow_pickle=False))
    h1=np.load(DEST/"H1_test_dihedral8.npy",allow_pickle=False)
    agreement=float(np.mean(values.argmax(1)==h1.argmax(1)))
    assert abs(agreement-summary["agreement"])<1e-12 and summary["accepted"]==(agreement>=.85)
    report=f"Seed {seed}, actual seed {summary['actual_seed']}, agreement {agreement:.4f}"
    file=seed_out/(f"submission_H2_fixed_f{fold}.csv" if extra else f"submission_FULL_s{seed}.csv")
    assert validate_submission(file,SAMPLE,include_label_counts=False)==summary["validation"]
    if summary["accepted"]:
        shutil.copy2(file,DEST/"submissions"/file.name)
    note("Seed audit",report+("; accepted." if summary["accepted"] else "; excluded."))
    return values if summary["accepted"] else None


def launch_extra():
    build("fold4")
    while True:
        quota=snapshot(OLD)
        if quota["remaining_hours"]<3:
            note("Step 3", "Skipped H2 fold 4 because fewer than 3 GPU hours remain.",quota)
            return None
        result=command([*CLI,"kernels","push","-p",f"/tmp/{EXTRA}","--accelerator","NvidiaTeslaT4","-t","11400"])
        version=re.search(r"Kernel version (\d+) successfully pushed",result)
        if version:
            note("Step 3",f"[Fixed H2 fold 4](https://www.kaggle.com/code/{OWNER}/{EXTRA}) v{version[1]} launched.",quota)
            return int(version[1])
        if "Maximum batch GPU session count" not in result:
            note("Step 3",f"Kaggle rejected optional fold 4: {result.strip()}",quota)
            return None
        time.sleep(45)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version",type=int,default=1)
    p.add_argument("--skip-extra",action="store_true")
    p.add_argument("--fold",type=int,choices=range(5))
    args=p.parse_args()
    if args.fold is not None:
        folder,quota=wait(f"{FULL}-fold{args.fold}",args.version)
        if folder is not None:
            metrics=json.loads((folder/"metrics.json").read_text())["2627"]
            accepted=read_seed(folder,2627,metrics,extra=True,fold=args.fold) is not None
            key=f"fold{args.fold}_dihedral8_weighted_f1"
            result=f"Dihedral8 weighted F1 {metrics[key]:.5f}." if key in metrics else "No held-out score."
            note(f"H2 fold {args.fold} audit",f"{'Accepted' if accepted else 'Excluded'}. {result}",quota)
        return
    folder,quota=wait(FULL,args.version)
    if folder is None:
        return
    metrics=json.loads((folder/"metrics.json").read_text())
    remote_teacher=json.loads((folder/"teacher.json").read_text())
    teacher=json.loads((DEST/"teacher.json").read_text())
    assert remote_teacher["rows"]==teacher["rows"]==5250 and remote_teacher["sources"]==teacher["sources"]
    assert remote_teacher["per_class"]==teacher["pseudo_counts"]
    assert abs(remote_teacher["cutoff"]-teacher["cutoff"])<1e-8
    note("Step 1",f"Dual-T4 run collected with confidence cutoff {remote_teacher['cutoff']:.5f}.",quota)
    accepted=[]
    for seed in (2627,4817):
        report=metrics[str(seed)]
        values=read_seed(folder,seed,report)
        if values is not None:
            accepted.append(values)
        elif report.get("exit_code") or report.get("collapse"):
            note("Seed audit",f"Seed {seed} excluded after {'execution failure' if report.get('exit_code') else 'the collapse guard'}.")
    teacher_members=[np.load(DEST/f"{exp}_test_dihedral8.npy",allow_pickle=False) for exp in ("H2","H1")]
    candidates={"FINAL_B":accepted+teacher_members}
    if accepted:
        candidates["FINAL_A"]=accepted
    for name,members in candidates.items():
        audit=write_csv(name,np.mean(members,axis=0))
        assert digest(folder/"submissions"/f"submission_{name}.csv")==audit["sha256"]
    note("Step 2",f"Validated {', '.join(candidates)} with {len(accepted)} eligible full-data seeds.")
    if args.skip_extra:
        return
    version=launch_extra()
    if version is not None:
        extra,quota=wait(EXTRA,version)
        if extra is not None:
            info=json.loads((extra/"metrics.json").read_text())["2627"]
            values=read_seed(extra,2627,info,extra=True)
            if values is not None:
                write_csv("FINAL_B_plus_f4",np.mean([*candidates["FINAL_B"],values],axis=0))
                note("Step 3 complete","Validated a separate FINAL_B_plus_f4 CSV.",quota)
            else:
                note("Step 3 complete","Fixed fold 4 excluded from blends.",quota)


if __name__=="__main__":
    main()
