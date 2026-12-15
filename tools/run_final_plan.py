"""Finish H2, select the final pseudo-label student, and stage private CSVs."""
import argparse
import gzip
import hashlib
import json
import re
import time
from base64 import b64encode
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from build_notebooks import DATASET, OWNER, ROOT, cell, common_cells, stage, write_notebook
from build_stage_h import build
from run_cv_study import CLI, command
from run_overnight import ACTIVE, checked, retrieve
from run_semisupervised_suite import SAMPLE
import run_stage_h as package
from src.an2dl import validate_submission

DEST = ROOT/"artifacts/final-plan"
STATE = DEST/"jobs.json"
REPORT = DEST/"REPORT.md"
INDEX = "an2dl-final-collector"
package.RESULT = DEST/"candidates"


def read(path):
    return json.loads(path.read_text())


def save(path,value):
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    temp.replace(path)


def snapshot(jobs):
    refs = [f"{OWNER}/{job['slug']}" for job in jobs if job["status"]=="launched"]
    return json.loads(checked([CLI[0],"tools/kaggle_overnight_status.py",*refs]))


def note(step,description,quota=None):
    quota = snapshot([]) if quota is None else quota
    stamp = datetime.now(ZoneInfo("Europe/Rome")).strftime("%m-%d %H:%M CET")
    with REPORT.open("a") as out:
        out.write(f"| {stamp} {step} | {quota['used_hours']:.2f} | {quota['remaining_hours']:.2f} | {description} |\n")
    print(step,description,flush=True)


def start_state():
    if STATE.is_file():
        return read(STATE)
    prior = read(ROOT/"artifacts/overnight/jobs.json")
    jobs = [job for job in prior["jobs"] if job["exp"] in ("H1","H2") and job["phase"]=="cv"]
    jobs.append(dict(exp="H2",phase="cv",fold=2,slug="an2dl-h2-r4-cv-f2",
                     spec=read(DEST/"h2_specs.json")["2"],status="launched",version=1,teachers={}))
    state = dict(jobs=jobs)
    save(STATE,state)
    note("H2 fold 2",f"[Private T4 commit](https://www.kaggle.com/code/{OWNER}/an2dl-h2-r4-cv-f2) v1 launched.")
    return state


def folds(state,exp,phase):
    return sorted((j for j in state["jobs"] if j["exp"]==exp and j["phase"]==phase),
                  key=lambda j:j["fold"])


def refresh(state):
    meter = snapshot(state["jobs"])
    for job in state["jobs"]:
        if job["status"]!="launched":
            continue
        status = meter["statuses"][f"{OWNER}/{job['slug']}"]
        if status["status"]=="COMPLETE":
            retrieve(job)
            save(STATE,state)
            folder = Path(job["folder"])/"cv"/f"fold{job['fold']}"
            result = read(folder/"summary.json")
            details = f"dihedral8 F1 {result['dihedral8']['weighted_f1']:.5f}, {result['epochs_run']} epochs"
            counts = folder/"pseudo_counts.json"
            if counts.is_file():
                details += f", {read(counts)['total']:,} pseudo-labels"
            note(f"{job['exp']} {job['phase']} fold {job['fold']} collected",details,meter)
        elif status["status"] not in ACTIVE:
            job.update(status="failed",reason=status["failure"] or status["status"])
            save(STATE,state)
            note(f"{job['exp']} {job['phase']} fold {job['fold']} stopped",
                 job["reason"].replace("|","/").replace("\n"," "),meter)
    return meter


def stage_h2(fold):
    spec = read(DEST/"h2_specs.json")[str(fold)]
    slug = f"an2dl-h2-r4-cv-f{fold}"
    dest = Path("/tmp")/slug
    notebook = ROOT/"notebooks"/f"cv_h2-cv-f{fold}.ipynb"
    assert spec["code_sha"] in notebook.read_text()
    stage(dest,notebook,slug,f"AN2DL H2 r4 cv f{fold}",[DATASET],
          [f"{OWNER}/an2dl-recipe-e03-f1"])
    meta = dest/"kernel-metadata.json"
    config = read(meta)
    config["enable_internet"] = True
    save(meta,config)
    return slug,spec


def launch(state,exp,phase,fold,teachers=None):
    if phase=="cv":
        slug,spec = stage_h2(fold)
    else:
        name,spec = build(exp,phase,fold,teachers,final=True)
        slug = f"an2dl-{name}"
    meter = snapshot(state["jobs"])
    if sum(s["status"] in ACTIVE for s in meter["statuses"].values())>=2:
        return False
    if meter["remaining_hours"]<=0:
        state["stop"] = "Kaggle weekly GPU quota exhausted"
        save(STATE,state)
        return False
    url = f"https://www.kaggle.com/code/{OWNER}/{slug}"
    print("Submitting",url,flush=True)
    limit = "28800" if phase=="cv" else "42300"
    result = command([*CLI,"kernels","push","-p",f"/tmp/{slug}","--accelerator","NvidiaTeslaT4","-t",limit])
    version = re.search(r"Kernel version (\d+) successfully pushed",result)
    if not version:
        if ("Maximum batch GPU session count" in result or
            ("already" in result.lower() and "running" in result.lower())):
            return False
        if "quota" in result.lower():
            state["stop"] = result.strip()
            save(STATE,state)
            return False
        raise RuntimeError(result.strip())
    job = dict(exp=exp,phase=phase,fold=fold,slug=slug,spec=spec,teachers=teachers or {},
               status="launched",version=int(version[1]))
    previously = next((old for old in state["jobs"] if old["slug"]==slug),None)
    if previously:
        job["retry"] = previously.get("retry",0)+1
        state["jobs"].remove(previously)
    state["jobs"].append(job)
    save(STATE,state)
    note(f"{exp} {phase} fold {fold}",f"[Private T4 commit]({url}) v{version[1]} launched.",meter)
    return True


def package_cv(state,exp,phase):
    jobs = folds(state,exp,phase)
    if len(jobs)!=5 or any(j["status"]!="collected" for j in jobs):
        return False
    key = f"{exp}_{phase}"
    path = package.RESULT/key/"metrics.json"
    if not path.is_file():
        report = package.package_model(exp,phase,[Path(j["folder"]) for j in jobs])
        if phase=="cv" and exp=="H2":
            export(key,key)
        note(key,f"Validated five-fold weighted OOF F1 {report['weighted']:.5f} ± {report['fold_std']:.5f}.")
    return True


def teacher_set(state,fold,h1_only=False):
    sources = {}
    for exp in (("H1",) if h1_only else ("H1","H2")):
        job = next(j for j in folds(state,exp,"cv") if j["fold"]==fold and j["status"]=="collected")
        record = read(Path(job["folder"])/"cv"/f"fold{fold}"/"completed.json")
        sources[job["slug"]] = dict(exp=exp,test_sha=record["test_sha"])
    return sources


def export(source,target):
    file = package.RESULT/source/f"submission_{source}.csv"
    dest = DEST/"submissions"/f"submission_{target}.csv"
    dest.write_bytes(file.read_bytes())
    return validate_submission(dest,SAMPLE,include_label_counts=False)


def finish(student):
    pick = f"{student}_pseudo"
    single = export(pick,"FINAL_single")
    members = [pick,"H2_cv","H1_cv"]
    def average(file):
        return np.mean([np.load(package.RESULT/key/file,allow_pickle=False) for key in members],axis=0)
    blend = package.save_candidate("FINAL_blend",members,average("oof_probs.npy"),
                                   average("test_probs.npy"),{})
    export("FINAL_blend","FINAL_blend")
    report = read(package.RESULT/pick/"metrics.json")
    save(DEST/"selection.json",dict(single=pick,single_sha256=single["sha256"],
                                    blend=members,weights=[1/3]*3,
                                    blend_sha256=blend["validation"]["sha256"],offsets=[0]*10,
                                    single_oof=report["weighted"],single_fold_std=report["fold_std"],
                                    blend_oof=blend["weighted"],blend_fold_std=blend["fold_std"]))
    note("Final CSVs",f"{student} single OOF {report['weighted']:.5f} ± {report['fold_std']:.5f}; "
         f"equal blend OOF {blend['weighted']:.5f} ± {blend['fold_std']:.5f}. Both verified.")


def capacity_candidates(jobs, requested):
    by_fold = {job["fold"]:job for job in jobs}
    for fold in requested:
        job = by_fold.get(fold)
        if job is None:
            yield fold
        elif job["status"]=="failed" and job.get("retry",0)<1:
            yield fold


def schedule(state):
    package_cv(state,"H1","cv")
    while not state.get("stop"):
        meter = refresh(state)
        if not package_cv(state,"H2","cv"):
            pending = folds(state,"H2","cv")
            inherited = next(j for j in pending if j["fold"]==1)
            inherited_ref = f"{OWNER}/{inherited['slug']}"
            if (state.get("recover_stalled_h2_fold1") and not inherited.get("retry") and
                meter["statuses"].get(inherited_ref,{}).get("status")=="QUEUED" and
                sum(x["status"] in ACTIVE for x in meter["statuses"].values())<2):
                if launch(state,"H2","cv",1):
                    note("H2 fold 1 recovery","Recommitted the unchanged notebook after its original queue entry stalled.")
                    continue
            for fold in capacity_candidates(pending,range(1,5)):
                launch(state,"H2","cv",fold)
                if state.get("stop"):
                    break
            if any(j["status"]=="failed" and j.get("retry",0)>0 for j in pending):
                if not any(j["status"]=="launched" for j in pending):
                    if not folds(state,"V2L","pseudo"):
                        note("H1-only exception","H2 could not be completed. Using the authorized H1-only fold-0 teacher.")
                        launch(state,"V2L","pseudo",0,teacher_set(state,0,h1_only=True))
                    elif folds(state,"V2L","pseudo")[0]["status"] in ("collected","failed"):
                        return "H2 prerequisites unavailable. Final five-fold exports require H2"
            time.sleep(35)
            continue
        probe = folds(state,"V2L","pseudo")
        if not probe:
            launch(state,"V2L","pseudo",0,teacher_set(state,0))
        elif probe[0]["status"]=="failed" and probe[0].get("retry",0)<1:
            launch(state,"V2L","pseudo",0,teacher_set(state,0))
        elif probe[0]["status"] in ("collected","failed"):
            if "student" not in state:
                result = None
                if probe[0]["status"]=="collected":
                    result = read(Path(probe[0]["folder"])/"cv/fold0/summary.json")
                promoted = (result is not None and result["sanity_gate"]["passed"] and
                            result["dihedral8"]["weighted_f1"]>=.8446)
                state["student"] = "V2L" if promoted else "H2"
                save(STATE,state)
                score = "unavailable after failed commits" if result is None else f"{result['dihedral8']['weighted_f1']:.5f}"
                note("Fold-0 decision",f"V2-L dihedral8 F1 {score}. Continuing with {state['student']}.")
            student = state["student"]
            if package_cv(state,student,"pseudo"):
                finish(student)
                return "Final CSVs validated"
            jobs = folds(state,student,"pseudo")
            for fold in capacity_candidates(jobs,range(1,5) if student=="V2L" else range(5)):
                launch(state,student,"pseudo",fold,teacher_set(state,fold))
                if state.get("stop"):
                    break
            if any(j["status"]=="failed" and j.get("retry",0)>0 for j in jobs):
                if not any(j["status"]=="launched" for j in jobs):
                    return "A required final student fold failed twice"
        time.sleep(35)
    return state["stop"]


def files():
    return [REPORT,*(DEST/"submissions").glob("*.csv"),
            *(path for path in (DEST/"selection.json",) if path.is_file())]


def build_index():
    blobs = {str(file.relative_to(DEST)):b64encode(gzip.compress(file.read_bytes(),mtime=0)).decode()
             for file in files()}
    code = f"BLOBS={blobs!r}\n" + '''
import base64
import gzip
out = Path("/kaggle/working")
_, sample = read_metadata(find_data_root(Path("/kaggle/input")), include_test=True)
for name, data in BLOBS.items():
    path = out / name
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(gzip.decompress(base64.b64decode(data)))
    if path.suffix == ".csv":
        validate_submission(path,sample,include_label_counts=False)
'''
    notebook = ROOT/"notebooks/Final_plan_collector.ipynb"
    write_notebook(notebook,[cell("# Private final model outputs","markdown"),*common_cells(),cell(code)])
    stage(Path("/tmp")/INDEX,notebook,INDEX,"AN2DL Final Collector",[DATASET],gpu=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-index",action="store_true")
    args=parser.parse_args()
    if args.build_index:
        build_index()
        return
    package.RESULT.mkdir(exist_ok=True)
    state = start_state()
    (DEST/"submissions").mkdir(exist_ok=True)
    reason = schedule(state)
    note("Collection",reason)
    from export_suite_to_kaggle import publish
    result=publish("tools/run_final_plan.py",INDEX,{str(f.relative_to(DEST)):f for f in files()},
                   builder_args=("--build-index",))
    save(DEST/"collector.json",dict(url=f"https://www.kaggle.com/code/{OWNER}/{INDEX}",verified=str(result)))


if __name__ == "__main__":
    main()
