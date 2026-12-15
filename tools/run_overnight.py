"""Coordinate durable private Kaggle commits and collect the overnight artifacts."""
import argparse
import gzip
import hashlib
import json
import re
import subprocess
import time
from base64 import b64encode
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from build_notebooks import ROOT, OWNER, DATASET, cell, common_cells, stage, write_notebook
from build_stage_h import build, RECIPE_REVISION
from run_cv_study import CLI, OUT, PLAN, command
from run_semisupervised_suite import EXP, SAMPLE, SUITE, VIEW, PLAN_SHA, fold_source
from run_stage_h import FILES, SCREEN_QUEUE, baseline_rows, load
import run_stage_h as package
from src.an2dl import validate_submission

DEST = ROOT/"artifacts/overnight"
STATE = DEST/"jobs.json"
COLLECTOR = "overnight-collector"
ACTIVE = {"RUNNING","QUEUED","CANCEL_REQUESTED","UNSPECIFIED"}
BORROWED = (f"{OWNER}/an2dl-cv-n1-noisy-hard-full", f"{OWNER}/an2dl-cv-d1-convnext-seed4817")
LB = {"E1":.8301,"D1":.8281,"B7":.8265,"B1":.8221}
package.RESULT = DEST/"candidates"


def json_write(path,value):
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    temp.replace(path)


def persist(state):
    json_write(STATE,state)
    lines = ["# Kaggle runs","","| Recipe | Phase | Fold | Notebook | Version | State |",
             "|---|---|---:|---|---:|---|"]
    for job in state["jobs"]:
        lines.append(f"| {job['exp']} | {job['phase']} | {job['fold']} | "
                     f"[{job['slug']}](https://www.kaggle.com/code/{OWNER}/{job['slug']}) | "
                     f"{job.get('version','—')} | {job['status']}"
                     f"{' (superseded gate)' if job.get('superseded') else ''} |")
    (DEST/"runs.md").write_text("\n".join(lines)+"\n")


def decision(message):
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    print(message,flush=True)
    with (DEST/"PLAN.md").open("a") as file:
        file.write(f"\n- {timestamp} {message}\n")


def initialize():
    if STATE.is_file():
        state = load(STATE)
        for job in state["jobs"]:
            if job["phase"]=="screen" and job["spec"]["recipe_revision"]!=RECIPE_REVISION:
                job["superseded"] = True
        persist(state)
        return state
    old = load(DEST/"r2_recipes.json")["H1"]
    state = dict(deadline=time.time()+8*3600,promoted=[],jobs=[
        dict(exp="H1",phase="screen",fold=0,slug="an2dl-h1-r2-screen",version=1,status="launched",spec=old)
    ])
    persist(state)
    return state


def checked(args):
    for attempt in range(3):
        try:
            return command(args)
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired):
            if attempt == 2:
                raise
            time.sleep(10*(attempt+1))


def remote(jobs):
    refs = list(dict.fromkeys([*BORROWED, *(f"{OWNER}/{j['slug']}" for j in jobs)]))
    return json.loads(checked([CLI[0],"tools/kaggle_overnight_status.py",*refs]))


def retrieve(job):
    folder = OUT/job["slug"].removeprefix("an2dl-")
    ref = f"{OWNER}/{job['slug']}/{job['version']}"
    checked([*CLI,"kernels","output",ref,"-p",str(folder),"--file-pattern",FILES,"--page-size","200","-q"])
    fold = folder/"cv"/f"fold{job['fold']}"
    record = load(fold/"completed.json")
    assert record["fold"]==job["fold"] and record["plan_sha256"]==PLAN_SHA
    assert record["spec"]==job["spec"] and record["teachers"]==job.get("teachers",{})
    if job["phase"] != "screen":
        summary = load(fold/"metrics.json")
        if record["test"]:
            file, = fold.glob("submission_*.csv")
            assert validate_submission(file,SAMPLE,include_label_counts=False)==summary["validation"]
        else:
            assert job["fold"]==0 and "fold0_promotion_f1" in record["spec"]
            assert (not summary["sanity_gate"]["passed"] or
                    summary["dihedral8"]["weighted_f1"]<record["spec"]["fold0_promotion_f1"])
    job["folder"] = str(folder)
    job["status"] = "collected"


def refresh(state):
    pending = [j for j in state["jobs"] if j["status"]=="launched"]
    snapshot = remote(pending)
    for job in pending:
        status = snapshot["statuses"][f"{OWNER}/{job['slug']}"]
        if status["status"] == "COMPLETE":
            retrieve(job)
            decision(f"Collected [{job['slug']}](https://www.kaggle.com/code/{OWNER}/{job['slug']}) v{job['version']}.")
        elif status["status"] not in ACTIVE:
            job.update(status="failed",reason=status["failure"] or status["status"])
            decision(f"{job['slug']} ended with {job['reason']}.")
    persist(state)
    return snapshot


def launch(state, exp, phase, fold=0, teachers=None, policy="volume", resume=None):
    name,spec = build(exp,phase,fold,teachers,resume,pseudo_policy=policy)
    slug = f"an2dl-{name}"
    snapshot = refresh(state)
    if snapshot["remaining_hours"] < 4:
        state["stop"] = f"GPU quota cutoff at {snapshot['remaining_hours']:.2f} h remaining"
        decision(state["stop"])
        persist(state)
        return False
    if time.time() >= state["deadline"]:
        state["stop"] = "Eight-hour collection deadline reached"
        return False
    if sum(value["status"] in ACTIVE for value in snapshot["statuses"].values()) >= 2:
        return False
    decision(f"Attempting private commit at [recoverable URL](https://www.kaggle.com/code/{OWNER}/{slug}).")
    output = command([*CLI,"kernels","push","-p",f"/tmp/{slug}","--accelerator","NvidiaTeslaT4","-t",
                      "14400" if phase=="screen" else "28800"])
    version = re.search(r"Kernel version (\d+) successfully pushed",output)
    if version is None:
        if "Maximum batch GPU session count" in output:
            return False
        if "quota" in output.lower():
            state["stop"] = output.strip()
            decision(state["stop"])
            return False
        raise RuntimeError(output.strip())
    job = dict(exp=exp,phase=phase,fold=fold,slug=slug,spec=spec,status="launched",version=int(version[1]),
               teachers=teachers or {},policy=policy)
    state["jobs"].append(job)
    persist(state)
    decision(f"Launched [{slug}](https://www.kaggle.com/code/{OWNER}/{slug}) v{job['version']} "
             f"with {snapshot['remaining_hours']:.2f} weekly GPU hours remaining "
             f"and {snapshot['reserved_hours']:.2f} h reserved before launch.")
    return True


def screens(state):
    rows = baseline_rows()
    for row in rows:
        row["status"] = "reference"
    for exp in SCREEN_QUEUE:
        job = next((j for j in state["jobs"] if j["exp"]==exp and j["phase"]=="screen"
                    and not j.get("superseded")),None)
        if not job or job["status"]!="collected":
            rows.append(dict(exp=exp,status=job["status"] if job else "pending",
                             reason=job.get("reason") if job else None))
            continue
        m = load(Path(job["folder"])/"cv/fold0/summary.json")
        gate = m["sanity_gate"]
        assert gate["epoch"]==5 and (gate["passed"] or m["epochs_run"]==5)
        d4 = m["dihedral8"]["weighted_f1"]
        status = ("won" if d4 >= .835 else "lost") if gate["passed"] else "failed gate"
        rows.append(dict(exp=exp,model=job["spec"]["model"],size=job["spec"]["size"],
                         weights_sha256=job["spec"]["weight_sha"],status=status,
                         identity=m["identity"]["weighted_f1"],dihedral8=d4,
                         best_epoch=m["best_epoch"],epochs_run=m["epochs_run"],
                         epoch5_identity=gate["weighted_f1_identity"],epoch5_train_loss=gate["train_loss"],
                         epoch5_best_identity=gate["best_weighted_f1_identity"],
                         minutes_per_epoch=m["training_seconds"]/m["epochs_run"]/60,
                         peak_gpu_mib=m["peak_gpu_mib"],peak_gpu_reserved_mib=m["peak_gpu_reserved_mib"]))
    pd.DataFrame(rows).to_csv(DEST/"screens.csv",index=False)
    return rows[2:]


def phase_jobs(state, exp, phase):
    return sorted((j for j in state["jobs"] if j["exp"]==exp and j["phase"]==phase),key=lambda j:j["fold"])


def candidate_name(exp,phase):
    return "H0_fallback_pseudo" if phase=="fallback" else f"{exp}_{phase}"


def package_ready(state):
    records = {}
    for exp,phase in [*((e,"cv") for e in state["promoted"]), *((e,"pseudo") for e in state["promoted"]),
                      ("H0","fallback")]:
        jobs = phase_jobs(state,exp,phase)
        if len(jobs)!=5 or any(j["status"]!="collected" for j in jobs):
            continue
        name = candidate_name(exp,phase)
        report = package.RESULT/name/"metrics.json"
        if not report.is_file():
            package.package_model("H0_fallback" if phase=="fallback" else exp,
                                  "pseudo" if phase=="fallback" else phase,[Path(j["folder"]) for j in jobs])
            decision(f"Validated {name} across all five folds.")
        records[name] = load(report)
    return records


def legacy_teachers(fold):
    registry = load(EXP/"sources.json")
    return {f"an2dl-cv-{registry[exp]}":dict(exp=exp,legacy=True,
            test_sha=hashlib.sha256(fold_source(exp,fold)[0].read_bytes()).hexdigest()) for exp in ("D1","B7")}


def teacher_plan(state, winners):
    manifest = DEST/"teacher_plan.json"
    if manifest.is_file():
        return load(manifest)
    matrices = [np.load(package.RESULT/f"{exp}_cv/oof_probs.npy",allow_pickle=False) for exp in winners]
    legacy = [np.load(EXP/exp/"oof_probs.npy",allow_pickle=False) for exp in ("D1","B7")]
    def score(probs):
        return f1_score(PLAN.label,np.mean(probs,axis=0).argmax(1),average="weighted")
    standalone, ref, expanded = score(matrices),score(legacy),score(matrices+legacy)
    include = standalone <= ref and expanded > standalone
    best = max(winners,key=lambda exp:load(package.RESULT/f"{exp}_cv/metrics.json")["weighted"])
    folds = []
    for fold in range(5):
        members = {}
        for exp in winners:
            job = phase_jobs(state,exp,"cv")[fold]
            record = load(Path(job["folder"])/"cv"/f"fold{fold}"/"completed.json")
            members[job["slug"]] = dict(exp=exp,test_sha=record["test_sha"])
        if include:
            members.update(legacy_teachers(fold))
        folds.append(members)
    plan = dict(student=best,teacher_oof=standalone,E1_oof=ref,with_D1_B7=expanded,
                added_D1_B7=bool(include),folds=folds)
    json_write(manifest,plan)
    decision(f"Chose {best} for the pseudo student. Winner-only teacher OOF {standalone:.5f}; "
             f"with D1/B7 {expanded:.5f}; equal D1/B7 reference {ref:.5f}. Added D1/B7: {include}.")
    return plan


def next_fold(state, exp, phase):
    jobs = phase_jobs(state,exp,phase)
    return len(jobs) if len(jobs)<5 and not any(j["status"]=="failed" for j in jobs) else None


def make_blends(records):
    cv = [n for n in records if n.endswith("_cv")]
    pseudo = next((n for n in records if n.endswith("_pseudo")),None)
    base = cv or ([pseudo] if pseudo and "fallback" in pseudo else [])
    if not base:
        return
    best = max(base,key=lambda n:records[n]["weighted"])
    compositions = {"BL1":[best,"D1","B7"],"BL2":base}
    if cv and pseudo:
        compositions["BL3"] = [*cv,pseudo]
    for name,members in compositions.items():
        def average(file):
            paths = [((EXP if exp in ("D1","B7") else package.RESULT)/exp/file) for exp in members]
            return np.mean([np.load(path,allow_pickle=False) for path in paths],axis=0)
        records[name] = package.save_candidate(name,members,average("oof_probs.npy"),average("test_probs.npy"),{})


def collect(state, reason):
    rows = screens(state)
    records = package_ready(state)
    make_blends(records)
    submissions = DEST/"submissions"
    submissions.mkdir(exist_ok=True)
    for key in [*LB,*records]:
        name = f"submission_{key}.csv"
        path = (SUITE/"submissions"/name) if key in LB else package.RESULT/key/name
        validate_submission(path,SAMPLE,include_label_counts=False)
        (submissions/name).write_bytes(path.read_bytes())
    ledger = pd.read_csv(SUITE/"results.csv").set_index("exp_id")
    for key,value in LB.items():
        ledger.loc[key,"public_lb_weighted_f1"] = value
    for name,stats in records.items():
        fields = dict(oof_weighted_f1=stats["weighted"],oof_macro_f1=stats["macro"],fold_std=stats["fold_std"],
                      f1_class7=stats["class7"],testlike_oof_weighted_f1=stats["testlike_oof_weighted_f1"],
                      minutes=stats.get("minutes",0),submission_file=f"submission_{name}.csv",
                      notes="Private overnight candidate. Public score pending.")
        for key,value in fields.items():
            ledger.loc[name,key] = value
    ledger.to_csv(DEST/"results.csv")

    winners = [r["exp"] for r in rows if r["status"]=="won"]
    failed = [f"{r['exp']} (best F1 through epoch 5: {r['epoch5_best_identity']:.3f})"
              for r in rows if r["status"]=="failed gate"]
    lines = ["# Overnight report","",f"Collection reason: {reason}.",
             f"Completed screen winners: {', '.join(winners) or 'none yet'}. Gate failures: {', '.join(failed) or 'none recorded'}.",
             f"New validated candidates: {', '.join(records) or 'none yet'}. E1 remains the best reported public score at 0.8301.",
             "","## Suggested first three CSVs",""]
    ordered = []
    alternatives = sorted(records,key=lambda n:records[n]["weighted"],reverse=True)
    for name in alternatives:
        score = records[name]
        ordered.append((name,f"Unscored candidate with {score['weighted']:.5f} ± {score['fold_std']:.5f} weighted OOF F1."))
    seen = set()
    for name,why in ordered:
        csv = submissions/f"submission_{name}.csv"
        digest = hashlib.sha256(csv.read_bytes()).hexdigest()
        if digest not in seen:
            seen.add(digest)
            lines.append(f"- [{csv.name}](submissions/{csv.name}). {why}")
        if len(seen)==3:
            break
    if len(seen)<3:
        lines.append(f"Only {len(seen)} distinct unscored overnight candidates are ready.")
    lines += ["","Already scored references are [E1](submissions/submission_E1.csv) at 0.8301, "
              "[D1](submissions/submission_D1.csv) at 0.8281, and [B7](submissions/submission_B7.csv) at 0.8265."]
    lines += ["","## Screens","","| Run | Status | Identity F1 | Dihedral8 F1 | Best epoch | Min/epoch | Peak MiB |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        def fmt(key, precision):
            return f"{r[key]:.{precision}f}" if key in r else "—"
        lines.append(f"| {r['exp']} | {r['status']} | {fmt('identity',5)} | {fmt('dihedral8',5)} | "
                     f"{r.get('best_epoch','—')} | {fmt('minutes_per_epoch',2)} | {fmt('peak_gpu_mib',0)} |")
        if r.get("reason"):
            lines.append(f"\n{r['exp']} execution detail: {r['reason']}\n")
    if records:
        lines += ["","## Five-fold candidates","","| Candidate | Weighted OOF F1 ± fold SD |",
                  "|---|---:|"]
        lines += [f"| {key} | {value['weighted']:.5f} ± {value['fold_std']:.5f} |" for key,value in records.items()]
    lines += ["","The team retained submission control. [Notebook versions](runs.md) · [Full ledger](results.csv) · [Decisions](PLAN.md).",""]
    (DEST/"REPORT.md").write_text("\n".join(lines))


def collector():
    files = [DEST/name for name in ("REPORT.md","PLAN.md","screens.csv","runs.md","results.csv")]
    files += list((DEST/"submissions").glob("submission_*.csv"))
    contents = {str(p.relative_to(DEST)):b64encode(gzip.compress(p.read_bytes(),mtime=0)).decode() for p in files}
    digests = {str(p.relative_to(DEST)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    code = f"CONTENT={contents!r}\nEXPECTED={digests!r}\n" + '''
import base64
import gzip
root = Path("/kaggle/working")
_, sample = read_metadata(find_data_root(Path("/kaggle/input")),include_test=True)
for name, value in CONTENT.items():
    file = root/name
    file.parent.mkdir(exist_ok=True)
    data = gzip.decompress(base64.b64decode(value))
    assert hashlib.sha256(data).hexdigest() == EXPECTED[name]
    file.write_bytes(data)
    if name.startswith("submissions/"):
        validate_submission(file,sample,include_label_counts=False)
'''
    path = ROOT/"notebooks/Overnight_Collector.ipynb"
    write_notebook(path,[cell("# Overnight collector","markdown"),*common_cells(),cell(code)])
    stage(Path("/tmp")/COLLECTOR,path,COLLECTOR,"Overnight Collector",[DATASET],gpu=False)


def publish():
    from export_suite_to_kaggle import publish as publish_index
    files = [DEST/name for name in ("REPORT.md","PLAN.md","screens.csv","runs.md","results.csv")]
    files += list((DEST/"submissions").glob("submission_*.csv"))
    out = publish_index("tools/run_overnight.py",COLLECTOR,{str(p.relative_to(DEST)):p for p in files},
                        builder_args=("--build-collector",))
    json_write(DEST/"collector.json",dict(url=f"https://www.kaggle.com/code/{OWNER}/{COLLECTOR}",
                                        verified_download=str(out)))


def schedule(state):
    next_collect = 0
    while time.time() < state["deadline"] and not state.get("stop"):
        snapshot = refresh(state)
        rows = screens(state)
        for row in sorted(rows,key=lambda r:r.get("dihedral8",0),reverse=True):
            if row["status"]=="won" and len(state["promoted"])<2 and row["exp"] not in state["promoted"]:
                state["promoted"].append(row["exp"])
                decision(f"Promoted {row['exp']} at {row['dihedral8']:.5f} dihedral8 weighted F1.")
        persist(state)
        records = package_ready(state)
        if time.time() >= next_collect:
            collect(state,"In progress")
            next_collect = time.time()+300
        if snapshot["remaining_hours"]<4:
            return f"GPU quota cutoff at {snapshot['remaining_hours']:.2f} h remaining"

        screen_complete = all(r["status"] not in ("pending","launched") for r in rows)
        screening = any(j["status"]=="launched" and j["phase"]=="screen" and not j.get("superseded")
                        for j in state["jobs"])
        waiting = next((r["exp"] for r in rows if r["status"]=="pending"),None)
        started = False
        for exp in state["promoted"]:
            cv_active = any(j["status"]=="launched" for j in phase_jobs(state,exp,"cv"))
            if cv_active and waiting and not screening:
                break
            fold = next_fold(state,exp,"cv")
            if fold is not None:
                candidate = next(j for j in state["jobs"] if j["exp"]==exp and j["phase"]=="screen"
                                 and not j.get("superseded"))
                resume = candidate["slug"] if fold==0 and exp!="H1" else None
                started = launch(state,exp,"cv",fold,resume=resume)
                break
            if cv_active:
                break
        if not screening and waiting and not state.get("stop"):
            started = launch(state,waiting,"screen") or started
        if not started and not state.get("stop"):
            completed_winners = [exp for exp in state["promoted"] if f"{exp}_cv" in records]
            promoted_terminal = all(f"{exp}_cv" in records or
                                    any(j["status"]=="failed" for j in phase_jobs(state,exp,"cv"))
                                    for exp in state["promoted"])
            if completed_winners and promoted_terminal and (screen_complete or len(state["promoted"])==2):
                teacher = teacher_plan(state,completed_winners)
                exp = teacher["student"]
                fold = next_fold(state,exp,"pseudo")
                if fold is not None:
                    started = launch(state,exp,"pseudo",fold,teacher["folds"][fold])
            elif screen_complete and not state["promoted"]:
                fold = next_fold(state,"H0","fallback")
                if fold is not None:
                    started = launch(state,"H0","fallback",fold,legacy_teachers(fold),policy="fallback")
        active = any(j["status"]=="launched" for j in state["jobs"])
        occupancy = sum(info["status"] in ACTIVE for info in snapshot["statuses"].values())
        if screen_complete and not active and not started and occupancy<2:
            return state.get("stop","Requested queue reached its terminal state")
        time.sleep(20 if started else 35)
    return state.get("stop","Eight-hour collection deadline reached")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-collector",action="store_true")
    args=parser.parse_args()
    if args.build_collector:
        collector()
        return
    package.RESULT.mkdir(exist_ok=True)
    state = initialize()
    reason = "Overnight coordinator stopped"
    try:
        reason = schedule(state)
    except Exception as error:
        reason = f"Coordinator error ({error})"
        raise
    finally:
        state["collection_reason"] = reason
        persist(state)
        decision(reason)
        collect(state,reason)
        publish()


if __name__ == "__main__":
    main()
