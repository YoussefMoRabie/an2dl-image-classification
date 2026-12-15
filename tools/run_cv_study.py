"""Run the private grouped CV sweep and stage the resulting submission."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from score_cv import COLS, VIEWS, metrics, read_run

PY = sys.executable
CLI = [".venv/bin/python", ".venv/bin/kaggle"]
OUT = Path("artifacts/cv-study")
PLAN = pd.read_csv("artifacts/recipe-study/fold_plan.csv")
EXPERIMENTS = [
    ("native", "image_size=256"),
    ("crop192", "image_size=256,crop_size=192"),
    ("crop208", "image_size=256,crop_size=208"),
    ("ema999", "ema_decay=.999"),
    ("llrd07", "layer_lr_decay=.7"),
    ("llrd08", "layer_lr_decay=.8"),
    ("small", 'backbone="convnext_small",batch_size=16'),
    ("mixup", "mixup_alpha=.2"),
    ("longer", "epochs=24"),
]


def command(args):
    timeout = 1800 if args[2:4] == ["kernels", "output"] else 480
    p = subprocess.run(args, check=True, capture_output=True, text=True, timeout=timeout)
    return p.stdout


def run(name, flags=(), existing=False, limit=3300, submit_only=False, staged=False,
        slug_prefix="an2dl-cv-", file_pattern=None):
    slug = slug_prefix + name
    ref = "youssefrabie22/" + slug
    dest = OUT / name
    done = dest / ".retrieved"
    if done.is_file():
        return dest
    if not existing:
        probe = subprocess.run([*CLI, "kernels", "status", ref], capture_output=True, text=True)
        existing = any(f".{state}" in probe.stdout for state in ("QUEUED","RUNNING","COMPLETE"))
    if not existing:
        if not submit_only and not staged:
            command([PY,"tools/build_cv.py",name,*flags])
        args = ["--accelerator","NvidiaTeslaT4"] if not submit_only else []
        launch_deadline = time.monotonic() + limit
        while True:
            output = command([*CLI,"kernels","push","-p","/tmp/"+slug,*args,"-t",str(limit)]).strip()
            if "Kernel push error" not in output:
                print(output,flush=True)
                break
            if "Maximum batch GPU session count" not in output or time.monotonic() >= launch_deadline:
                raise RuntimeError(output)
            print(f"{ref} waiting for a Kaggle GPU slot",flush=True)
            time.sleep(45)
    until=time.monotonic()+limit+900
    while time.monotonic()<until:
        probe = subprocess.run([*CLI,"kernels","status",ref],capture_output=True,text=True,timeout=45)
        if probe.returncode:
            time.sleep(20)
            continue
        status = probe.stdout
        if ".COMPLETE" in status:
            break
        if ".ERROR" in status or ".CANCEL" in status:
            raise RuntimeError(status)
        time.sleep(20)
    else:
        raise TimeoutError(ref)
    output = [*CLI,"kernels","output",ref,"-p",str(dest),"--page-size","200","-q"]
    if file_pattern is not None:
        output += ["--file-pattern",file_pattern]
    command(output)
    done.touch()
    print("Downloaded",name,flush=True)
    return dest


def score_screen(folder, baseline):
    vals = pd.concat([pd.read_csv(folder/"cv"/f"fold{k}"/"oof_dihedral8.csv") for k in (0,1)])
    ref = PLAN.assign(pred=baseline.argmax(1)).loc[PLAN.fold.isin((0,1)),["id","label","pred"]]
    vals=vals.merge(ref,on=["id","label"],validate="one_to_one")
    assert len(vals)==int(PLAN.fold.isin((0,1)).sum())
    p = vals[COLS].to_numpy().argmax(1)
    return [float(f1_score(vals.label[m],p[m],average="weighted") -
                  f1_score(vals.label[m],vals.pred[m],average="weighted")) for m in (vals.fold.eq(k) for k in (0,1))]


def main():
    OUT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(2) as pool:
        archived=pool.submit(run,"e03-baseline",existing=True,limit=6000)
        native=pool.submit(run,"native",existing=True)
        b_root = native.result()
        base_root = archived.result()
        base,_=read_run([base_root],PLAN)
        y=PLAN.label.to_numpy()
        folds=PLAN.fold.to_numpy()
        for v,scores in base.items():
            print("baseline",v,metrics(y,scores,folds)["weighted"],flush=True)
        b2 = pool.submit(run,"b2-baseline",("--reuse","--test"),limit=6000)
        settings_by_name=dict(EXPERIMENTS)
        screens={}
        for name, settings in EXPERIMENTS:
            if name=="longer":
                latest=[json.loads((base_root/"cv"/f"fold{k}"/"summary.json").read_text()) for k in range(5)]
                if not any(s["best_epoch"]>=s["epochs_run"]-1 for s in latest):
                    continue
            try:
                root=b_root if name=="native" else run(name,("--folds","0","1","--settings",settings))
                screens[name]=score_screen(root,base["dihedral8"])
            except (RuntimeError,TimeoutError,subprocess.SubprocessError) as error:
                screens[name]={"error":str(error)}
            (OUT/"screens.json").write_text(json.dumps(screens,indent=2)+"\n")
            print("screen",name,screens[name],flush=True)
        qualified=[n for n,g in screens.items() if isinstance(g,list) and min(g)>0 and np.mean(g)>=.005]
        # Confirm at most one Tiny recipe and the Small backbone on the full five folds.
        tiny=max((n for n in qualified if n!="small"),key=lambda n:np.mean(screens[n]),default=None)
        models={"convnext-tiny":base_root,"efficientnet-b2":b2.result()}
        completed=dict(models)
        for name in filter(None,(tiny,"small")):
            if name!="small" and name not in qualified:
                continue
            root=run(name+"-full",("--test","--settings",settings_by_name[name]),limit=7600)
            completed[name]=root
            if name=="small":
                models["convnext-small"]=root
            else:
                from followup import interval
                trial,_=read_run([root],PLAN)
                v=max(trial,key=lambda v:f1_score(y,trial[v].argmax(1),average="weighted"))
                b=max(base,key=lambda v:f1_score(y,base[v].argmax(1),average="weighted"))
                p,q=trial[v].argmax(1),base[b].argmax(1)
                gain=f1_score(y,p,average="weighted")-f1_score(y,q,average="weighted")
                if gain>=.005 and interval(y,p,q)[0]>=0:
                    models["convnext-tiny"]=root
        subprocess.run([PY,"tools/score_cv.py",*[f"{n}={p}" for n,p in completed.items()],
                        "--output",str(OUT/"comparison")],check=True)
        subprocess.run([PY,"tools/score_cv.py",*[f"{n}={p}" for n,p in models.items()],
                        "--output",str(OUT)],check=True)
        subprocess.run([PY,"tools/build_cv_submission.py",OUT/"selection.json",
                        *[f"{n}=an2dl-cv-{p.name}" for n,p in models.items()]],check=True)
        dest = run("final-submission",limit=900,submit_only=True)
        subprocess.run([PY,"tools/finalize_submission.py",dest,"--destination",OUT/"deliverable"],check=True)
        (OUT/"deliverable"/"selection.json").write_bytes((dest/"selection.json").read_bytes())

if __name__=="__main__":
    main()
