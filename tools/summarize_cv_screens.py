"""Record the paired screening rule and timings separately from full OOF scores."""
import json
from pathlib import Path
import pandas as pd
from run_cv_study import OUT, PLAN, score_screen
from score_cv import read_run

SUITE = Path("artifacts/experiment-suite")
RUNS = {"B2":"native","B3":"b3-crop208","B4":"b4-ema999","B4a":"b4a-ema99",
        "B4b":"b4b-ema995","B5":"b5-llrd075","B6":"b6-mixup","B7":"b7-small","B9":"b9-swin",
        "D1-uncapped":"d1-preview-fixed","D1-cap1":"d1-capped1-screen"}


if __name__ == "__main__":
    base,_ = read_run([OUT/"e03-baseline"],PLAN)
    output=[]
    for exp, slug in RUNS.items():
        run = OUT/slug
        if not (run/".retrieved").is_file():
            continue
        info = SUITE/f"{exp}_screen.json"
        parent = json.loads(info.read_text())["parent"] if info.exists() else "B1"
        if parent!="B1":
            # Later configurations must use the gains persisted against their actual parent.
            gains = json.loads(info.read_text())["fold_gains"]
        else:
            gains=score_screen(run,base["dihedral8"])
        meta = dict(exp_id=exp,parent=parent,fold0_gain=gains[0],fold1_gain=gains[1],
                    mean_gain=sum(gains)/2,advance=sum(gains)/2>.003 and min(gains)>=-.015)
        for fold in (0,1):
            folder=run/"cv"/f"fold{fold}"
            marker=json.loads((folder/"completed.json").read_text())
            meta[f"fold{fold}_minutes"]=marker["wall_seconds"]/60
            path=folder/"pseudo_counts.json"
            if path.exists():
                counts=json.loads(path.read_text())["per_class"]
                meta[f"fold{fold}_pseudo_count"]=sum(counts)
        output.append(meta)
    pd.DataFrame(output).to_csv(SUITE/"screening_gate.csv",index=False)
