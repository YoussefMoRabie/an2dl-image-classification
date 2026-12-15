"""Enforce the Rome-time recovery checkpoints for Final Investment."""
import json
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np

from build_notebooks import OWNER, ROOT
from build_investment import FULL, build
from collect_investment import snapshot, note
from investment_inputs import DEST, SAMPLE, digest
from run_cv_study import CLI, command

ROME = ZoneInfo("Europe/Rome")
STATE = DEST/"queue_watch.json"


def wait_until(hour,minute):
    now = datetime.now(ROME)
    end = now.replace(hour=hour,minute=minute,second=0,microsecond=0)
    while (delay := (end-datetime.now(ROME)).total_seconds())>0:
        time.sleep(min(30,delay))


def prepare_team():
    fallback=build("single")
    folder=DEST/"team"
    folder.mkdir(exist_ok=True)
    bundle=folder/"investment_teacher_bundle.npz"
    np.savez_compressed(bundle,test_ids=np.asarray(SAMPLE.id.tolist(),dtype=str),
                        H1=np.load(DEST/"H1_test_dihedral8.npy",allow_pickle=False),
                        H2=np.load(DEST/"H2_test_dihedral8.npy",allow_pickle=False))
    portable=build("full",portable_sha=digest(bundle))
    (ROOT/"TEAM_RUNS.md").write_text(f"""# AN2DL team run

Coordinate one active team run. The dual-T4 notebook starts seeds 2627 and 4817 in separate processes, one per GPU. It uses the 4,328 training images, adds the same 5,250 hard pseudo-labels and writes validated seed CSVs and final blends under `/kaggle/working`.

- [Original private Kaggle commit](https://www.kaggle.com/code/{OWNER}/{FULL}) for teammates who already have access to its inputs.
- [Portable dual-T4 notebook](notebooks/{portable}.ipynb) and [probability input bundle](artifacts/final-investment/team/investment_teacher_bundle.npz) for a teammate using their own Kaggle quota.
- [Single-GPU fallback notebook](notebooks/{fallback}.ipynb), configured for seed 2627 and at least 15 GB of CUDA memory.

For the portable run, import the notebook privately, attach the organizer-authorized competition images and CSVs, and attach the probability bundle as a private input. Keep the original bundle filename. The notebook checks its SHA-256 and the full test ID order. Enable internet for the pinned public timm checkpoint, choose **GPU T4 ×2**, and use **Save & Run All**.

Keep the notebook and derived probabilities within the registered competition team. Return the notebook URL/version and `metrics.json` to the team. The agreement threshold for each full-data seed is 85% against H1. The notebook exports candidates without submitting them to the leaderboard.

Kaggle retired native P100 sessions. The single-process fallback accepts any available CUDA GPU with at least 15 GB, including a P100 on an authorized separate host if one is available. [Kaggle accelerator announcement](https://www.kaggle.com/product-announcements/735239)
""")
    return portable,fallback


def state_write(state):
    temp=STATE.with_suffix(".part")
    temp.write_text(json.dumps(state,indent=2)+"\n")
    temp.replace(STATE)


def meter_status():
    quota=snapshot(FULL)
    return quota,quota["statuses"][f"{OWNER}/{FULL}"]["status"]


def main():
    state=json.loads(STATE.read_text()) if STATE.is_file() else {"version":1,"retry_attempted":False}
    state_write(state)
    replacement_collector=None
    wait_until(16,0)
    quota,status=meter_status()
    state["16:00"]=status
    if status=="QUEUED":
        run_id=state.get("verified_editor_run_id")
        if run_id and not state.get("cancel_attempted"):
            state["cancel_attempted"]=True
            state_write(state)
            result=subprocess.run([CLI[0],"tools/kaggle_overnight_status.py","--cancel-session",str(run_id)],
                                  capture_output=True,text=True,timeout=45)
            if result.returncode:
                note("16:00 Rome","Still queued. Kaggle did not accept a cancellation through its public session API.",quota)
            else:
                note("16:00 Rome","Still queued. Requested cancellation of the exact v1 session shown in the editor.",quota)
        else:
            note("16:00 Rome","Still queued. Waiting for confirmed cancellation before the one replacement.",quota)
    elif status not in ("CANCEL_REQUESTED","CANCEL_ACKNOWLEDGED"):
        note("16:00 Rome",f"Commit status {status}; replacement condition was not met.",quota)
    state_write(state)
    until=datetime.now(ROME).replace(hour=16,minute=30,second=0,microsecond=0)
    while True:
        quota,status=meter_status()
        if status=="CANCEL_ACKNOWLEDGED" and not state["retry_attempted"]:
            state["retry_attempted"]=True
            state_write(state)
            response=command([*CLI,"kernels","push","-p",f"/tmp/{FULL}",
                              "--accelerator","NvidiaTeslaT4","-t","41400"])
            match=re.search(r"Kernel version (\d+) successfully pushed",response)
            if match:
                version=int(match[1])
                state["version"]=version
                note("API replacement",f"Confirmed cancellation and committed [dual-T4 notebook](https://www.kaggle.com/code/{OWNER}/{FULL}) v{version} once.",quota)
                path=DEST/"replacement_collector.log"
                with path.open("a") as logfile:
                    replacement_collector=subprocess.Popen([str(ROOT/".venv-train/bin/python"),"-u",
                        "tools/collect_investment.py","--version",str(version)],
                        stdout=logfile,stderr=subprocess.STDOUT)
            else:
                note("API replacement",response.strip().replace("|","/").replace("\n"," "),quota)
            state_write(state)
        if datetime.now(ROME)>=until or status in ("RUNNING","COMPLETE"):
            break
        time.sleep(25)
    quota,status=meter_status()
    at_cutoff=datetime.now(ROME)>=until
    state["16:30" if at_cutoff else "resolved_before_16:30"]=status
    if at_cutoff and status in ("QUEUED","CANCEL_ACKNOWLEDGED","CANCEL_REQUESTED"):
        prepare_team()
        note("16:30 Rome",f"Commit status {status}. Prepared the 15 GB single-GPU fallback and TEAM_RUNS.md. Native P100 is retired on Kaggle.",quota)
    else:
        note("Queue resolved",f"Commit status {status}.",quota)
    state_write(state)
    if replacement_collector is not None:
        replacement_collector.wait()


if __name__=="__main__":
    main()
