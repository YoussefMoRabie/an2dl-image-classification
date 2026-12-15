"""Publish and verify the current CV suite as private Kaggle output versions."""
import hashlib
import json
import re
from pathlib import Path
from subprocess import run
import time

from run_cv_study import CLI, OUT, PY, command
from run_supervised_suite import SUITE
from build_suite_index import active_rows

OWNER = "youssefrabie22"


def publish(script, slug, expected, *, builder_args=()):
    run([PY, script, *builder_args], check=True)
    pushed = command([*CLI,"kernels","push","-p",f"/tmp/{slug}","-t","900"])
    number = re.search(r"Kernel version (\d+) successfully pushed",pushed)
    if number is None:
        raise RuntimeError(pushed)
    version = number[1]
    print(pushed.strip(),flush=True)
    path = OUT / f"{slug.removeprefix('an2dl-cv-')}-v{version}"
    ref = f"{OWNER}/{slug}"
    for _ in range(75):
        probe=run([*CLI,"kernels","status",ref],capture_output=True,text=True,timeout=40)
        status=probe.stdout
        if ".ERROR" in status or ".CANCEL" in status:
            raise RuntimeError(status)
        if ".COMPLETE" in status:
            result=run([*CLI,"kernels","output",f"{ref}/{version}","-p",str(path),"-q"],
                       capture_output=True,text=True,timeout=180)
            if result.returncode==0 and all((path/rel).is_file() for rel in expected):
                for rel, original in expected.items():
                    if (path/rel).read_bytes()!=original.read_bytes():
                        raise ValueError(f"Kaggle version {version} differs from local {rel}")
                return path
        time.sleep(20)
    raise TimeoutError(ref)


def main():
    exp = SUITE/"exp"
    record = SUITE/"latest_kaggle_export.json"
    digest=hashlib.sha256()
    for file in [SUITE/"results.csv", SUITE/"SUBMIT_ORDER.md",
                 *sorted(exp.glob("*/metrics.json")), *sorted(exp.glob("*/selection.json"))]:
        digest.update(str(file.relative_to(SUITE)).encode())
        digest.update(file.read_bytes())
    fingerprint=digest.hexdigest()
    if record.exists():
        saved=json.loads(record.read_text())
        if saved.get("artifact_fingerprint")==fingerprint:
            print("The current suite version was already verified",flush=True)
            return
    import pandas as pd
    table=pd.read_csv(SUITE/"results.csv")
    filenames=active_rows(table).submission_file.tolist()
    expected={f"submissions/{name}":SUITE/"submissions"/name for name in filenames}
    expected["results.csv"]=SUITE/"results.csv"
    expected["SUBMIT_ORDER.md"]=SUITE/"SUBMIT_ORDER.md"
    dest=publish("tools/build_suite_index.py","an2dl-cv-suite-index",expected)
    record.write_text(json.dumps(
        {"notebook":f"https://www.kaggle.com/code/{OWNER}/an2dl-cv-suite-index",
         "verified_download":str(dest),"validated_files":len(filenames),
         "artifact_fingerprint":fingerprint},indent=2)+"\n")
    print("Verified",len(filenames),"private submissions",flush=True)


if __name__=="__main__":
    main()
