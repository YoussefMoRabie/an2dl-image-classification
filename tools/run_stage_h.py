"""Screen Stage H privately, then stage selected CV and pseudo-label submissions."""
import argparse
import gzip
import hashlib
import json
from base64 import b64encode

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from build_notebooks import DATASET, ROOT, cell, common_cells, stage, write_notebook
from build_stage_h import RECIPE_REVISION, build
from run_cv_study import OUT, PLAN, run
from run_semisupervised_suite import SAMPLE, PLAN_SHA, report_weighted
from score_cv import COLS, metrics, read_run
from src.an2dl import validate_submission

RESULT = ROOT/"artifacts/stage-h"
SCREEN_QUEUE = ("H1","H0","H3","H2","H4","H5")
PREFIX = "an2dl-"
VIEW = "dihedral8"
FILES = r"(cv/.*\.(json|csv|npy)|.*\.log)$"
INDEX = "an2dl-cv-stage-h-index"


def load(path):
    return json.loads(path.read_text())


def save(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def baseline_rows():
    rows = []
    held = PLAN.loc[PLAN.fold.eq(0),["id","label","fold"]].reset_index(drop=True)
    for exp, source in {"B1":"e03-baseline","D1":"d1-hard"}.items():
        folder = OUT/source/"cv/fold0"
        row = dict(exp=exp,model="torchvision.convnext_tiny",size=224)
        summary = load(folder/"summary.json")
        for view in ("identity",VIEW):
            probs = pd.read_csv(folder/f"oof_{view}.csv")
            pd.testing.assert_frame_equal(probs[held.columns],held)
            assert np.isfinite(probs[COLS]).all().all()
            row[view] = f1_score(held.label,probs[COLS].to_numpy().argmax(1),average="weighted")
        row.update(best_epoch=summary["best_epoch"],minutes_per_epoch=summary["training_seconds"]/summary["epochs_run"]/60)
        rows.append(row)
    return rows


def write_screens(rows):
    frame = pd.DataFrame(rows)
    for exp in ("B1","D1"):
        score = frame.loc[frame.exp.eq(exp),VIEW].iloc[0]
        frame[f"delta_vs_{exp}"] = frame[VIEW]-score
    frame.to_csv(RESULT/"screens.csv",index=False)


def train(exp, phase, fold, teachers=None, resume=None):
    name,spec = build(exp,phase,fold,teachers,resume)
    root = run(name,staged=True,limit=4*3600 if phase=="screen" else 8*3600,
               slug_prefix=PREFIX,file_pattern=FILES)
    folder = root/"cv"/f"fold{fold}"
    record = load(folder/"completed.json")
    assert record["spec"] == spec and record["fold"] == fold and record["plan_sha256"] == PLAN_SHA
    assert record["teachers"] == (teachers or {}) and record["screen"] == (phase=="screen")
    return root,record


def save_candidate(name, members, oof, test, metadata):
    assert test.shape == (len(SAMPLE),10) and np.isfinite(test).all()
    assert (test >= 0).all() and np.allclose(test.sum(1),1,atol=1e-5)
    folder = RESULT/name
    folder.mkdir(exist_ok=True)
    np.save(folder/"test_probs.npy",test)
    np.save(folder/"oof_probs.npy",oof)
    file = folder/f"submission_{name}.csv"
    frame = SAMPLE.assign(label=test.argmax(1))
    overrides = pd.read_csv(ROOT/"artifacts/cv-study/duplicate-audit/duplicate_label_overrides.csv",
                            dtype={"id":str}).set_index("id").label
    assert overrides.index.is_unique and overrides.index.isin(frame.id).all()
    matched = frame.id.isin(overrides.index)
    frame.loc[matched,"label"] = frame.id[matched].map(overrides).to_numpy(dtype=int)
    frame.to_csv(file,index=False)
    stats = metrics(PLAN.label.to_numpy(),oof,PLAN.fold.to_numpy())
    stats.update(report_weighted(oof),validation=validate_submission(file,SAMPLE,include_label_counts=False),
                 **metadata)
    save(folder/"metrics.json",stats)
    save(folder/"selection.json",dict(members=[[m,VIEW] for m in members],
         weights=[1/len(members)]*len(members),log_probability_offsets=[0]*10))
    return stats


def package_model(exp, phase, roots):
    oof,seconds = read_run(roots,PLAN)
    test, counts = [], []
    for fold, root in enumerate(roots):
        folder = root/"cv"/f"fold{fold}"
        pd.testing.assert_series_equal(pd.read_csv(folder/"test_ids.csv",dtype=str).id,SAMPLE.id)
        path = folder/f"test_{VIEW}.npy"
        assert hashlib.sha256(path.read_bytes()).hexdigest()==load(folder/"completed.json")["test_sha"]
        probability = np.load(path,allow_pickle=False)
        assert probability.shape==(len(SAMPLE),10) and np.isfinite(probability).all()
        assert (probability>=0).all() and np.allclose(probability.sum(1),1,atol=1e-5)
        test.append(probability)
        if phase == "pseudo":
            counts.append(load(folder/"pseudo_counts.json"))
    return save_candidate(f"{exp}_{phase}",[exp],oof[VIEW],np.mean(test,axis=0),
                          dict(minutes=sum(seconds)/60,pseudo_counts=counts))


def publish():
    from export_suite_to_kaggle import publish as publish_index
    expected = {p.name:p for p in RESULT.glob("*/submission_*.csv")}
    for name in ("screens.csv","selection.json","results.csv"):
        path = RESULT/name
        if path.is_file():
            expected[name] = path
    publish_index("tools/run_stage_h.py",INDEX,expected,builder_args=("--build-index",))


def build_index():
    csvs = {p.name:b64encode(gzip.compress(p.read_bytes(),mtime=0)).decode()
            for p in RESULT.glob("*/submission_*.csv")}
    other = {name:(RESULT/name).read_text() for name in ("screens.csv","selection.json","results.csv")
             if (RESULT/name).is_file()}
    expected = {p.name: load(p.parent/"metrics.json")["validation"]["sha256"]
                for p in RESULT.glob("*/submission_*.csv")}
    code = f"FILES={csvs!r}\nREPORTS={other!r}\nEXPECTED={expected!r}\n" + '''
import base64
import gzip
out = Path("/kaggle/working")
_, sample = read_metadata(find_data_root(Path("/kaggle/input")),include_test=True)
for name, content in FILES.items():
    file = out/name
    file.write_bytes(gzip.decompress(base64.b64decode(content)))
    assert validate_submission(file,sample,include_label_counts=False)["sha256"] == EXPECTED[name]
for name, content in REPORTS.items():
    (out/name).write_text(content)
'''
    notebook = ROOT/"notebooks/Stage_H_submission_index.ipynb"
    write_notebook(notebook,[cell("# Stage H private outputs","markdown"),*common_cells(),cell(code)])
    stage(Path("/tmp")/INDEX,notebook,INDEX,"AN2DL CV Stage H Index",[DATASET],gpu=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-index",action="store_true")
    parser.add_argument("--include-336",action="store_true")
    args = parser.parse_args()
    RESULT.mkdir(exist_ok=True)
    # The publisher invokes this script to generate the notebook.
    if args.build_index:
        build_index()
        return
    rows = baseline_rows()
    write_screens(rows)
    for exp in (*SCREEN_QUEUE, *(("H3b",) if args.include_336 else ())):
        root,record = train(exp,"screen",0)
        report = load(root/"cv/fold0/summary.json")
        gate = report["sanity_gate"]
        assert gate["epoch"] == 5 and (gate["passed"] or report["epochs_run"] == 5)
        spec = record["spec"]
        rows.append(dict(exp=exp,model=spec["model"],size=spec["size"],weights_sha256=spec["weight_sha"],
                         revision=spec["revision"],timm=spec["timm"] if spec["revision"] else None,
                         identity=report["identity"]["weighted_f1"],dihedral8=report[VIEW]["weighted_f1"],
                         best_epoch=report["best_epoch"],epochs_run=report["epochs_run"],
                         gate_passed=gate["passed"],epoch5_identity=gate["weighted_f1_identity"],
                         epoch5_best_identity=gate["best_weighted_f1_identity"],
                         epoch5_train_loss=gate["train_loss"],
                         minutes_per_epoch=report["training_seconds"]/report["epochs_run"]/60,
                         peak_gpu_mib=report["peak_gpu_mib"],peak_gpu_reserved_mib=report["peak_gpu_reserved_mib"]))
        write_screens(rows)
        print("Screen",rows[-1],flush=True)
    ranked = sorted((row for row in rows[2:] if row["gate_passed"]),key=lambda r:r[VIEW],reverse=True)
    chosen = [row["exp"] for row in ranked[:2]]
    save(RESULT/"selection.json",dict(winners=chosen,screen_metric="fold-0 dihedral8 weighted F1",
                                      pseudo_teacher="Equal same-fold supervised winners",
                                      pseudo_cap=5000,class_cap=1.5,recipe_revision=RECIPE_REVISION))
    if len(chosen) < 2:
        print(f"{len(chosen)} screens passed the sanity gate. Five-fold blend requires two.",flush=True)
        publish()
        return
    teachers = [{} for _ in range(5)]
    reports = []
    for exp in chosen:
        roots = []
        for fold in range(5):
            resume = f"{PREFIX}{exp.lower()}-{RECIPE_REVISION}-screen" if fold==0 and exp!="H1" else None
            root,record = train(exp,"cv",fold,resume=resume)
            teachers[fold][f"{PREFIX}{root.name}"] = dict(exp=exp,test_sha=record["test_sha"])
            roots.append(root)
        reports.append((f"{exp}_cv",package_model(exp,"cv",roots)))
    for exp in chosen:
        roots = [train(exp,"pseudo",fold,teachers=teacher)[0] for fold,teacher in enumerate(teachers)]
        reports.append((f"{exp}_pseudo",package_model(exp,"pseudo",roots)))
    members = [f"{exp}_pseudo" for exp in chosen]
    def average(file):
        return np.mean([np.load(RESULT/m/file,allow_pickle=False) for m in members],axis=0)
    reports.append(("H_blend",save_candidate("H_blend",members,average("oof_probs.npy"),average("test_probs.npy"),{})))
    pd.DataFrame([dict(exp=exp,weighted_f1=s["weighted"],fold_std=s["fold_std"],macro_f1=s["macro"],
                       class7_f1=s["class7"],testlike_weighted_f1=s["testlike_oof_weighted_f1"],
                       minutes=s.get("minutes",0)) for exp,s in reports]).to_csv(RESULT/"results.csv",index=False)
    publish()


if __name__ == "__main__":
    main()
