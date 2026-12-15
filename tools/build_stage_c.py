"""Reproduce the evaluated C-stage ensemble files from mounted CV outputs."""
import json
from pathlib import Path
from build_notebooks import ROOT, OWNER, DATASET, cell, common_cells, stage, write_notebook

body = '''
inputs = Path("/kaggle/input")
working = Path("/kaggle/working")
_,sample = read_metadata(find_data_root(inputs),include_test=True)
plan = next(p for p in inputs.rglob("fold_plan.csv")
            if hashlib.sha256(p.read_bytes()).hexdigest() == "5aca09b9aa3fa54576c9073095751580f059a08e8139a8d7fd3e121bfea693be")
fold_assignments = pd.read_csv(plan).fold.to_numpy()
(working/"submissions").mkdir(exist_ok=True)
for name in MODEL_IDS:
    found = list(inputs.rglob(f"submission_{name}.csv"))
    if found:
        source = found[0]
        validate_submission(source,sample,include_label_counts=False)
        shutil.copy2(source,working/"submissions"/source.name)
for exp, result in RESULTS.items():
    out = working/"exp"/exp
    out.mkdir(parents=True,exist_ok=True)
    winner = result["selection"]["winner"]
    assert abs(sum(winner["weights"])-1)<1e-8
    arrays = {}
    for kind in ("oof","test"):
        members = []
        for name,view in winner["members"]:
            paths = [p for p in inputs.rglob(f"{kind}_probs.npy") if p.parent.name==name]
            parent = next(p for p in paths if json.loads((p.parent/"metrics.json").read_text())["view"]==view)
            members.append(np.load(parent,allow_pickle=False))
        p = np.average(members,axis=0,weights=winner["weights"])
        if kind == "oof" and winner.get("oof_fold_fits"):
            np.save(out/"raw_oof_probs.npy",p)
            for fit in winner["oof_fold_fits"]:
                mask = fold_assignments == fit["fold"]
                mixture = np.average(np.asarray(members)[:,mask],axis=0,weights=fit["weights"])
                logits = np.log(mixture.clip(min=1e-9)) + fit["offsets"]
                posterior = np.exp(logits - logits.max(1,keepdims=True))
                p[mask] = posterior / posterior.sum(1,keepdims=True)
        assert p.shape == ((4328 if kind=="oof" else 14736),10)
        assert np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-5)
        np.save(out/f"{kind}_probs.npy",p)
        arrays[kind]=p
    label = (np.log(arrays["test"].clip(min=1e-9))+winner["log_probability_offsets"]).argmax(1)
    path = out/f"submission_{exp}.csv"
    sample.assign(label=label).to_csv(path,index=False)
    got=validate_submission(path,sample,include_label_counts=False)
    assert got["sha256"]==result["metrics"]["validation"]["sha256"],exp
    shutil.copy2(path,working/"submissions"/path.name)
    dump_json(out/"selection.json",result["selection"])
    dump_json(out/"metrics.json",result["metrics"])
    pd.DataFrame(result["metrics"]["confusion"],index=CLASSES,columns=CLASSES).to_csv(out/"confusion.csv")
(working/"results.csv").write_text(LEDGER)
(working/"SUBMIT_ORDER.md").write_text(ORDER)
'''

if __name__=="__main__":
    suite=ROOT/"artifacts/experiment-suite"
    experiments = [name for name in ("C1","C2","C3","D7")
                   if (suite/"exp"/name/"selection.json").exists()]
    data={name:{key:json.loads((suite/"exp"/name/(key+".json")).read_text()) for key in ("metrics","selection")}
          for name in experiments}
    models=sorted({member[0] for d in data.values() for member in d["selection"]["winner"]["members"]})
    notebook=ROOT/"notebooks/Stage_C_ensemble_export.ipynb"
    registered = json.loads((suite/"exp"/"sources.json").read_text())
    sources = [f"{OWNER}/an2dl-cv-{model.lower()}-export" if model in ("B1","B8")
               else f"{OWNER}/an2dl-cv-{registered[model]}" for model in models]
    header=f"RESULTS={data!r}\nMODEL_IDS={models!r}\nLEDGER={(suite/'results.csv').read_text()!r}\nORDER={(suite/'SUBMIT_ORDER.md').read_text()!r}\n"
    write_notebook(notebook,[cell("# Stage C ensemble and calibration exports","markdown"),*common_cells(),cell(header+body)])
    slug="an2dl-cv-stage-c"
    stage(Path("/tmp")/slug,notebook,slug,"AN2DL CV Stage C",[DATASET],
          [*sources,f"{OWNER}/an2dl-recipe-e03-f1"],gpu=False)
