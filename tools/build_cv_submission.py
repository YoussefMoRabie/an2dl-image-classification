"""Stage the selected model/view probabilities and validate their ensemble on Kaggle."""
import argparse
import json
from pathlib import Path
from build_notebooks import ROOT, OWNER, DATASET, cell, common_cells, stage, write_notebook

BODY = '''
inputs = Path("/kaggle/input")
output = Path("/kaggle/working")
root = find_data_root(inputs)
_, sample = read_metadata(root, include_test=True)
winner = SELECTION["winner"]
combined = np.zeros((len(sample),10), dtype=np.float64)
for (name, view), weight in zip(winner["members"], winner["weights"]):
    if weight == 0:
        continue
    preds = {}
    for marker in inputs.rglob("completed.json"):
        if SOURCES[name] not in marker.parts:
            continue
        row = json.loads(marker.read_text())
        assert row["plan_sha256"] == PLAN_SHA
        path = marker.parent / f"test_{view}.npy"
        if not path.exists():
            continue
        p = np.load(path, allow_pickle=False)
        ids_file = marker.parent / "test_ids.csv"
        if ids_file.is_file():
            assert pd.read_csv(ids_file, dtype=str).id.equals(sample.id)
        else:
            assert SOURCES[name] == "an2dl-cv-e03-baseline" and row["test"]
        assert p.shape == (len(sample),10) and np.isfinite(p).all()
        assert (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-5)
        assert row["fold"] not in preds
        preds[row["fold"]] = p
    assert set(preds) == set(range(5)), (name, sorted(preds))
    combined += weight * np.mean(list(preds.values()), axis=0)
labels = (np.log(combined.clip(min=1e-9)) + winner["log_probability_offsets"]).argmax(1)
temporary = output / "submission.part.csv"
pd.DataFrame({"id":sample.id,"label":labels}).to_csv(temporary,index=False)
audit = validate_submission(temporary,sample,include_label_counts=False)
temporary.replace(output/"submission.csv")
dump_json(output/"selection.json",SELECTION)
dump_json(output/"submission_validation.json",{"selection":winner,**audit})
'''

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("selection",type=Path)
    p.add_argument("sources",nargs="+",help="name=Kaggle-slug")
    a = p.parse_args()
    selection = json.loads(a.selection.read_text())
    winner=selection["winner"]
    sources = dict(s.split("=",1) for s in a.sources)
    assert set(sources)=={n for n,v in winner["members"]}
    assert all(w>=0 for w in winner["weights"]) and abs(sum(winner["weights"])-1)<1e-8
    slug = "an2dl-cv-final-submission"
    nb = ROOT/"notebooks/cv_submission.ipynb"
    sha = "5aca09b9aa3fa54576c9073095751580f059a08e8139a8d7fd3e121bfea693be"
    code = f"SELECTION={selection!r}\nSOURCES={sources!r}\nPLAN_SHA={sha!r}\n"+BODY
    write_notebook(nb,[cell("# Grouped CV submission", "markdown"),*common_cells(),cell(code)])
    stage(Path("/tmp")/slug,nb,slug,"AN2DL CV Final Submission",[DATASET],
          [f"{OWNER}/{v}" for v in sources.values()],gpu=False)
