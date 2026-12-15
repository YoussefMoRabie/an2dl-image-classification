"""Export the completed archival B1 run in the experiment-suite layout on Kaggle."""
import argparse
from pathlib import Path
from build_notebooks import ROOT, OWNER, DATASET, cell, common_cells, stage, write_notebook

code = '''
inputs = Path("/kaggle/input")
working = Path("/kaggle/working")
root = find_data_root(inputs)
rows, sample = read_metadata(root, include_test=True)
plan_path = next(p for p in inputs.rglob("fold_plan.csv")
                 if hashlib.sha256(p.read_bytes()).hexdigest() == PLAN_SHA)
plan = pd.read_csv(plan_path)
pd.testing.assert_frame_equal(rows,plan[["id","label"]])
cv = next(p.parent.parent for p in inputs.rglob("completed.json")
          if "an2dl-cv-e03-baseline" in p.parts and p.parent.name=="fold0")
out = working/"exp/B1"
out.mkdir(parents=True,exist_ok=True)
by_view = {}
for view in ("identity","rotate4","dihedral8"):
    frame = pd.concat([pd.read_csv(cv/f"fold{f}"/f"oof_{view}.csv") for f in range(5)])
    frame = plan.merge(frame,on=["id","label","fold"],validate="one_to_one")
    assert len(frame)==4328
    p = frame[[f"p{i}" for i in CLASSES]].to_numpy()
    by_view[view] = (weighted_macro(rows.label,p),p)
view = max(by_view,key=lambda v:by_view[v][0]["weighted_f1"])
score, oof = by_view[view]
assert all(json.loads((cv/f"fold{f}"/"completed.json").read_text())["test"] for f in range(5))
test = np.mean([np.load(cv/f"fold{f}"/f"test_{view}.npy",allow_pickle=False) for f in range(5)],axis=0)
assert test.shape==(14736,10) and np.isfinite(test).all() and np.allclose(test.sum(1),1,atol=1e-5)
np.save(out/"oof_probs.npy",oof)
np.save(out/"test_probs.npy",test)
pred = oof.argmax(1)
matrix=confusion_matrix(rows.label,pred,labels=CLASSES)
pd.DataFrame(matrix,index=CLASSES,columns=CLASSES).to_csv(out/"confusion.csv")
classes=f1_score(rows.label,pred,labels=CLASSES,average=None,zero_division=0)
fold_scores=[f1_score(rows.label[plan.fold.eq(f)],pred[plan.fold.eq(f)],average="weighted") for f in range(5)]
minutes=[json.loads((cv/f"fold{f}"/"summary.json").read_text())["training_seconds"]/60 for f in range(5)]
path=out/"submission_B1.csv"
sample.assign(label=test.argmax(1)).to_csv(path,index=False)
audit=validate_submission(path,sample,include_label_counts=False)
score.update({"view":view,"per_class":classes.tolist(),"fold_std":float(np.std(fold_scores)),
              "fold_mean":float(np.mean(fold_scores)),"fold_minutes":minutes,"minutes":sum(minutes),
              "validation":audit})
dump_json(out/"metrics.json",score)
(working/"submissions").mkdir(exist_ok=True)
shutil.copy2(path,working/"submissions"/path.name)
pd.DataFrame([dict(exp_id="B1",parent="",change="ConvNeXt-Tiny 224px",
    oof_weighted_f1=score["weighted_f1"],oof_macro_f1=score["macro_f1"],fold_std=score["fold_std"],
    f1_class7=classes[7],f1_class0=classes[0],f1_class4=classes[4],n_pseudo=0,minutes=sum(minutes),
    submission_file=path.name,notes="")]).to_csv(working/"results.csv",index=False)
(working/"SUBMIT_ORDER.md").write_text(
    f"# Submit order\\n\\n1. `{path.name}` — ConvNeXt-Tiny {view}, OOF {score['weighted_f1']:.5f} ± {score['fold_std']:.5f}.\\n")
print(score,flush=True)
'''
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--efficientnet",action="store_true")
    args = parser.parse_args()
    exp = "B8" if args.efficientnet else "B1"
    source = "an2dl-b8-fold-predictions" if args.efficientnet else "an2dl-cv-e03-baseline"
    slug = f"an2dl-cv-{exp.lower()}-export"
    sha = "5aca09b9aa3fa54576c9073095751580f059a08e8139a8d7fd3e121bfea693be"
    body = code.replace("B1",exp).replace("an2dl-cv-e03-baseline",source)
    if args.efficientnet:
        body = body.replace("ConvNeXt-Tiny 224px","EfficientNet-B2 224px").replace("ConvNeXt-Tiny","EfficientNet-B2")
    nb = ROOT/"notebooks"/f"{exp}_baseline_export.ipynb"
    write_notebook(nb,[cell(f"# {exp} baseline export","markdown"),*common_cells(),cell(f"PLAN_SHA={sha!r}\n"+body)])
    datasets = [DATASET]
    notebooks = [f"{OWNER}/an2dl-recipe-e03-f1"]
    (datasets if args.efficientnet else notebooks).append(f"{OWNER}/{source}")
    stage(Path("/tmp")/slug,nb,slug,f"AN2DL CV {exp} Export",datasets,notebooks,gpu=False)
