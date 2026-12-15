"""Stage Experiment S's CPU-only transductive prototype sweep."""
from pathlib import Path
from build_notebooks import ROOT, OWNER, DATASET, cell, common_cells, stage, write_notebook

BODY = '''
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

inputs = Path("/kaggle/input")
working = Path("/kaggle/working")
out = working/"exp"/"S"
out.mkdir(parents=True,exist_ok=True)
root = find_data_root(inputs)
training, sample = read_metadata(root,include_test=True)
features = next(p.parent for p in inputs.rglob("fold0.npz") if p.parent.name=="prototype_features")
plan = pd.read_csv(features/"fold_plan.csv")
pd.testing.assert_frame_equal(training, plan[["id","label"]])
pd.testing.assert_series_equal(pd.read_csv(features/"test_ids.csv").id,sample.id)
assert len(plan)==4328 and len(sample)==14736 and plan.id.is_unique and sample.id.is_unique
assert plan.groupby("group").fold.nunique().max()==1

def unit(x):
    return x / np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def posterior(logits):
    values = np.exp(logits - logits.max(axis=1,keepdims=True))
    return values / values.sum(axis=1,keepdims=True)

def seeds(x, y, count):
    sums, classes = [], []
    for label in CLASSES:
        group = x[y==label]
        assert len(group)>=count
        if count==1:
            assignment = np.zeros(len(group),dtype=int)
        else:
            assignment = KMeans(n_clusters=count,n_init=5,random_state=2627+label).fit_predict(group)
        for cluster in range(count):
            anchor = group[assignment==cluster]
            assert len(anchor)
            sums.append(anchor.sum(axis=0))
            classes.append(label)
    return np.stack(sums),np.asarray(classes)

def refine(sums, classes, unlabeled, tau, fit_size):
    prototypes = unit(sums)
    # Keep total unlabeled update mass equal to labeled update mass.
    mass = fit_size / len(unlabeled)
    for _ in range(10):
        soft = posterior((unlabeled @ prototypes.T)/tau)
        prototypes = unit(sums + mass*(soft.T @ unlabeled))
    soft = posterior((unlabeled @ prototypes.T)/tau)
    return soft @ np.eye(len(CLASSES),dtype=np.float32)[classes]

def domain_density(fit, test, valid):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.1,max_iter=300,
                         class_weight="balanced",random_state=2627))
    domain = np.r_[np.zeros(len(fit)),np.ones(len(test))]
    model.fit(np.concatenate((fit,test)),domain)
    probability = np.clip(model.predict_proba(valid)[:,1],1e-6,1-1e-6)
    odds = np.clip(probability/(1-probability), .25, 4.)
    return odds / odds.mean()

def spec_id(count, tau, alpha):
    group = "S3" if alpha < 1 else ("S1" if count==1 else "S2")
    return f"{group}_k{count}_t{round(tau*100):02d}_a{round(alpha*10):02d}"

specs = [(k,tau,alpha) for k in (1,3,5) for tau in (.05,.1) for alpha in (1.,.3,.5,.7)]
oof = {spec_id(*spec): np.zeros((len(training),10)) for spec in specs}
test = {name: np.zeros((len(sample),10)) for name in oof}
oof["B1"] = np.zeros((len(training),10))
weights = np.ones(len(training))
recorded_folds = np.zeros(len(training),dtype=bool)
elapsed = 0.
for fold in range(5):
    started = time.monotonic()
    held = np.flatnonzero(plan.fold.eq(fold))
    fit = np.flatnonzero(plan.fold.ne(fold))
    with np.load(features/f"fold{fold}.npz",allow_pickle=False) as data:
        np.testing.assert_array_equal(held,data["held"])
        full, testing = data["features"],data["test_features"]
        train_x, val_x = full[fit], full[held]
        train_y = plan.label.to_numpy()[fit]
        unlabeled = np.concatenate((val_x,testing))
        baseline_val, baseline_test = data["model_oof"],data["model_test"]
        weights[held] = domain_density(train_x,testing,val_x)
        oof["B1"][held] = baseline_val
        for count in (1,3,5):
            sums, classes = seeds(train_x,train_y,count)
            for tau in (.05,.1):
                probs = refine(sums,classes,unlabeled,tau,len(fit))
                for alpha in (1.,.3,.5,.7):
                    name = spec_id(count,tau,alpha)
                    oof[name][held] = (1-alpha)*baseline_val + alpha*probs[:len(held)]
                    test[name] += ((1-alpha)*baseline_test + alpha*probs[len(held):])/5
    assert not recorded_folds[held].any()
    recorded_folds[held] = True
    elapsed += time.monotonic() - started
    print(f"Scored all prototype variants for held-out fold {fold}",flush=True)
assert recorded_folds.all()

y = training.label.to_numpy()
fold_assignments = plan.fold.to_numpy()
def summarize(p):
    assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-5)
    pred = p.argmax(1)
    matrix = confusion_matrix(y,pred,labels=CLASSES)
    classes = f1_score(y,pred,labels=CLASSES,average=None,zero_division=0)
    raw, shifted = [], []
    for fold in range(5):
        mask = fold_assignments==fold
        raw.append(f1_score(y[mask],pred[mask],average="weighted"))
        shifted.append(f1_score(y[mask],pred[mask],average="weighted",sample_weight=weights[mask]))
    groups = [{"group":k,"n":int(matrix[:,k].sum()),
               "majority_class":int(matrix[:,k].argmax()) if matrix[:,k].sum() else None,
               "purity":float(matrix[:,k].max()/matrix[:,k].sum()) if matrix[:,k].sum() else None}
               for k in CLASSES]
    return {"weighted_f1":f1_score(y,pred,average="weighted"),"macro_f1":float(classes.mean()),
            "per_class_f1":classes.tolist(),"fold_scores":raw,"fold_std":float(np.std(raw)),
            "testlike_f1":f1_score(y,pred,average="weighted",sample_weight=weights),
            "testlike_macro_f1":f1_score(y,pred,average="macro",sample_weight=weights),
            "testlike_fold_scores":shifted,"testlike_fold_std":float(np.std(shifted)),
            "group_purity":float(matrix.max(axis=0).sum()/len(y)),
            "groups":groups,"confusion":matrix.tolist()}

metrics = {name:summarize(p) for name,p in oof.items()}
baseline = metrics["B1"]
best = max((name for name in metrics if name!="B1"),key=lambda n: metrics[n]["testlike_f1"])
scores = []
for count,tau,alpha in specs:
    name = spec_id(count,tau,alpha)
    score = metrics[name]
    scores.append(dict(exp_id=name,parent="B1",change=f"k={count}, tau={tau}, prototype weight={alpha}",
                       oof_weighted_f1=score["weighted_f1"],oof_macro_f1=score["macro_f1"],
                       fold_std=score["fold_std"],f1_class7=score["per_class_f1"][7],
                       f1_class0=score["per_class_f1"][0],f1_class4=score["per_class_f1"][4],
                       testlike_oof_weighted_f1=score["testlike_f1"],
                       testlike_oof_macro_f1=score["testlike_macro_f1"],
                       testlike_fold_std=score["testlike_fold_std"],
                       testlike_delta=score["testlike_f1"]-baseline["testlike_f1"],
                       raw_oof_delta=score["weighted_f1"]-baseline["weighted_f1"],
                       group_purity=score["group_purity"],n_pseudo=0,submission_file="",
                       notes="Test-like importance weights use unlabeled-test feature density, clipped to [0.25, 4] before within-fold normalization."))
gain = metrics[best]["testlike_f1"]-baseline["testlike_f1"]
validation = None
if gain > .003:
    result = working/"exp"/best
    result.mkdir(exist_ok=True)
    submissions = working/"submissions"
    submissions.mkdir(exist_ok=True)
    name = f"submission_{best}.csv"
    values = test[best]
    assert np.isfinite(values).all() and (values>=0).all() and np.allclose(values.sum(1),1,atol=1e-5)
    sample.assign(label=values.argmax(1)).to_csv(result/name,index=False)
    validation = validate_submission(result/name,sample,include_label_counts=False)
    shutil.copy2(result/name,submissions/name)
    np.save(result/"test_probs.npy",values)
    np.save(result/"oof_probs.npy",oof[best])
    k,tau,alpha = next(spec for spec in specs if spec_id(*spec)==best)
    dump_json(result/"selection.json",{"experiment":best,"backbone":"B1",
              "view":"dihedral8","prototypes_per_class":k,"temperature":tau,
              "prototype_probability_weight":alpha,"iterations":10,"log_probability_offsets":[0.]*10})
    pd.DataFrame(metrics[best]["confusion"],index=CLASSES,columns=CLASSES).to_csv(result/"confusion.csv")
    dump_json(result/"metrics.json",{"validation":validation,**metrics[best]})
    next(row for row in scores if row["exp_id"]==best)["submission_file"]=name
table = pd.DataFrame(scores).sort_values("testlike_oof_weighted_f1",ascending=False)
table.to_csv(working/"results.csv",index=False)
pd.DataFrame([dict(experiment=name,**group) for name,score in metrics.items()
              for group in score["groups"]]).to_csv(out/"group_purity.csv",index=False)
np.savez_compressed(out/"oof_variants.npz",**oof)
plan[["id","label","fold"]].assign(testlike_weight=weights).to_csv(out/"oof_index.csv",index=False)
dump_json(out/"metrics.json",{"baseline":baseline,"variants":metrics,"best":best,"testlike_gain":gain,
           "cleared_gate":gain>.003,"validation":validation,
           "effective_sample_size":float(weights.sum()**2/np.square(weights).sum()),
           "seconds":elapsed,"testlike_weight_quantiles":np.quantile(weights,[0,.25,.5,.75,1]).tolist()})
print("B1",baseline["weighted_f1"],baseline["testlike_f1"], "Best",best,metrics[best]["weighted_f1"],metrics[best]["testlike_f1"],"Gain",gain,flush=True)
display(table[["exp_id","oof_weighted_f1","testlike_oof_weighted_f1","testlike_delta","group_purity"]].head(12))
'''

if __name__ == "__main__":
    slug="an2dl-cv-s-prototypes"
    nb=ROOT/"notebooks/S_prototype_sweep.ipynb"
    description="""# Seeded galaxy prototypes

Each fold's frozen B1 embeddings are refined jointly against its held-out images and the unlabeled test images.
Only fit labels anchor prototypes. Test-like OOF uses clipped domain-classifier odds from fit vs. test features.
The odds produce an importance-weighted validation estimate, with the same weights applied to B1 and every variant.
"""
    write_notebook(nb,[cell(description,"markdown"),*common_cells(),cell(BODY)])
    stage(Path("/tmp")/slug,nb,slug,"AN2DL CV S Prototypes",[DATASET],
          [f"{OWNER}/an2dl-cv-s-features"],gpu=False)
