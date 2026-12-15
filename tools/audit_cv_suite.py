"""Measure confidence and compare completed screening predictions."""
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from followup import ROOT, Config
from score_cv import COLS

out = ROOT / "artifacts/cv-study"
suite = ROOT / "artifacts/experiment-suite"
plan = pd.read_csv(ROOT / "artifacts/recipe-study/fold_plan.csv")
# The pseudo-label teacher uses D4 for both members.
pieces = []
for fold in range(5):
    a,b = [pd.read_csv(out/r/"cv"/f"fold{fold}"/"oof_dihedral8.csv")
           for r in ("e03-baseline","b2-baseline")]
    pd.testing.assert_frame_equal(a[["id","label","fold"]],b[["id","label","fold"]])
    a[COLS] = (a[COLS]+b[COLS])/2
    pieces.append(a)
scored = plan.merge(pd.concat(pieces),on=["id","label","fold"],validate="one_to_one")
assert len(scored)==4328
p = scored[COLS].to_numpy()
y = scored.label.to_numpy()
pred = p.argmax(1)
eligible = p.max(1) >= .90
def rates(mask):
    return {"n":int(mask.sum()),"accuracy":float(np.mean(pred[mask]==y[mask])) if mask.any() else None}
report = {"overall":rates(eligible),"by_true_class":{str(k):rates(eligible&(y==k)) for k in range(10)},
          "by_predicted_class":{str(k):rates(eligible&(pred==k)) for k in range(10)}}
(suite/"teacher_reliability.json").write_text(json.dumps(report,indent=2)+"\n")
pd.DataFrame([{"basis":basis,"class":k,**counts}
              for basis,classes in report.items() if basis!="overall"
              for k,counts in classes.items()]).to_csv(suite/"teacher_reliability_by_class.csv",index=False)
print(json.dumps(report))
base=Config("e03_convnext_full","convnext_tiny",True,16,frozen_epochs=1,batch_size=32)
from dataclasses import replace
expected={"e03-baseline":base,"native":replace(base,image_size=256),"b3-crop208":replace(base,crop_size=208),
          "b4-ema999":replace(base,ema_decay=.999),
          "b4a-ema99":replace(base,ema_decay=.99),"b4b-ema995":replace(base,ema_decay=.995),
          "b5-llrd075":replace(base,layer_lr_decay=.75),
          "d1-preview-fixed":base,"d1-capped1-screen":base,
          "b6-mixup":replace(base,mixup_alpha=.2),
          "b7-small":replace(base,backbone="convnext_small",batch_size=16),
          "b7-small-full":replace(base,backbone="convnext_small",batch_size=16),
          "d1-hard":base,
          "b2-baseline":Config("e02_effnet_full","efficientnet_b2",True,18,frozen_epochs=2),
          "b9-swin":Config("e09_swin_full","swin_t",True,13,frozen_epochs=1,batch_size=24,backbone_lr=.0001,head_lr=.0005,seed=4817)}
import torch
audit, views = [], {}
for run,cfg in expected.items():
    for folder in sorted((out/run/"cv").glob("fold*")):
        if not (folder/"completed.json").exists(): continue
        record=json.loads((folder/"completed.json").read_text())
        fold=record["fold"]
        payload=torch.load(folder/"best.pt",map_location="cpu",weights_only=True)
        correct=Config(**payload["config"])==cfg==Config(**record["config"])
        matches=[]
        for view in ("identity","rotate4","dihedral8"):
            p=pd.read_csv(folder/f"oof_{view}.csv")
            pd.testing.assert_frame_equal(p[["id","label","fold"]],
                plan[plan.fold.eq(fold)][["id","label","fold"]].reset_index(drop=True))
            matches.extend(f"{n}/{view}" for (n,f,v),a in views.items()
                           if f==fold and v==view and np.allclose(a,p[COLS],atol=1e-5,rtol=1e-4))
            views[run,fold,view] = p[COLS].to_numpy()
        fingerprint = None
        if "fingerprint" in record:
            stamp={"config":record["config"],"inputs":record["inputs"],"fold":fold}
            hashed=hashlib.sha256(json.dumps(stamp,sort_keys=True,separators=(",",":")).encode()).hexdigest()
            fingerprint=record["fingerprint"] == hashed
        equivalent = {"b7-small-full": "b7-small", "d1-hard": "d1-preview-fixed"}.get(run)
        expected_matches = [m for m in matches if m.split("/")[0] == equivalent]
        unexpected_matches = [m for m in matches if m not in expected_matches]
        audit.append(dict(run=run,fold=fold,config_matches=correct,near_identical=unexpected_matches,
                          expected_same_recipe_matches=expected_matches,
                          fingerprint_matches=fingerprint))
for exp in ("C1","C2","C3"):
    stage = suite/"exp"/exp
    selected = json.loads((stage/"selection.json").read_text())["winner"]
    blocks = [np.load(suite/"exp"/name/"oof_probs.npy") for name,view in selected["members"]]
    raw = stage/"raw_oof_probs.npy"
    original = np.load(raw if raw.exists() else stage/"oof_probs.npy")
    np.testing.assert_allclose(np.average(blocks,axis=0,weights=selected["weights"]),original,atol=1e-12)
    audit.append(dict(run=exp,fold=None,config_matches=True,near_identical=[],
                      note="OOF blend agrees with its audited inputs; identical C1/C2 is the documented equal-weight fallback."))
(suite/"checkpoint_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
flagged=[row for row in audit if not row["config_matches"] or row["near_identical"]
         or row.get("fingerprint_matches") is False]
ledger=suite/"results.csv"
if flagged and ledger.exists():
    names={"e03-baseline":"B1","native":"B2","b3-crop208":"B3","b4-ema999":"B4",
           "b2-baseline":"B8","b9-swin":"B9"}
    table=pd.read_csv(ledger)
    for name in {names.get(row["run"],row["run"]) for row in flagged}:
        mask=table.exp_id.eq(name)
        table.loc[mask,"notes"]="Invalidated by checkpoint/OOF audit. No recommendation."
        table.loc[mask,["submission_file","oof_weighted_f1","oof_macro_f1"]]=np.nan
    table.to_csv(ledger,index=False)
print("Audited",len(audit),"records. Flagged:",flagged)
