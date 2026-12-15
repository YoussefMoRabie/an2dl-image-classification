"""Apply only unambiguous audited train labels and revalidate every suite CSV."""
import argparse
import json
import pandas as pd
from pathlib import Path
from followup import ROOT
from src.an2dl import validate_submission


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("audit",type=Path)
    args=parser.parse_args()
    mapping=pd.read_csv(args.audit/"duplicate_label_overrides.csv",dtype={"id":str,"train_id":str})
    sample=pd.read_csv(ROOT/"artifacts/final/submission.csv",dtype={"id":str})
    train=pd.read_csv(ROOT/"artifacts/recipe-study/fold_plan.csv",dtype={"id":str}).set_index("id")
    assert mapping.id.is_unique and mapping.id.isin(sample.id).all()
    assert mapping.label.eq(mapping.train_id.map(train.label)).all()
    suite=ROOT/"artifacts/experiment-suite"
    decisions=mapping.set_index("id").label
    result={}
    for path in sorted((suite/"submissions").glob("submission_*.csv")):
        exp=path.stem.removeprefix("submission_")
        frame=pd.read_csv(path,dtype={"id":str})
        matched=frame.id.isin(decisions.index)
        new=frame.id[matched].map(decisions)
        changed=int((frame.label[matched]!=new).sum())
        frame.loc[matched,"label"]=new.to_numpy(dtype=int)
        frame.to_csv(path,index=False)
        audit=validate_submission(path,sample,include_label_counts=False)
        result[exp]=dict(audit,matched=int(matched.sum()),prediction_changes=changed)
        target=suite/"exp"/exp
        (target/path.name).write_bytes(path.read_bytes())
        report=json.loads((target/"metrics.json").read_text())
        if "duplicate_override" not in report:
            report["validation_before_duplicates"]=report["validation"]
        report["validation"]=audit
        report["duplicate_override"]=result[exp]
        (target/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    (suite/"duplicate_overrides_applied.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
