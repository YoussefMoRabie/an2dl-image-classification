"""Stage a single Kaggle output directory containing each finished submission."""
import json
import gzip
from base64 import b64encode
from pathlib import Path
import pandas as pd
from build_notebooks import ROOT, OWNER, DATASET, cell, common_cells, stage, write_notebook

BODY = '''
import base64
import gzip

inputs = Path("/kaggle/input")
out = Path("/kaggle/working")
_,sample = read_metadata(find_data_root(inputs),include_test=True)
submissions = out/"submissions"
submissions.mkdir(exist_ok=True)
matches = list(inputs.rglob("duplicate_label_overrides.csv"))
overrides = pd.read_csv(matches[0],dtype={"id":str}).set_index("id").label if matches else pd.Series(dtype="int64")
for exp, checksums in EXPECTED.items():
    file = f"submission_{exp}.csv"
    if exp in EMBEDDED:
        embedded = out / file
        embedded.write_bytes(gzip.decompress(base64.b64decode(EMBEDDED[exp])))
        paths = [embedded] if hashlib.sha256(embedded.read_bytes()).hexdigest() in checksums else []
    else:
        paths = [p for p in inputs.rglob(file) if hashlib.sha256(p.read_bytes()).hexdigest() in checksums]
    if not paths:
        raise FileNotFoundError(f"Verified Kaggle input does not contain {file}")
    source = paths[0]
    frame = pd.read_csv(source,dtype={"id":str})
    use = frame.id.isin(overrides.index)
    frame.loc[use,"label"] = frame.id[use].map(overrides).to_numpy(dtype=int)
    frame.to_csv(submissions/file,index=False)
    validated = validate_submission(submissions/file,sample,include_label_counts=False)
    assert validated["sha256"] == checksums[0]
    dest = out/"exp"/exp
    dest.mkdir(parents=True,exist_ok=True)
    shutil.copy2(submissions/file,dest/file)
    for name in ("metrics.json","selection.json","oof_probs.npy","test_probs.npy","confusion.csv"):
        artifact = source.parent/name
        if artifact.is_file():
            shutil.copy2(artifact,dest/name)
    if exp in EMBEDDED:
        (dest/"selection.json").write_text(SELECTIONS[exp])
        (dest/"metrics.json").write_text(METRICS[exp])
        embedded.unlink()
    print(f"{file}: {validated['rows']} rows",flush=True)
if matches:
    for name in ("duplicate_audit.json","duplicate_label_overrides.csv"):
        shutil.copy2(matches[0].parent/name,out/name)
(out/"results.csv").write_text(LEDGER)
(out/"SUBMIT_ORDER.md").write_text(ORDER)
'''

def active_rows(table):
    allowed = r"(?:B1|B7|D1|E1|N[1-4]|N5_(?:e1|students|full))"
    return table.loc[table.exp_id.str.fullmatch(allowed)].dropna(subset=["submission_file"])


if __name__=="__main__":
    suite=ROOT/"artifacts/experiment-suite"
    table=pd.read_csv(suite/"results.csv")
    completed=active_rows(table)
    expected={}
    sources=set()
    embedded={}
    selections={}
    metrics={}
    registry=json.loads((suite/"exp"/"sources.json").read_text())
    for row in completed.itertuples():
        exp=row.exp_id
        meta=json.loads((suite/"exp"/exp/"metrics.json").read_text())
        expected[exp]=[meta["validation"]["sha256"]]
        if "validation_before_duplicates" in meta:
            expected[exp].append(meta["validation_before_duplicates"]["sha256"])
        if exp in ("E1", "N4") or exp.startswith("N5_"):
            embedded[exp]=b64encode(gzip.compress((suite/"submissions"/row.submission_file).read_bytes(),mtime=0)).decode()
            selections[exp]=(suite/"exp"/exp/"selection.json").read_text()
            metrics[exp]=(suite/"exp"/exp/"metrics.json").read_text()
            continue
        if exp == "B1":
            slug=f"an2dl-cv-{exp.lower()}-export"
        elif exp in registry:
            slug=f"an2dl-cv-{registry[exp]}"
        else:
            raise ValueError(f"Missing Kaggle output source for {exp}")
        sources.add(f"{OWNER}/{slug}")
    if (ROOT/"artifacts/cv-study/duplicate-audit/duplicate_label_overrides.csv").exists():
        sources.add(f"{OWNER}/an2dl-cv-duplicate-audit")
    code=(f"EXPECTED={expected!r}\nEMBEDDED={embedded!r}\nSELECTIONS={selections!r}\nMETRICS={metrics!r}\n"
          f"LEDGER={(suite/'results.csv').read_text()!r}\nORDER={(suite/'SUBMIT_ORDER.md').read_text()!r}\n"+BODY)
    slug="an2dl-cv-suite-index"
    notebook=ROOT/"notebooks/Suite_submission_index.ipynb"
    write_notebook(notebook,[cell("# Validated submission collection","markdown"),*common_cells(),cell(code)])
    stage(Path("/tmp")/slug,notebook,slug,"AN2DL CV Suite Index",[DATASET],sorted(sources),gpu=False)
