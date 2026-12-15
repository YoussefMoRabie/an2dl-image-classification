"""Build a private and independently recoverable dual-T4 notebook."""
import argparse
import json
from pathlib import Path
from build_notebooks import ROOT, OWNER, DATASET, cell, common_cells, stage, write_notebook
from build_stage_h import MODELS, BOOTSTRAP, TIMM_VERSION
from investment_inputs import DEST, PLAN_SHA

FULL = "an2dl-final-investment"
EXTRA = "an2dl-final-investment-fold4"
SINGLE = "an2dl-final-investment-single"

PARENT = r'''
import subprocess
import sys
root_path=Path(os.environ.get("AN2DL_OUTPUT_ROOT","/kaggle/working"))
root_path.mkdir(parents=True,exist_ok=True)
cache=Path("/tmp/an2dl-investment-data")
cache.mkdir(exist_ok=True)
inputs=Path(os.environ.get("AN2DL_INPUT_ROOT","/kaggle/input"))
root=find_data_root(inputs)
rows,sample=read_metadata(root,include_test=True)
assert len(rows)==4328 and len(sample)==14736
if PORTABLE_SHA:
    file,=[p for p in inputs.rglob("investment_teacher_bundle.npz") if stage_h_digest(p)==PORTABLE_SHA]
    with np.load(file,allow_pickle=False) as bundle:
        assert bundle["test_ids"].tolist()==sample.id.tolist()
        h1,h2=bundle["H1"],bundle["H2"]
else:
    values={"H1":[],"H2":[]}
    for slug, expected in TEACHERS.items():
        key=expected["exp"]
        available=[p for p in inputs.rglob("test_dihedral8.npy") if slug in p.parts]
        file,=[p for p in available if stage_h_digest(p)==expected["test_sha"]]
        record=json.loads((file.parent/"completed.json").read_text())
        assert record["plan_sha256"]==PLAN_SHA and record["fold"]==expected["fold"]
        assert record["spec"]["exp"]==key and record["test"] and not record["teachers"]
        pd.testing.assert_series_equal(pd.read_csv(file.parent/"test_ids.csv",dtype=str).id,sample.id)
        values[key].append(np.load(file,allow_pickle=False))
    assert len(values["H1"])==5 and len(values["H2"])==2
    h1,h2=(np.mean(values[k],axis=0) for k in ("H1","H2"))
for values in (h1,h2):
    assert values.shape==(len(sample),len(CLASSES)) and np.isfinite(values).all()
    assert (values>=0).all() and np.allclose(values.sum(1),1,atol=1e-5)
teacher=(h1+h2)*.5
np.save(cache/"H1.npy",h1)
sample.to_csv(cache/"sample.csv",index=False)
train_images,groups=load_training_images(root,rows)
test_images=load_images(root/"test",sample.id,threads=8)
np.save(cache/"test_pixels.npy",test_images)
if MODE!="fold4":
    selected=select_hard_pseudo(teacher,rows.label.to_numpy(),.099,
                               np.nextafter(5250/len(rows),np.inf),1.5)
    assert len(selected)==5250
    hard=teacher[selected].argmax(1)
    cutoff=float(teacher[selected].max(1).min())
    dump_json(root_path/"teacher.json",dict(rows=len(selected),cutoff=cutoff,
              per_class=np.bincount(hard,minlength=len(CLASSES)).tolist(),sources=TEACHERS))
    pseudo=sample.iloc[selected].assign(label=hard)
    fit_rows=pd.concat([rows,pseudo],ignore_index=True)
    fit_pixels=np.concatenate([train_images,test_images[selected]])
    if MODE=="single":
        seeds=(int(os.environ.get("AN2DL_SINGLE_SEED","2627")),)
        assert seeds[0] in (2627,4817)
        assert torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory>=15_000_000_000
    else:
        seeds=(2627,4817)
        assert torch.cuda.device_count()==2 and all("T4" in torch.cuda.get_device_name(i) for i in range(2))
else:
    fold=SPEC["fold"]
    plan_path=next(p for p in inputs.rglob("fold_plan.csv") if stage_h_digest(p)==PLAN_SHA)
    plan=pd.read_csv(plan_path)
    pd.testing.assert_frame_equal(rows.assign(group=groups),plan[["id","label","group"]])
    fit,held=grouped_split(rows.label.to_numpy(),groups,fold=fold)
    assert np.array_equal(held,np.flatnonzero(plan.fold.eq(fold)))
    fit_rows,fit_pixels=rows.iloc[fit],train_images[fit]
    rows.iloc[held].assign(fold=fold).to_csv(cache/"held_rows.csv",index=False)
    np.save(cache/"held_pixels.npy",train_images[held])
    seeds=(2627,)
fit_rows.to_csv(cache/"fit_rows.csv",index=False)
np.save(cache/"fit_pixels.npy",fit_pixels)
del fit_pixels,train_images,test_images
gc.collect()
worker_file=cache/"worker.py"
worker_file.write_text(WORKER_SOURCE)
spec_file=cache/"spec.json"
dump_json(spec_file,SPEC)
processes=[]
for device,seed in enumerate(seeds):
    out=root_path/f"seed{seed}"
    out.mkdir(exist_ok=True)
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(device),OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    with (out/"run.log").open("w") as log:
        process=subprocess.Popen([sys.executable,"-u",str(worker_file),str(seed),MODE,
                                  str(spec_file),str(cache),str(out)],stdout=log,stderr=subprocess.STDOUT,env=env)
    processes.append((seed,process,out))
    print(f"Seed {seed} assigned to CUDA_VISIBLE_DEVICES={device}",flush=True)
previous={}
while any(p.poll() is None for _,p,_ in processes):
    for seed,process,out in processes:
        table=out/"history.csv"
        lines=table.read_text().splitlines() if table.is_file() else []
        if lines and lines[-1]!=previous.get(seed):
            previous[seed]=lines[-1]
            print(f"Seed {seed}: {lines[-1]}",flush=True)
    time.sleep(25)
job={}
for seed,worker,out in processes:
    code=worker.wait()
    report=out/"metrics.json"
    result=json.loads(report.read_text()) if report.is_file() else {"accepted":False,"collapse":False}
    result["exit_code"]=code
    job[str(seed)]=result
    if code:
        print(f"Seed {seed} failed: "+"\n".join((out/"run.log").read_text().splitlines()[-10:]),flush=True)
dump_json(root_path/"metrics.json",job)
if MODE!="fold4":
    out=root_path/"submissions"
    out.mkdir(exist_ok=True)
    accepted=[np.load(root_path/f"seed{seed}"/"test_dihedral8.npy",allow_pickle=False)
              for seed in seeds if job[str(seed)]["accepted"] and not job[str(seed)]["exit_code"]]
    output={}
    blends={"FINAL_B":[*accepted,h2,h1]}
    if accepted:
        blends["FINAL_A"]=accepted
    for name,members in blends.items():
        values=np.mean(members,axis=0)
        np.save(out/f"{name}_test_dihedral8.npy",values)
        file=out/f"submission_{name}.csv"
        sample.assign(label=values.argmax(1)).to_csv(file,index=False)
        output[name]=validate_submission(file,sample,include_label_counts=False)
    dump_json(out/"validation.json",output)
print(json.dumps(job),flush=True)
shutil.rmtree(cache)
'''


def build(mode, *, portable_sha=None, fold=4):
    model,size,batch,revision,sha=MODELS["H2"]
    spec=dict(model=model,size=size,batch=batch,revision=revision,weight_sha=sha,lr=1e-4,head_lr=1e-3,
              drop_path=.1,transformer=False,layer_decay=1.,weight_decay=.05)
    if mode=="fold4":
        spec["fold"]=fold
    teachers=json.loads((DEST/"teacher.json").read_text())["sources"]
    runtime=(ROOT/"src/stage_h.py").read_text()
    worker=((ROOT/"src/an2dl.py").read_text()+f"\nTIMM_VERSION={TIMM_VERSION!r}\n"+
            BOOTSTRAP+runtime+(ROOT/"src/investment_train.py").read_text()+
            "\nif __name__ == '__main__':\n    investment_worker(int(sys.argv[1]),sys.argv[2],*map(Path,sys.argv[3:]))\n")
    compile(worker,"investment_worker","exec")
    settings=(f"MODE={mode!r}\nSPEC={spec!r}\nTEACHERS={teachers!r}\nPLAN_SHA={PLAN_SHA!r}\nTIMM_VERSION={TIMM_VERSION!r}\n"
              f"PORTABLE_SHA={portable_sha!r}\nWORKER_SOURCE={worker!r}\n")
    slug={"full":FULL,"fold4":f"{FULL}-fold{fold}","single":SINGLE}[mode]
    title={"full":"AN2DL Final Investment","fold4":f"AN2DL Final Investment Fold{fold}",
           "single":"AN2DL Final Investment Single"}[mode]
    if portable_sha is not None:
        slug+="-team"
        title+=" Team"
    notebook=ROOT/"notebooks"/f"{slug}.ipynb"
    body=settings+BOOTSTRAP+runtime+PARENT
    compile(body,"investment_notebook","exec")
    write_notebook(notebook,[cell(f"# {title}","markdown"),*common_cells(),cell(body)])
    dependencies=[f"{OWNER}/{s}" for s in teachers] if portable_sha is None else []
    if mode=="fold4":
        dependencies.append(f"{OWNER}/an2dl-recipe-e03-f1")
    dest=Path("/tmp")/slug
    stage(dest,notebook,slug,title,[DATASET],dependencies)
    meta=dest/"kernel-metadata.json"
    config=json.loads(meta.read_text())
    config["enable_internet"]=True
    meta.write_text(json.dumps(config,indent=2)+"\n")
    return slug


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("full","fold4","single"))
    p.add_argument("--fold",type=int,choices=range(5),default=4)
    args=p.parse_args()
    build(args.mode,fold=args.fold)
