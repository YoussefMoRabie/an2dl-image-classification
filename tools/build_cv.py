"""Stage private, resumable grouped CV notebooks."""
import argparse
from pathlib import Path
import hashlib
import json
from build_notebooks import ROOT, OWNER, DATASET, WEIGHTS, TRAIN_SLUG, cell, common_cells, stage, write_notebook

BODY = '''
INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/cv")
DEVICE = torch.device("cuda")
PSEUDO_LABEL = bool(TEACHERS)
assert torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(0)
root = find_data_root(INPUT)
rows = read_metadata(root)
pixels, groups = load_training_images(root, rows)
plan_path = next(p for p in INPUT.rglob("fold_plan.csv")
                 if hashlib.sha256(p.read_bytes()).hexdigest() == PLAN_SHA)
plan = pd.read_csv(plan_path)
pd.testing.assert_frame_equal(rows.assign(group=groups), plan[["id","label","group"]])
assert len(plan) == 4328 and plan.id.is_unique
assert plan.groupby("group").fold.nunique().max() == 1
TRAIN_TEST_SHA = None
if TEACHERS or FIXMATCH:
    _, id_table = read_metadata(root, include_test=True)
    digest = hashlib.sha256()
    for key in id_table.id:
        with (root/"test"/f"{key}.png").open("rb") as fp:
            digest.update(hashlib.file_digest(fp,"sha256").digest())
    TRAIN_TEST_SHA = digest.hexdigest()

def load_teachers(folds, sample):
    sources = {}
    hashes = {str(fold): {} for fold in folds}
    for marker in INPUT.rglob("completed.json"):
        matched = [name for name in TEACHERS if name in marker.parts]
        if not matched:
            continue
        name, = matched
        record = json.loads(marker.read_text())
        fold = record.get("fold")
        if fold not in folds or record.get("plan_sha256") != PLAN_SHA:
            continue
        assert (fold, name) not in sources and record["test"]
        assert record["config"]["backbone"].startswith("convnext_")
        ids = marker.parent/"test_ids.csv"
        if ids.is_file():
            assert pd.read_csv(ids, dtype=str).id.equals(sample.id)
        else:
            assert name == "an2dl-cv-e03-baseline"
        path = marker.parent/"test_dihedral8.npy"
        with path.open("rb") as fp:
            hashes[str(fold)][name] = hashlib.file_digest(fp,"sha256").hexdigest()
        values = np.load(path,allow_pickle=False)
        assert values.shape == (len(sample),10) and np.isfinite(values).all()
        assert (values >= 0).all() and np.allclose(values.sum(1),1,atol=1e-5)
        sources[fold, name] = values
    for fold in folds:
        assert set(hashes[str(fold)]) == set(TEACHERS)
        if TEACHER_HASHES and hashes[str(fold)] != TEACHER_HASHES[str(fold)]:
            raise ValueError(f"Teacher arrays differ from verified inputs for fold {fold}")
    probs = np.mean([sum(TEACHERS[name]*sources[fold,name] for name in TEACHERS) for fold in folds],axis=0)
    return probs, hashes if len(folds) > 1 else hashes[str(folds[0])]


def run_cv(cfg, folds=range(5)):
    sample = test_pixels = test_hashes = None
    for fold in folds:
        started = time.monotonic()
        if fold is None:
            fit, held = np.arange(len(rows)), np.array([], dtype=int)
            folder = Path("/kaggle/working/exp") / EXP_ID
        else:
            fit, held = grouped_split(rows.label.to_numpy(), groups, fold=fold)
            assert np.array_equal(held, np.flatnonzero(plan.fold.eq(fold)))
            assert np.array_equal(fit, np.flatnonzero(plan.fold.ne(fold)))
            folder = OUT / f"fold{fold}"
        folder.mkdir(parents=True, exist_ok=True)
        best = folder / "best.pt"
        weights = {}
        if cfg.pretrained:
            filename = Path(WEIGHTS[cfg.backbone][1].url).name
            files = sorted(INPUT.rglob(filename))
            assert len(files)==1
            with files[0].open("rb") as fp:
                weights[filename] = hashlib.file_digest(fp,"sha256").hexdigest()
        inputs_signature = {"train_plan":PLAN_SHA,
                            "submission_metadata":hashlib.sha256((root/"sample_submission.csv").read_bytes()).hexdigest(),
                            "weights":weights, "training":TRAINING_SIGNATURE, "input_path":str(root),
                            "code_sha256":TRAINING_CODE_SHA}
        if TRAIN_TEST_SHA is not None:
            inputs_signature["unlabeled_png_sha256"] = TRAIN_TEST_SHA
        if TEACHERS:
            _, sample = read_metadata(root,include_test=True)
            teacher, teacher_files = load_teachers(list(range(5)) if fold is None else [fold], sample)
            inputs_signature["teacher_arrays"] = teacher_files
        fingerprint = hashlib.sha256(json.dumps(
            {"config":asdict(cfg),"inputs":inputs_signature,"fold":fold},
            sort_keys=True,separators=(",",":")).encode()).hexdigest()
        for artifact in INPUT.rglob("completed.json"):
            if not any(name in artifact.parts for name in RESUME_SLUGS):
                continue
            if artifact.parent.name != f"fold{fold}":
                continue
            record = json.loads(artifact.read_text())
            if record.get("fingerprint") != fingerprint:
                continue
            if Config(**record["config"]) != cfg or record["plan_sha256"] != PLAN_SHA or record["fold"] != fold:
                continue
            if not best.exists():
                shutil.copy2(artifact.parent / "best.pt", best)
                shutil.copy2(artifact.parent / "summary.json", folder / "summary.json")
            if record["test"] == SAVE_TEST and not (folder / "completed.json").exists():
                shutil.copytree(artifact.parent, folder, dirs_exist_ok=True)
            break
        if (folder / "completed.json").exists():
            record = json.loads((folder / "completed.json").read_text())
            if record.get("fingerprint") != fingerprint:
                raise ValueError(f"Existing fold {fold} fingerprint mismatch. Choose a new working directory.")
            if Config(**record["config"]) == cfg and record["plan_sha256"] == PLAN_SHA and record["test"] == SAVE_TEST:
                print(f"Reused completed fold {fold}", flush=True)
                continue
        if not best.exists() and REUSE:
            for path in INPUT.rglob("split.csv"):
                candidate = path.parent / "runs" / cfg.name / "best.pt"
                if not candidate.is_file():
                    continue
                split = pd.read_csv(path)
                pd.testing.assert_frame_equal(split[["id","label","group"]], plan[["id","label","group"]])
                if np.array_equal(split.split.eq("validation"), plan.fold.eq(fold)):
                    shutil.copy2(candidate, best)
                    shutil.copy2(candidate.parent / "summary.json", folder / "summary.json")
                    shutil.copy2(candidate.parent / "history.csv", folder / "history.csv")
                    break
        if not best.exists():
            assert not REUSE, f"Archived fold {fold} unavailable"
            train_rows, train_pixels = rows.iloc[fit], pixels[fit]
            train_targets = None
            unlabeled = None
            if FIXMATCH:
                _, sample = read_metadata(root, include_test=True)
                if test_pixels is None:
                    test_pixels = load_images(root/"test",sample.id,threads=12)
                if test_hashes is None:
                    test_hashes = np.array([hashlib.blake2b(rgb,digest_size=16).hexdigest() for rgb in test_pixels])
                keep = ~np.isin(test_hashes,groups[held])
                unlabeled = GalaxyDataset(sample.id[keep],cfg.image_size,images=test_pixels[keep],crop_size=cfg.crop_size)
            if PSEUDO_LABEL:
                pred = teacher.argmax(1)
                if PSEUDO_MODE != "hard":
                    chosen = np.arange(len(sample))
                    temperature = .5 if PSEUDO_MODE == "soft" else cfg.distill_temperature
                    target = teacher.clip(min=1e-9)**(1/temperature)
                    target = target / target.sum(1,keepdims=True)
                    train_targets = np.column_stack([
                        np.concatenate([np.eye(10)[train_rows.label.to_numpy()],target]),
                        np.r_[np.ones(len(fit)),np.zeros(len(sample))],
                    ]).astype(np.float32)
                else:
                    chosen = select_hard_pseudo(teacher,train_rows.label.to_numpy(),
                                                PSEUDO_THRESHOLD,PSEUDO_MAX,PSEUDO_CLASS_CAP)
                if len(chosen):
                    selected_pixels = load_images(root/"test",sample.id.iloc[chosen])
                    excluded = set(groups[held])
                    keep = np.array([hashlib.blake2b(rgb,digest_size=16).hexdigest() not in excluded
                                     for rgb in selected_pixels])
                    chosen = chosen[keep]
                    if train_targets is not None:
                        train_targets = train_targets[np.r_[np.ones(len(fit),dtype=bool),keep]]
                    pseudo = sample.iloc[chosen].assign(label=pred[chosen])
                    train_rows = pd.concat([train_rows,pseudo],ignore_index=True)
                    train_pixels = np.concatenate([train_pixels,selected_pixels[keep]])
                    del selected_pixels
                dump_json(folder/"pseudo_counts.json",{"per_class":np.bincount(pred[chosen],minlength=10).tolist(),
                                                      "mode":PSEUDO_MODE,
                                                      "threshold":PSEUDO_THRESHOLD if PSEUDO_MODE == "hard" else None})
            train_one(cfg, train_rows, train_pixels, None if fold is None else rows.iloc[held],
                      None if fold is None else pixels[held], folder, DEVICE, 4, INPUT,
                      report_dihedral=True, train_targets=train_targets, unlabeled=unlabeled)
            del train_rows, train_pixels, train_targets, unlabeled
        model, saved = load_checkpoint(best, DEVICE)
        assert saved == cfg, (saved, cfg)
        seed_process(cfg.seed)
        angular = {f"rot{n}{suffix}": tuple((step * 360.0 / n, flip)
                   for flip in flips for step in range(n))
                   for n in (8,16) for suffix,flips in (("",(False,)),("_flip",(False,True)))} if ANGULAR else {}
        if fold is not None:
            frame = rows.iloc[held].reset_index(drop=True)
            val = GalaxyDataset(frame.id, cfg.image_size, images=pixels[held], labels=frame.label.to_numpy(),
                                crop_size=cfg.crop_size)
            loader = make_loader(val, cfg.batch_size, DEVICE, 4, cfg.seed)
            d4, y, ids, identity, rot = predict(model, loader, DEVICE, DIHEDRAL8,
                                                 return_identity=True, return_rotate4=True)
            assert ids == frame.id.tolist() and np.array_equal(y, frame.label)
            predictions = {"identity":identity, "rotate4":rot, "dihedral8":d4}
            for view, transforms in angular.items():
                predictions[view], _, keys, _ = predict(model,loader,DEVICE,transforms)
                assert keys == ids
            for view, p in predictions.items():
                assert np.isfinite(p).all() and np.allclose(p.sum(1), 1, atol=1e-5)
                table = frame.assign(fold=fold)
                table[[f"p{i}" for i in CLASSES]] = p
                table.to_csv(folder/f"oof_{view}.csv", index=False)
            del loader, val
        if SAVE_TEST:
            if test_pixels is None:
                _, sample = read_metadata(root, include_test=True)
                assert len(sample)==14736
                test_pixels = load_images(root/"test",sample.id,threads=12)
            ds = GalaxyDataset(sample.id,cfg.image_size,images=test_pixels,crop_size=cfg.crop_size)
            loader = make_loader(ds,cfg.batch_size,DEVICE,4,cfg.seed)
            p, _, ids, plain, rot = predict(model,loader,DEVICE,DIHEDRAL8,
                                                 return_identity=True,return_rotate4=True)
            assert ids == sample.id.tolist() and len(ids)==14736
            np.save(folder/"test_dihedral8.npy",p)
            np.save(folder/"test_identity.npy",plain)
            sample[["id"]].to_csv(folder/"test_ids.csv", index=False)
            np.save(folder/"test_rotate4.npy",rot)
            for view, transforms in angular.items():
                values, _, ids, _ = predict(model,loader,DEVICE,transforms)
                assert ids == sample.id.tolist()
                np.save(folder/f"test_{view}.npy",values)
            del loader, ds
        dump_json(folder/"completed.json", {"fold":fold,"config":asdict(cfg),"plan_sha256":PLAN_SHA,
                                           "test":SAVE_TEST,"training_signature":TRAINING_SIGNATURE,"fingerprint":fingerprint,"inputs":inputs_signature,"wall_seconds":time.monotonic()-started})
        if fold is None:
            filename = folder / f"submission_{EXP_ID}.csv"
            sample.assign(label=p.argmax(1)).to_csv(filename,index=False)
            np.save(folder/"test_probs.npy", p)
            summary = json.loads((folder/"summary.json").read_text())
            assert summary["epochs_run"] == cfg.epochs
            summary.update(view="dihedral8", labeled_rows=len(fit),
                           pseudo_per_class=json.loads((folder/"pseudo_counts.json").read_text())["per_class"],
                           validation=validate_submission(filename,sample,include_label_counts=False))
            dump_json(folder/"metrics.json",summary)
            print(f"Completed full fit {EXP_ID}",flush=True)
        else:
            print(f"Completed fold {fold}: {weighted_macro(y,d4)}",flush=True)
        del model
        torch.cuda.empty_cache()

run_cv(CFG, [None] if FULL_DATA else FOLDS)

if not FULL_DATA and SAVE_TEST and set(FOLDS) == set(range(5)):
    result = Path("/kaggle/working/exp") / EXP_ID
    result.mkdir(parents=True,exist_ok=True)
    tables = {}
    for path in (OUT/"fold0").glob("oof_*.csv"):
        view = path.stem.removeprefix("oof_")
        table = pd.concat([pd.read_csv(OUT/f"fold{f}"/path.name) for f in range(5)])
        assert table.id.is_unique
        table = plan[["id","label","fold"]].merge(table,on=["id","label","fold"],validate="one_to_one")
        assert len(table)==len(plan)
        p = table[[f"p{i}" for i in CLASSES]].to_numpy()
        tables[view] = (weighted_macro(table.label,p),p)
    view = EXPORT_VIEW or max(tables,key=lambda v:tables[v][0]["weighted_f1"])
    report,p = tables[view]
    labels = p.argmax(1)
    matrix = confusion_matrix(rows.label,labels,labels=CLASSES)
    by_class = f1_score(rows.label,labels,labels=CLASSES,average=None,zero_division=0)
    by_fold = [f1_score(rows.label[plan.fold.eq(f)],labels[plan.fold.eq(f)],average="weighted") for f in range(5)]
    elapsed = [json.loads((OUT/f"fold{f}"/"completed.json").read_text())["wall_seconds"]/60 for f in range(5)]
    report.update(view=view, per_class=by_class.tolist(), fold_mean=float(np.mean(by_fold)),
                  fold_std=float(np.std(by_fold)), minutes=sum(elapsed), fold_minutes=elapsed)
    test = np.mean([np.load(OUT/f"fold{f}"/f"test_{view}.npy",allow_pickle=False) for f in range(5)],axis=0)
    np.save(result/"oof_probs.npy",p)
    np.save(result/"test_probs.npy",test)
    pd.DataFrame(matrix,index=CLASSES,columns=CLASSES).to_csv(result/"confusion.csv")
    _,sample = read_metadata(root,include_test=True)
    filename = f"submission_{EXP_ID}.csv"
    sample.assign(label=test.argmax(1)).to_csv(result/filename,index=False)
    pseudo = []
    for f in range(5):
        counts = OUT/f"fold{f}"/"pseudo_counts.json"
        if counts.is_file():
            pseudo.append(json.loads(counts.read_text())["per_class"])
    report["pseudo_per_class_by_fold"] = pseudo
    report["validation"] = validate_submission(result/filename,sample,include_label_counts=False)
    dump_json(result/"metrics.json",report)
    submissions = result.parents[1]/"submissions"
    submissions.mkdir(exist_ok=True)
    shutil.copy2(result/filename,submissions/filename)
'''

def main():
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--folds",type=int,nargs="+",default=list(range(5)))
    p.add_argument("--reuse",action="store_true")
    p.add_argument("--test",action="store_true")
    p.add_argument("--settings",default="")
    p.add_argument("--resume-from",nargs="+",default=[])
    p.add_argument("--fixmatch",action="store_true")
    p.add_argument("--full-data",action="store_true")
    p.add_argument("--teachers",type=json.loads,default={})
    p.add_argument("--teacher-hashes",type=json.loads,default={})
    p.add_argument("--exp-id")
    p.add_argument("--export-view",choices=("identity","rotate4","dihedral8"))
    p.add_argument("--pseudo-mode",choices=("hard","soft","distill"),default="hard")
    p.add_argument("--pseudo-threshold",type=float,default=.90)
    p.add_argument("--pseudo-max",type=float,default=0)
    p.add_argument("--pseudo-class-cap",type=float,default=1.5)
    a=p.parse_args()
    if a.full_data and (not a.test or not a.teachers or a.reuse or a.fixmatch or a.resume_from):
        p.error("Full fit requires test export, explicit teachers, and fresh weights")
    if a.teachers:
        assert not a.reuse and all(w > 0 for w in a.teachers.values()) and abs(sum(a.teachers.values())-1)<1e-8
        if any("b2-baseline" in name or "effnet" in name or "stage-c" in name for name in a.teachers):
            p.error("New runs require ConvNeXt-only teachers")
    slug="an2dl-cv-"+a.name
    sha=hashlib.sha256((ROOT/"artifacts/recipe-study/fold_plan.csv").read_bytes()).hexdigest()
    base="BENCHMARK[1]" if a.name.startswith("b2") else "BENCHMARK[2]"
    header=(f"PLAN_SHA={sha!r}\nFOLDS={a.folds!r}\nREUSE={a.reuse!r}\nSAVE_TEST={a.test!r}\n"
            f"CFG=replace({base}{', '+a.settings if a.settings else ''})\n")
    id_by_name = {"e03-baseline":"B1", "native-full":"B2", "b2-baseline":"B8",
                  "d1-hard":"D1","d1b-capped":"D1b","d3-soft":"D3","d4-distill":"D4",
                  "b4a-ema99-full":"B4a","b4b-ema995-full":"B4b",
                  "f2-smooth01-full":"F2a","f2-smooth015-full":"F2b","d5-round2":"D5"}
    inferred = a.name.split("-")[0].upper() if a.name.endswith("-full") else a.name
    if a.name.startswith("d1-hard-"):
        inferred = "D1" + a.name.removeprefix("d1-hard-")
    header += (f"EXP_ID={a.exp_id or id_by_name.get(a.name,inferred)!r}\nFIXMATCH={a.fixmatch!r}\nTEACHERS={a.teachers!r}\nPSEUDO_THRESHOLD={a.pseudo_threshold!r}\n"
               f"TEACHER_HASHES={a.teacher_hashes!r}\nEXPORT_VIEW={a.export_view!r}\nFULL_DATA={a.full_data!r}\n"
               f"ANGULAR={a.name == 'f1-rotation-full'!r}\nPSEUDO_MODE={a.pseudo_mode!r}\nPSEUDO_MAX={a.pseudo_max!r}\nPSEUDO_CLASS_CAP={a.pseudo_class_cap!r}\n")
    resume_slugs = [source.rsplit("/",1)[-1] for source in a.resume_from]
    signature = dict(teachers=a.teachers,mode=a.pseudo_mode,threshold=a.pseudo_threshold,
                     max_ratio=a.pseudo_max,class_cap=a.pseudo_class_cap,fixmatch=a.fixmatch)
    code_sha = hashlib.sha256((ROOT/"src/an2dl.py").read_bytes() + BODY.encode()).hexdigest()
    header += f"TRAINING_CODE_SHA={code_sha!r}\n"
    header += f"RESUME_SLUGS={resume_slugs!r}\nTRAINING_SIGNATURE={signature!r}\n"
    nb=ROOT/"notebooks"/f"cv_{a.name}.ipynb"
    write_notebook(nb,[cell("# Grouped galaxy morphology CV\n\nFit and score the original grouped folds on Kaggle T4.", "markdown"),
                      *common_cells(),cell(header+BODY)])
    kernels=[f"{OWNER}/an2dl-recipe-e03-f1"]
    if a.reuse:
        kernels=[f"{OWNER}/{TRAIN_SLUG}"]+[f"{OWNER}/an2dl-recipe-{'e02-rotate' if base=='BENCHMARK[1]' else 'e03'}-f{i}" for i in range(1,5)]
        if base=="BENCHMARK[1]": kernels.append(f"{OWNER}/an2dl-recipe-e03-f1")
    datasets = [DATASET,WEIGHTS]
    if "convnext_small" in a.settings:
        datasets.append(f"{OWNER}/an2dl-convnext-small-weights")
    if "swin_t" in a.settings:
        datasets.append(f"{OWNER}/an2dl-torchvision-swin-weights")
    teachers = [f"{OWNER}/{k}" for k in a.teachers]
    dependencies = list(dict.fromkeys(kernels + a.resume_from + teachers))
    stage(Path("/tmp")/slug,nb,slug,"AN2DL CV "+a.name,datasets,dependencies)

if __name__=="__main__":
    main()
