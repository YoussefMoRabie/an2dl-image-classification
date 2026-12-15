"""Stage H runtime, appended to the shared competition helpers in Kaggle notebooks."""


def stage_h_digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def stage_h_model(inputs):
    if SPEC["revision"] is None:
        file, = inputs.rglob("convnext_tiny-983f1562.pth")
        root = file.parent
    else:
        file = Path(hf_hub_download(repo_id=f"timm/{SPEC['model']}", filename="model.safetensors",
                                    revision=SPEC["revision"], token=False, cache_dir="/tmp/an2dl-hf"))
    actual_sha = stage_h_digest(file)
    if actual_sha != SPEC["weight_sha"]:
        raise ValueError(f"Unexpected weights SHA-256 for {SPEC['model']}: {actual_sha}")
    print(f"Pretrained {SPEC['model']} {file.name} sha256={actual_sha}",flush=True)
    if SPEC["revision"] is None:
        return make_model(SPEC["model"],True,root,stochastic_depth_prob=SPEC["drop_path"])
    options = {"img_size":SPEC["size"]} if SPEC["model"].startswith(("vit_","eva02_")) else {}
    return timm.create_model(SPEC["model"],pretrained=True,num_classes=len(CLASSES),
                             drop_path_rate=SPEC["drop_path"],
                             pretrained_cfg_overlay={"file":str(file),"custom_load":False},**options)


def stage_h_groups(model):
    named = list(model.named_parameters())
    classifier = model.classifier if SPEC["revision"] is None else model.get_classifier()
    head_params = list(classifier.parameters())
    head = {id(p) for p in head_params}
    no_decay = model.no_weight_decay() if hasattr(model,"no_weight_decay") else set()
    transformer = SPEC["transformer"]
    depth = len(model.blocks) if transformer else 0
    first_name, first = next((name,p) for name,p in named
                            if id(p) not in head and (not transformer or name.startswith("blocks.0.")))
    groups = {}
    for name,p in named:
        exponent = 0
        if transformer:
            if name.startswith("blocks."):
                exponent = depth-int(name.split(".")[1])
            elif name.startswith(("patch_embed.", "pos_embed", "cls_token", "reg_token")):
                exponent = depth+1
        lr = SPEC["head_lr"] if id(p) in head else SPEC["lr"] * SPEC["layer_decay"]**exponent
        decay = 0.0 if p.ndim <= 1 or name in no_decay else SPEC["weight_decay"]
        if (lr,decay) not in groups:
            groups[lr,decay] = dict(params=[],lr=lr,weight_decay=decay)
        groups[lr,decay]["params"].append(p)
    assert head and sum(len(g["params"]) for g in groups.values()) == len(named)
    return list(groups.values()), {first_name:first, "head":head_params[0]}


def stage_h_dataset(model, *args, **kwargs):
    dataset = GalaxyDataset(*args,**kwargs)
    if SPEC["revision"] is not None:
        cfg = timm.data.resolve_model_data_config(model)
        dataset.transform.transforms[-1] = transforms.Normalize(cfg["mean"],cfg["std"])
        if cfg["interpolation"] == "bilinear":
            dataset.transform.transforms[0].interpolation = InterpolationMode.BILINEAR
    return dataset


def stage_h_fit(model, train_batches, val_batches, out, device):
    groups, probes = stage_h_groups(model)
    optimizer = torch.optim.AdamW(groups)
    scaler = torch.amp.GradScaler("cuda",enabled=device.type=="cuda")
    loss_fn = nn.CrossEntropyLoss(label_smoothing=SPEC["smoothing"],reduction="sum")
    accumulation = SPEC["effective_batch"] // SPEC["batch"]
    assert accumulation * SPEC["batch"] == SPEC["effective_batch"]
    steps = math.ceil(len(train_batches)/accumulation)
    warmup = SPEC["warmup_epochs"] * steps
    total = SPEC["epochs"] * steps
    def schedule(step):
        if step < warmup:
            return (step+1)/warmup
        progress = (step-warmup)/max(1,total-warmup-1)
        wave = (1+math.cos(math.pi*min(progress,1)))/2
        return SPEC["cosine_floor"]+(1-SPEC["cosine_floor"])*wave
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,schedule)
    probe_groups = {name:next(group for group in optimizer.param_groups
                             if any(p is param for p in group["params"])) for name,param in probes.items()}
    lr_log = {name:{"initial":g["lr"],"peak":g["initial_lr"],
                    "planned_epoch1_last_step":g["initial_lr"]*schedule(steps-1)}
              for name,g in probe_groups.items()}
    print(json.dumps({"epoch":1,"effective_learning_rates":lr_log}),flush=True)
    best, best_epoch, history = -1.,0,[]
    gate = None
    reduced_lr = False
    for epoch in range(1,SPEC["epochs"]+1):
        started = time.monotonic()
        total_loss = torch.zeros((),device=device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        count = len(train_batches.dataset)
        for idx, (images,y,_) in enumerate(train_batches):
            chunk_first = (idx//accumulation)*SPEC["effective_batch"]
            chunk_size = min(SPEC["effective_batch"],count-chunk_first)
            y = y.to(device,non_blocking=True)
            with amp(device):
                loss = loss_fn(model(image_batch(images,device)),y)
            scaler.scale(loss/chunk_size).backward()
            total_loss += loss.detach()
            if (idx+1) % accumulation == 0 or idx+1 == len(train_batches):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
        pred,y,_,_ = predict(model,val_batches,device)
        stat = weighted_macro(y,pred)
        row = dict(epoch=epoch,train_loss=total_loss.item()/count,seconds=time.monotonic()-started,**stat)
        if SPEC.get("reduce_backbone_on_spike"):
            row["backbone_peak_lr"] = SPEC["lr"] * (.5 if reduced_lr else 1)
            previous = history[-1]["train_loss"] if history else None
            loss_now = row["train_loss"]
            if not math.isfinite(loss_now):
                row["train_loss"] = None
            spike = not math.isfinite(loss_now) or (
                previous is not None and loss_now>1.25*previous and loss_now-previous>.25)
            if spike and not reduced_lr:
                for idx,group in enumerate(optimizer.param_groups):
                    if group["initial_lr"] != SPEC["head_lr"]:
                        scheduler.base_lrs[idx] *= .5
                        group["initial_lr"] *= .5
                        group["lr"] *= .5
                reduced_lr = True
                row["backbone_lr_adjusted_to"] = SPEC["lr"]*.5
                print(json.dumps({"epoch":epoch,"reason":"training loss spike",
                                  "next_backbone_peak_lr":SPEC["lr"]*.5}),flush=True)
            elif not math.isfinite(loss_now):
                raise FloatingPointError("Training loss is nonfinite after reducing the backbone learning rate")
        history.append(row)
        pd.DataFrame(history).to_csv(out/"history.csv",index=False)
        print(json.dumps(row),flush=True)
        if stat["weighted_f1"] > best:
            best,best_epoch = stat["weighted_f1"],epoch
            save = out/"best.part"
            torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},save)
            save.replace(out/"best.pt")
        if (SCREEN or SPEC.get("pseudo_fold0_gate")) and FOLD == 0 and epoch == SPEC["gate_epoch"]:
            gate = dict(epoch=epoch,weighted_f1_identity=row["weighted_f1"],train_loss=row["train_loss"],
                        best_weighted_f1_identity=best,threshold=SPEC["gate_f1"],
                        passed=best >= SPEC["gate_f1"])
            print(json.dumps({"sanity_gate":gate}),flush=True)
            if not gate["passed"]:
                break
        if SPEC["patience"] is not None and epoch-best_epoch >= SPEC["patience"]:
            break
    return history,best_epoch,gate


def stage_h_teacher(inputs, sample, out, fit_rows, excluded, root):
    values = []
    for slug, expected in TEACHERS.items():
        file, = (p for p in inputs.rglob("test_dihedral8.npy") if slug in p.parts)
        assert stage_h_digest(file) == expected["test_sha"]
        record = json.loads((file.parent/"completed.json").read_text())
        assert record["fold"] == FOLD and record["plan_sha256"] == PLAN_SHA and record["test"]
        if expected.get("legacy"):
            assert record["config"]["backbone"] in ("convnext_tiny","convnext_small")
        else:
            assert not record["teachers"] and record["spec"]["exp"] == expected["exp"]
            assert record["test_sha"] == expected["test_sha"]
        pd.testing.assert_series_equal(pd.read_csv(file.parent/"test_ids.csv",dtype=str).id,sample.id)
        p = np.load(file,allow_pickle=False)
        assert p.shape == (len(sample),len(CLASSES)) and np.isfinite(p).all()
        assert (p >= 0).all() and np.allclose(p.sum(1),1,atol=1e-5)
        values.append(p)
    teacher = np.mean(values,axis=0)
    if PSEUDO_POLICY == "fallback":
        picked = select_hard_pseudo(teacher,fit_rows.label.to_numpy(),.90,0,1.5)
    else:
        cap = np.nextafter(5250/len(fit_rows),np.inf)
        picked = select_hard_pseudo(teacher,fit_rows.label.to_numpy(),.099,cap,1.5)
    pseudo = sample.iloc[picked].assign(label=teacher[picked].argmax(1))
    images = load_images(root/"test",pseudo.id)
    keep = np.array([hashlib.blake2b(x,digest_size=16).hexdigest() not in excluded for x in images])
    pseudo = pseudo.iloc[keep]
    dump_json(out/"pseudo_counts.json",dict(total=len(pseudo),
              per_class=np.bincount(pseudo.label,minlength=len(CLASSES)).tolist(),
              policy=PSEUDO_POLICY,
              min_confidence=float(teacher[picked[keep]].max(1).min()) if len(pseudo) else None))
    return pseudo,images[keep]


def run_stage_h():
    device = torch.device("cuda")
    assert torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(0)
    inputs, out = Path("/kaggle/input"), Path("/kaggle/working/cv")/f"fold{FOLD}"
    out.mkdir(parents=True,exist_ok=True)
    started = time.monotonic()
    seed_process(SPEC["seed"])
    root = find_data_root(inputs)
    rows = read_metadata(root)
    pixels, groups = load_training_images(root,rows)
    plan = pd.read_csv(next(p for p in inputs.rglob("fold_plan.csv") if stage_h_digest(p)==PLAN_SHA))
    pd.testing.assert_frame_equal(rows.assign(group=groups),plan[["id","label","group"]])
    assert len(plan) == 4328 and plan.groupby("group").fold.nunique().max()==1
    fit,held = grouped_split(rows.label.to_numpy(),groups,FOLD)
    assert np.array_equal(fit,np.flatnonzero(plan.fold.ne(FOLD))) and np.array_equal(held,np.flatnonzero(plan.fold.eq(FOLD)))
    torch.cuda.reset_peak_memory_stats()
    model = stage_h_model(inputs).to(device,memory_format=torch.channels_last)
    val = stage_h_dataset(model,rows.id.iloc[held],SPEC["size"],images=pixels[held],labels=rows.label.iloc[held])
    val_batches = make_loader(val,SPEC["batch"],device,4,SPEC["seed"])
    if RESUME:
        marker, = (p for p in inputs.rglob("completed.json") if RESUME in p.parts)
        old = json.loads(marker.read_text())
        assert old["spec"] == SPEC and old["fold"] == FOLD and old["plan_sha256"] == PLAN_SHA
        assert not old["teachers"] and not TEACHERS and old["screen"]
        checkpoint = marker.parent/"best.pt"
        assert stage_h_digest(checkpoint) == old["checkpoint_sha"]
        shutil.copy2(checkpoint,out/"best.pt")
        shutil.copy2(marker.parent/"history.csv",out/"history.csv")
        history = pd.read_csv(out/"history.csv").to_dict("records")
        previous = json.loads((marker.parent/"summary.json").read_text())
        assert previous["sanity_gate"]["passed"]
        best_epoch = previous["best_epoch"]
        gate = previous["sanity_gate"]
    else:
        fit_rows,fit_pixels = rows.iloc[fit],pixels[fit]
        if TEACHERS:
            _,sample = read_metadata(root,include_test=True)
            pseudo,images = stage_h_teacher(inputs,sample,out,fit_rows,set(groups[held]),root)
            fit_rows = pd.concat([fit_rows,pseudo],ignore_index=True)
            fit_pixels = np.concatenate([fit_pixels,images])
            del images
        train = stage_h_dataset(model,fit_rows.id,SPEC["size"],images=fit_pixels,labels=fit_rows.label,augment=True)
        batches = make_loader(train,SPEC["batch"],device,4,SPEC["seed"],shuffle=True)
        retry = False
        try:
            history,best_epoch,gate = stage_h_fit(model,batches,val_batches,out,device)
        except torch.cuda.OutOfMemoryError:
            if not SPEC.get("checkpoint_on_oom"):
                raise
            retry = True
        if retry:
            print("CUDA out of memory. Restarting from the pinned weights with gradient checkpointing.",flush=True)
            del model,batches,val_batches
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            seed_process(SPEC["seed"])
            model = stage_h_model(inputs).to(device,memory_format=torch.channels_last)
            model.set_grad_checkpointing(True)
            batches = make_loader(train,SPEC["batch"],device,4,SPEC["seed"],shuffle=True)
            val_batches = make_loader(val,SPEC["batch"],device,4,SPEC["seed"])
            history,best_epoch,gate = stage_h_fit(model,batches,val_batches,out,device)
        del batches,train,fit_pixels
    model.load_state_dict(torch.load(out/"best.pt",map_location="cpu",weights_only=True))
    d4,y,ids,identity,rot = predict(model,val_batches,device,DIHEDRAL8,return_identity=True,return_rotate4=True)
    assert ids==rows.id.iloc[held].tolist() and np.array_equal(y,rows.label.iloc[held])
    for view,prob in (("identity",identity),("rotate4",rot),("dihedral8",d4)):
        table = rows.iloc[held].copy().assign(fold=FOLD)
        table[[f"p{i}" for i in CLASSES]] = prob
        table.to_csv(out/f"oof_{view}.csv",index=False)
    summary = dict(best_epoch=best_epoch,epochs_run=len(history),training_seconds=sum(r["seconds"] for r in history),
                   identity=weighted_macro(y,identity),dihedral8=weighted_macro(y,d4),
                   sanity_gate=gate,
                   peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20,
                   peak_gpu_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    if SPEC.get("checkpoint_on_oom"):
        summary["gradient_checkpointing"] = retry
    test_sha = None
    promotion = SPEC.get("fold0_promotion_f1") if FOLD == 0 else None
    save_test = not SCREEN and (promotion is None or
                (gate["passed"] and summary["dihedral8"]["weighted_f1"] >= promotion))
    if save_test:
        _,sample = read_metadata(root,include_test=True)
        assert len(sample)==14736
        test = stage_h_dataset(model,sample.id,SPEC["size"],images=load_images(root/"test",sample.id,threads=12))
        tta,_,ids,_ = predict(model,make_loader(test,SPEC["batch"],device,4,SPEC["seed"]),device,DIHEDRAL8)
        assert ids==sample.id.tolist() and np.isfinite(tta).all() and np.allclose(tta.sum(1),1,atol=1e-5)
        np.save(out/"test_dihedral8.npy",tta)
        sample[["id"]].to_csv(out/"test_ids.csv",index=False)
        test_sha = stage_h_digest(out/"test_dihedral8.npy")
        filename = out/f"submission_{SPEC['exp']}_{'pseudo' if TEACHERS else 'cv'}_f{FOLD}.csv"
        sample.assign(label=tta.argmax(1)).to_csv(filename,index=False)
        summary["validation"] = validate_submission(filename,sample,include_label_counts=False)
    dump_json(out/"summary.json",summary)
    dump_json(out/"metrics.json",summary)
    dump_json(out/"completed.json",dict(fold=FOLD,plan_sha256=PLAN_SHA,spec=SPEC,teachers=TEACHERS,
              screen=SCREEN,test=save_test,test_sha=test_sha,checkpoint_sha=stage_h_digest(out/"best.pt"),
              pseudo_policy=PSEUDO_POLICY,
              wall_seconds=time.monotonic()-started))
    print(json.dumps(summary),flush=True)
