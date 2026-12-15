"""Training runtime embedded in the final private Kaggle notebook."""


def investment_train(model, dataset, config, out, attempt, history):
    device = torch.device("cuda:0")
    loader = make_loader(dataset,8,device,2,config["seed"],shuffle=True)
    optimizer = torch.optim.AdamW(stage_h_groups(model)[0])
    scaler = torch.amp.GradScaler("cuda")
    criterion = nn.CrossEntropyLoss(label_smoothing=.05,reduction="sum")
    steps = math.ceil(len(loader)/4)
    def multiplier(step):
        if step < steps:
            return (step+1)/steps
        progress = min(1,(step-steps)/max(1,21*steps-1))
        return .05+.95*(1+math.cos(math.pi*progress))/2
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer,multiplier)
    for epoch in range(1,23):
        start = time.monotonic()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        correct = count = accumulated = skipped_loss = skipped_gradient = 0
        loss_total = 0.
        for i,(images,y,_) in enumerate(loader):
            y = y.to(device,non_blocking=True)
            with amp(device):
                logits = model(image_batch(images,device))
                loss = criterion(logits,y)
            value = float(loss.detach())
            if math.isfinite(value):
                scaler.scale(loss/32).backward()
                loss_total += value
                correct += int((logits.detach().argmax(1)==y).sum())
                count += len(y)
                accumulated += len(y)
            else:
                skipped_loss += 1
                print(f"Skipped non-finite loss at epoch {epoch}, microbatch {i+1}",flush=True)
            if (i+1)%4==0 or i+1==len(loader):
                if accumulated:
                    scaler.unscale_(optimizer)
                    if accumulated!=32:
                        for param in model.parameters():
                            if param.grad is not None:
                                param.grad.mul_(32/accumulated)
                    norm = nn.utils.clip_grad_norm_(model.parameters(),1.0)
                    if torch.isfinite(norm):
                        scaler.step(optimizer)
                    else:
                        skipped_gradient += 1
                        print(f"Skipped non-finite gradients at epoch {epoch}, window {i//4+1}",flush=True)
                    scaler.update()
                optimizer.zero_grad(set_to_none=True)
                accumulated = 0
                schedule.step()
        loss = loss_total/count if count else None
        accuracy = correct/count if count else 0.
        row=dict(attempt=attempt,seed=config["seed"],backbone_lr=config["lr"],epoch=epoch,
                 train_loss=loss,train_accuracy=accuracy,skipped_loss_steps=skipped_loss,
                 skipped_gradient_steps=skipped_gradient,seconds=time.monotonic()-start)
        history.append(row)
        history_file = out/"history.csv"
        temp = history_file.with_suffix(".part")
        pd.DataFrame(history).to_csv(temp,index=False)
        temp.replace(history_file)
        print(json.dumps(row),flush=True)
        if epoch==2 and (accuracy<.5 or loss is None or loss>1.8):
            return False
    return True


def investment_worker(seed, mode, spec_file, cache, out):
    global SPEC
    assert torch.cuda.device_count()==1
    if mode=="single":
        assert torch.cuda.get_device_properties(0).total_memory>=15_000_000_000
    else:
        assert "T4" in torch.cuda.get_device_name(0)
    device = torch.device("cuda:0")
    base_spec=json.loads(spec_file.read_text())
    input_root=Path(os.environ.get("AN2DL_INPUT_ROOT","/kaggle/input"))
    rows=pd.read_csv(cache/"fit_rows.csv",dtype={"id":str})
    sample=pd.read_csv(cache/"sample.csv",dtype={"id":str})
    train_pixels=np.load(cache/"fit_pixels.npy",mmap_mode="r",allow_pickle=False)
    history=[]
    for attempt in (1,2):
        SPEC=dict(base_spec,seed=seed+attempt-1,lr=1e-4 if attempt==1 else 5e-5)
        seed_process(SPEC["seed"])
        model=stage_h_model(input_root).to(device,memory_format=torch.channels_last)
        train=stage_h_dataset(model,rows.id,384,images=train_pixels,labels=rows.label,augment=True)
        passed=investment_train(model,train,SPEC,out,attempt,history)
        del train
        if passed:
            break
        print(f"Seed {SPEC['seed']} collapse guard stopped attempt {attempt}",flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    stats=dict(original_seed=seed,actual_seed=SPEC["seed"],backbone_lr=SPEC["lr"],attempt=attempt,
               epochs=sum(r["attempt"]==attempt for r in history),collapse=not passed,accepted=False)
    if not passed:
        dump_json(out/"metrics.json",stats)
        return
    if mode=="fold4":
        fold=SPEC["fold"]
        held=pd.read_csv(cache/"held_rows.csv",dtype={"id":str})
        val=stage_h_dataset(model,held.id,384,images=np.load(cache/"held_pixels.npy",mmap_mode="r"),
                            labels=held.label)
        d4,y,ids,_=predict(model,make_loader(val,8,device,2,SPEC["seed"]),device,DIHEDRAL8)
        assert ids==held.id.tolist() and np.array_equal(y,held.label)
        stats[f"fold{fold}_dihedral8_weighted_f1"]=weighted_macro(y,d4)["weighted_f1"]
        held[[f"p{i}" for i in CLASSES]]=d4
        held.to_csv(out/"oof_dihedral8.csv",index=False)
    data=stage_h_dataset(model,sample.id,384,images=np.load(cache/"test_pixels.npy",mmap_mode="r"))
    test,_,ids,_=predict(model,make_loader(data,8,device,2,SPEC["seed"]),device,DIHEDRAL8)
    assert ids==sample.id.tolist() and np.isfinite(test).all()
    assert (test>=0).all() and np.allclose(test.sum(1),1,atol=1e-5)
    h1=np.load(cache/"H1.npy",allow_pickle=False)
    agreement=float(np.mean(test.argmax(1)==h1.argmax(1)))
    stats.update(agreement=agreement,accepted=agreement>=.85,peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20)
    np.save(out/"test_dihedral8.npy",test)
    sample[["id"]].to_csv(out/"test_ids.csv",index=False)
    name=f"submission_H2_fixed_f{fold}.csv" if mode=="fold4" else f"submission_FULL_s{seed}.csv"
    sample.assign(label=test.argmax(1)).to_csv(out/name,index=False)
    stats["validation"]=validate_submission(out/name,sample,include_label_counts=False)
    dump_json(out/"metrics.json",stats)
    print(json.dumps(stats),flush=True)
