"""Training and scoring workers embedded in the private final-phase notebooks."""


def final_phase_worker(cache, out, seed):
    global SPEC
    base = SPEC.copy()
    assert torch.cuda.device_count() == 1
    device = torch.device("cuda:0")
    assert "T4" in torch.cuda.get_device_name(device)
    rows = pd.read_csv(out / "train_rows.csv", dtype={"id": str})
    train_pixels = np.load(out / "train_pixels.npy", mmap_mode="r", allow_pickle=False)
    sample = pd.read_csv(cache / "sample.csv", dtype={"id": str})
    history = []
    for attempt in (1, 2):
        SPEC = dict(base, seed=seed + attempt - 1, lr=base["lr"] / attempt)
        seed_process(SPEC["seed"])
        model = stage_h_model(Path("/kaggle/input")).to(device, memory_format=torch.channels_last)
        train = stage_h_dataset(model, rows.id, SPEC["size"], images=train_pixels, labels=rows.label, augment=True)
        passed = investment_train(model, train, SPEC, out, attempt, history)
        del train
        if passed:
            break
        print(f"Collapse guard stopped seed {SPEC['seed']}, attempt {attempt}", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    metrics = dict(original_seed=seed, actual_seed=SPEC["seed"], attempt=attempt,
                   collapse=not passed, training_rows=len(rows),
                   epochs=sum(row["attempt"] == attempt for row in history))
    if not passed:
        dump_json(out / "metrics.json", metrics)
        return

    if PHASE != "full":
        held = pd.read_csv(cache / f"held_rows_{out.name}.csv", dtype={"id": str})
        validation = stage_h_dataset(model, held.id, SPEC["size"], labels=held.label,
                                     images=np.load(cache / f"held_pixels_{out.name}.npy", mmap_mode="r", allow_pickle=False))
        probs, labels, ids, _ = predict(model, make_loader(validation, 8, device, 2, SPEC["seed"]), device, DIHEDRAL8)
        assert ids == held.id.tolist() and np.array_equal(labels, held.label)
        metrics["validation"] = weighted_macro(labels, probs)
        held[[f"p{i}" for i in CLASSES]] = probs
        held.to_csv(out / "held_dihedral8.csv", index=False)
        dump_json(out / "metrics.json", metrics)
        print(f"Clean holdout weighted F1 {metrics['validation']['weighted_f1']:.5f}", flush=True)

    test = stage_h_dataset(model, sample.id, SPEC["size"],
                           images=np.load(cache / "test_pixels.npy", mmap_mode="r", allow_pickle=False))
    probabilities, _, ids, _ = predict(model, make_loader(test, 8, device, 2, SPEC["seed"]), device, DIHEDRAL8)
    assert ids == sample.id.tolist() and np.isfinite(probabilities).all()
    assert (probabilities >= 0).all() and np.allclose(probabilities.sum(1), 1, atol=1e-5)
    test_file = out / "test_dihedral8.npy"
    np.save(test_file, probabilities)
    sample[["id"]].to_csv(out / "test_ids.csv", index=False)
    submission = out / f"submission_{out.name}.csv"
    sample.assign(label=probabilities.argmax(1)).to_csv(submission, index=False)
    metrics.update(test_sha256=stage_h_digest(test_file),
                   submission=validate_submission(submission, sample, include_label_counts=False),
                   peak_gpu_mib=torch.cuda.max_memory_allocated() / 2**20)
    if PHASE == "full":
        reference = np.load(cache / "agreement_reference.npy", allow_pickle=False)
        agreement = float(np.mean(probabilities.argmax(1) == reference.argmax(1)))
        metrics.update(agreement=agreement, accepted=agreement >= .85)
    dump_json(out / "metrics.json", metrics)
    print(json.dumps(metrics), flush=True)
    (out / "train_pixels.npy").unlink()
