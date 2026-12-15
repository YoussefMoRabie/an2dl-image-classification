"""Stage the frozen, fold-specific prototype embedding extractor."""
from pathlib import Path
from build_notebooks import ROOT, OWNER, DATASET, cell, common_cells, stage, write_notebook

BODY = '''
inputs = Path("/kaggle/input")
output = Path("/kaggle/working/prototype_features")
output.mkdir(parents=True, exist_ok=True)
assert torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(0)
device = torch.device("cuda")
seed_process(2627)
root = find_data_root(inputs)
rows, sample = read_metadata(root, include_test=True)
plan_path = next(p for p in inputs.rglob("fold_plan.csv")
                 if hashlib.sha256(p.read_bytes()).hexdigest() == "5aca09b9aa3fa54576c9073095751580f059a08e8139a8d7fd3e121bfea693be")
plan = pd.read_csv(plan_path)
pixels, hashes = load_training_images(root,rows)
pd.testing.assert_frame_equal(rows.assign(group=hashes), plan[["id","label","group"]])
test_pixels = load_images(root/"test",sample.id,threads=12)
assert len(rows)==4328 and len(sample)==14736
plan.to_csv(output/"fold_plan.csv",index=False)
sample[["id"]].to_csv(output/"test_ids.csv",index=False)

@torch.inference_mode()
def feature_views(model, frame, images, cfg):
    data = GalaxyDataset(frame.id,cfg.image_size,images=images,crop_size=cfg.crop_size)
    loader = make_loader(data,64,device,4,2627)
    records, keys = [], []
    for x, _, ids in loader:
        x = image_batch(x,device)
        total = 0
        for turns, flip in DIHEDRAL8:
            view = x.rot90(turns,(2,3)) if turns else x
            if flip:
                view = view.flip((3,))
            with amp(device):
                pooled = model.avgpool(model.features(
                    view.contiguous(memory_format=torch.channels_last))).flatten(1)
            total = total + nn.functional.normalize(pooled.float(),dim=1)
        records.append(nn.functional.normalize(total / len(DIHEDRAL8),dim=1).cpu().numpy())
        keys.extend(ids)
    assert keys == frame.id.tolist()
    result = np.concatenate(records)
    assert np.isfinite(result).all() and np.allclose(np.linalg.norm(result,axis=1),1,atol=1e-5)
    return result

for fold in range(5):
    start = time.monotonic()
    marker = next(p for p in inputs.rglob("completed.json") if "an2dl-cv-e03-baseline" in p.parts
                  and p.parent.name == f"fold{fold}")
    record = json.loads(marker.read_text())
    assert record["fold"] == fold
    assert record["plan_sha256"] == "5aca09b9aa3fa54576c9073095751580f059a08e8139a8d7fd3e121bfea693be"
    fit, held = grouped_split(rows.label.to_numpy(), hashes, fold=fold)
    assert np.array_equal(held,np.flatnonzero(plan.fold.eq(fold)))
    assert np.array_equal(fit,np.flatnonzero(plan.fold.ne(fold)))
    checkpoint = marker.parent/"best.pt"
    with checkpoint.open("rb") as fp:
        digest = hashlib.file_digest(fp,"sha256").hexdigest()
    assert digest == CHECKPOINTS[fold]
    model,cfg = load_checkpoint(checkpoint,device)
    assert cfg == BENCHMARK[2] == Config(**record["config"])
    model.eval()
    training = feature_views(model,rows,pixels,cfg)
    testing = feature_views(model,sample,test_pixels,cfg)
    base = pd.read_csv(marker.parent/"oof_dihedral8.csv")
    pd.testing.assert_frame_equal(base[["id","label","fold"]],plan.iloc[held][["id","label","fold"]].reset_index(drop=True))
    oof = base[[f"p{i}" for i in CLASSES]].to_numpy()
    test = np.load(marker.parent/"test_dihedral8.npy",allow_pickle=False)
    for values in (oof,test):
        assert np.isfinite(values).all() and np.allclose(values.sum(1),1,atol=1e-5)
    np.savez(output/f"fold{fold}.npz",features=training,test_features=testing,held=held,
             model_oof=oof,model_test=test)
    dump_json(output/f"fold{fold}.json",{"fold":fold,"checkpoint_sha256":digest,"seconds":time.monotonic()-start})
    print(f"Exported prototype inputs for fold {fold}",flush=True)
    del model, training, testing
    torch.cuda.empty_cache()
'''

if __name__ == "__main__":
    import hashlib
    checkpoints = []
    for fold in range(5):
        path = ROOT/"artifacts/cv-study/e03-baseline/cv"/f"fold{fold}"/"best.pt"
        with path.open("rb") as fp:
            checkpoints.append(hashlib.file_digest(fp,"sha256").hexdigest())
    slug="an2dl-cv-s-features"
    notebook=ROOT/"notebooks/S_prototype_features.ipynb"
    write_notebook(notebook,[cell("# S prototype features","markdown"),*common_cells(),
                             cell(f"CHECKPOINTS={checkpoints!r}\n"+BODY)])
    stage(Path("/tmp")/slug, notebook, slug, "AN2DL CV S Features",[DATASET],
          [f"{OWNER}/an2dl-cv-e03-baseline",f"{OWNER}/an2dl-recipe-e03-f1"])
