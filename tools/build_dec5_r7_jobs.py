"""Stage the private TTA benchmark and r7 student jobs."""
import argparse
import hashlib
import json
from pathlib import Path

from build_dec4_d1 import PREFLIGHT
from build_notebooks import cell, stage, write_notebook
from dec5_label_shift import ARTIFACTS, CV_ARM, RECOVERED, REFERENCE

ROOT = RECOVERED.parent
DATASETS = ["mohabahmedbahnassy/my-dataset", "mohabahmedbahnassy/an2dl-meta"]
CV_KERNEL = "youssefrabie22/an2dl-d1-augmentation-cv"
ROTATION = "an2dl-r7-rotation-audit"
CORRECTED_DATASET = "youssefrabie22/an2dl-r7c0-meta"
RUNS = {
    "an2dl-r7-cnxs-s01": ("convnext_small.fb_in22k_ft_in1k", [0, 1]),
    "an2dl-r7-cnxs-s23": ("convnext_small.fb_in22k_ft_in1k", [2, 3]),
    "an2dl-r7-effv2m": ("tf_efficientnetv2_m.in21k_ft_in1k", [0, 1]),
    "an2dl-r7-cnxs-dinov3": ("convnext_small.dinov3_lvd1689m", [0, 1]),
}
CORRECTED_RUNS = {
    "an2dl-r7c0-cnxs-s23": RUNS["an2dl-r7-cnxs-s23"],
    "an2dl-r7c0-effv2m": RUNS["an2dl-r7-effv2m"],
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def common(single=False):
    hashes = {"TRAIN_LIST_SHA256": digest(RECOVERED / "meta/train_list.csv"),
              "SAMPLE_SHA256": digest(ARTIFACTS / "sample_submission.csv")}
    preflight = PREFLIGHT
    if single:
        dual_check = ('assert torch.cuda.device_count() == 2\n'
                      'assert all("T4" in torch.cuda.get_device_name(i) for i in range(2))')
        assert dual_check in preflight
        preflight = preflight.replace(dual_check, 'assert torch.cuda.is_available()\nassert torch.cuda.get_device_properties(0).total_memory >= 15_000_000_000\nprint(torch.cuda.get_device_name(0), flush=True)')
    return "\n".join(f"{key} = {value!r}" for key, value in hashes.items()) + "\n" + preflight


def write_job(slug, cells, kernels=(), datasets=DATASETS):
    title = slug.replace("-", " ").title()
    destination = RECOVERED / "notebooks" / f"{slug}.ipynb"
    for entry in cells:
        if entry["cell_type"] == "code":
            source = "".join(entry["source"])
            if source.startswith("%%writefile"):
                source = source.split("\n", 1)[1]
            compile(source, str(destination), "exec")
    write_notebook(destination, [cell(f"# {title}", "markdown"), *cells])
    folder = RECOVERED / "staged-r7" / slug
    stage(folder, destination, slug, title, datasets, kernels=kernels)
    metadata_path = folder / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata.update(enable_internet=True, machine_shape="NvidiaTeslaT4")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")


def write_file(name):
    return cell(f"%%writefile {name}\n" + (ROOT / "tools" / name).read_text())


def rotation(single=False):
    checkpoint_hashes = [digest(CV_ARM / f"model_fold{fold}.pt") for fold in (0, 1)]
    launcher = f"CHECKPOINT_HASHES = {checkpoint_hashes!r}\nSINGLE_GPU = {single!r}\n" + common(single) + '''
from dec5_rotation_benchmark import summarize

root = Path("/kaggle/working")
processes = []
for fold, sha in enumerate(CHECKPOINT_HASHES):
    candidates = [p for p in Path("/kaggle/input").rglob(f"model_fold{fold}.pt")
                  if "d1-a-original-aug-cv01" in p.parts]
    assert len(candidates) == 1, candidates
    checkpoint, = candidates
    assert digest(checkpoint) == sha
    command = [sys.executable, "-u", "dec5_rotation_benchmark.py", str(fold), str(train_list),
               str(sample_file.parent / "train"), str(checkpoint), str(root)]
    if SINGLE_GPU:
        subprocess.run([*command, "--device", "0"], check=True)
    else:
        processes.append(subprocess.Popen(command))
if not SINGLE_GPU:
    assert [proc.wait() for proc in processes] == [0, 0]
report = summarize(root)
(root / "rotation_metrics.json").write_text(json.dumps(report, indent=2) + "\\n")
print(json.dumps(report), flush=True)
'''
    slug = ROTATION + "-single" if single else ROTATION
    write_job(slug, [write_file("dec5_inference.py"), write_file("dec5_rotation_benchmark.py"), cell(launcher)], [CV_KERNEL])


def students(count, single=False, corrected=False):
    base = RECOVERED / "an2dl-x-e13-cnxs320-full-pl5-s01/output/e13-cnxs320-full-pl5-s01/cfg.json"
    original = json.loads(base.read_text())
    train_text = (RECOVERED / "src/train.py").read_text()
    if count > 8:
        original_predict = "            acc = 0\n            for k, f in views:"
        new_predict = """            if tta > 8:
                from dec5_inference import views as expanded_views, imagenet_norm
                acc = 0
                for view in expanded_views(xb, tta):
                    with torch.autocast("cuda", dtype=torch.float16):
                        acc = acc + model(imagenet_norm(view)).float().softmax(1)
                out[s:s + len(xb)] = (acc / tta).cpu().numpy()
                continue
            acc = 0
            for k, f in views:"""
        assert train_text.count(original_predict) == 1
        train_text = train_text.replace(original_predict, new_predict)
    # Pinned input, matched original recipe, explicit failure on incomplete workers.
    assert train_text.count('log(f"worker exit codes {codes}")') == 1
    train_text = train_text.replace('log(f"worker exit codes {codes}")',
                                    'log(f"worker exit codes {codes}")\n    if any(codes):\n        raise RuntimeError(f"workers failed: {codes}")')
    pseudo = "pseudo_r7c0.npy" if corrected else "pseudo_r7.npy"
    pseudo_path = RECOVERED / "meta" / pseudo if corrected else REFERENCE / pseudo
    recipes = {"an2dl-r7-cnxs-s0-single": (RUNS["an2dl-r7-cnxs-s01"][0], [0])} if single else CORRECTED_RUNS if corrected else RUNS
    if corrected:
        assert count == 16 and not single and train_text.count("bs = 128") == 1
        train_text = train_text.replace("bs = 128", "bs = 32 if tta > 8 else 128")
    for slug, (backbone, slots) in recipes.items():
        cfg = dict(original, run_name=slug, backbone=backbone, folds=slots, tta=count,
                   pseudo_file=pseudo, save_weights=True)
        launcher = (f"RUN = {cfg!r}\nR7_SHA = {digest(REFERENCE / 'pseudo_r7.npy')!r}\n"
                    f"TEACHER_SHA = {digest(pseudo_path)!r}\n") + common(single) + '''
p = np.load(exact_input(RUN["pseudo_file"], TEACHER_SHA), allow_pickle=False)
plain_r7 = np.load(exact_input("pseudo_r7.npy", R7_SHA), allow_pickle=False)
assert p.shape == (len(sample), 10) and np.isfinite(p).all()
assert (p >= 0).all() and np.allclose(p.sum(1), 1, atol=1e-5)
print(f"{RUN['pseudo_file']}: {(p.max(1) >= RUN['pseudo_thresh']).sum()} eligible pseudo-labels", flush=True)
subprocess.run([sys.executable, "-u", "train_r7.py"], env=dict(os.environ, RUN_CFG=json.dumps(RUN)), check=True)
folder = Path("/kaggle/working") / RUN["run_name"]
agreement = {}
class0_share = {}
for slot in RUN["folds"]:
    assert (folder / f"model_fold{slot}.pt").stat().st_size > 0
    values = np.load(folder / f"test_fold{slot}.npy", allow_pickle=False)
    assert values.shape == p.shape and np.isfinite(values).all()
    assert (values >= 0).all() and np.allclose(values.sum(1), 1, atol=1e-5)
    agreement[RUN["seed"] + slot] = float((values.argmax(1) == plain_r7.argmax(1)).mean())
    class0_share[RUN["seed"] + slot] = float((values.argmax(1) == 0).mean())
sample[["id"]].to_csv(folder / "test_ids.csv", index=False)
(folder / "r7_agreement.json").write_text(json.dumps(agreement, indent=2))
(folder / "class0_share.json").write_text(json.dumps(class0_share, indent=2))
print(f"Full-data seed agreement with r7 {agreement}", flush=True)
'''
        datasets = [*DATASETS, CORRECTED_DATASET] if corrected else DATASETS
        write_job(slug, [write_file("dec5_inference.py"), cell("%%writefile train_r7.py\n" + train_text), cell(launcher)], datasets=datasets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tta", type=int, choices=[8, 16, 32])
    parser.add_argument("--single", action="store_true")
    parser.add_argument("--corrected", action="store_true")
    args = parser.parse_args()
    if args.tta:
        students(args.tta, single=args.single, corrected=args.corrected)
    else:
        rotation(single=args.single)
