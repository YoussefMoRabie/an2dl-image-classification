"""Generate private crop student jobs from the matched E13 training source."""
import argparse
import json

from build_dec5_r7_jobs import common, write_file, write_job
from build_notebooks import cell
from dec5_label_shift import ARTIFACTS, RECOVERED

JOBS = {
    "an2dl-r8-effv2m-crop": ("tf_efficientnetv2_m.in21k_ft_in1k", False, [0, 1]),
    "an2dl-r8-cnxs-crop-balanced": ("convnext_small.fb_in22k_ft_in1k", True, [0, 1]),
    "an2dl-r8-effv2m-crop-s23": ("tf_efficientnetv2_m.in21k_ft_in1k", False, [2, 3]),
}
CROP_HELPER = '''
def center_crop(images, fraction):
    if fraction == 1:
        return images
    side = images.shape[-1]
    crop = 2 * round(side * fraction / 2)
    start = (side - crop) // 2
    return images[..., start:start+crop, start:start+crop]
'''


def build(slug, crop):
    info = json.loads((ARTIFACTS / "crop_teacher.json").read_text())
    e13 = RECOVERED / "an2dl-x-e13-cnxs320-full-pl5-s01/output/e13-cnxs320-full-pl5-s01/cfg.json"
    cfg = json.loads(e13.read_text())
    backbone, oversample, slots = JOBS[slug]
    cfg.update(run_name=slug, backbone=backbone, folds=slots, tta=16, save_weights=True,
               pseudo_file="/kaggle/working/pseudo_best_c0x2.npy", crop_fraction=crop,
               oversample_labels=[0, 4] if oversample else [], fullframe_test=False)
    train = (RECOVERED / "src/train.py").read_text()
    changes = [
        ('CACHE = Path(', CROP_HELPER + '\nCACHE = Path('),
        ('pp = np.load(find_root(cfg["pseudo_file"]) / cfg["pseudo_file"])',
         'pp = np.load(cfg["pseudo_file"], allow_pickle=False)'),
        ('bs = 128', 'bs = 32'),
        ('            acc = 0\n            for k, f in views:',
         '''            from dec5_inference import views as expanded_views, imagenet_norm
            fractions = (cfg["crop_fraction"], 1.) if cfg["fullframe_test"] else (cfg["crop_fraction"],)
            acc = 0
            for fraction in fractions:
                for view in expanded_views(center_crop(xb, fraction), tta):
                    with torch.autocast("cuda", dtype=torch.float16):
                        acc = acc + model(imagenet_norm(view)).float().softmax(1)
            out[s:s + len(xb)] = (acc / (tta * len(fractions))).cpu().numpy()
            continue
            for k, f in views:'''),
        ('        log(f"[gpu{gpu}] fold {fold}: train {len(tr_idx)} val {len(va_idx)}")',
         '''        extra = tr_idx[np.isin(y_tr[tr_idx], cfg["oversample_labels"])]
        tr_idx = np.concatenate([tr_idx, extra])
        log(f"[gpu{gpu}] fold {fold}: train {len(tr_idx)} including {len(extra)} oversampled labels; val {len(va_idx)}")'''),
        ('                x = gpu_augment(x, cfg, torch, F)', '                x = gpu_augment(center_crop(x, cfg["crop_fraction"]), cfg, torch, F)'),
        ('    log(f"worker exit codes {codes}")', '    log(f"worker exit codes {codes}")\n    if any(codes):\n        raise RuntimeError(f"workers failed: {codes}")'),
    ]
    for before, after in changes:
        assert train.count(before) == 1, before
        train = train.replace(before, after)
    dead_begin = train.index('            continue\n            for k, f in views:')
    dead_end = train.index('        return out\n', dead_begin)
    train = train[:dead_begin] + train[dead_end:]
    train = train.replace('        views = [(k, f) for f in (False, True) for k in range(4)][:tta]\n','')
    launcher = (f"RUN = {cfg!r}\nTEACHER_FILE = 'pseudo_r{info['round']}.npy'\n"
                f"TEACHER_SHA = {info['sha256']!r}\n") + common() + '''
raw = np.load(exact_input(TEACHER_FILE, TEACHER_SHA), allow_pickle=False)
assert raw.shape == (len(sample), 10) and np.isfinite(raw).all()
assert (raw >= 0).all() and np.allclose(raw.sum(1), 1, atol=1e-5)
teacher = np.sqrt(raw.astype(np.float64))
teacher /= teacher.sum(1, keepdims=True)
adjusted = teacher * np.r_[2., np.ones(9)]
adjusted /= adjusted.sum(1, keepdims=True)
pseudo = adjusted ** 2
pseudo /= pseudo.sum(1, keepdims=True)
np.save(RUN["pseudo_file"], pseudo.astype(np.float32))
print(f"{TEACHER_FILE} class-0 corrected: {(pseudo.max(1) >= .7).sum()} eligible rows", flush=True)
subprocess.run([sys.executable, "-u", "train_crop.py"], env=dict(os.environ, RUN_CFG=json.dumps(RUN)), check=True)
folder = Path("/kaggle/working") / RUN["run_name"]
summary = {}
parts = []
for slot in RUN["folds"]:
    assert (folder / f"model_fold{slot}.pt").stat().st_size > 0
    values = np.load(folder / f"test_fold{slot}.npy", allow_pickle=False)
    assert values.shape == teacher.shape and np.isfinite(values).all()
    assert (values >= 0).all() and np.allclose(values.sum(1), 1, atol=1e-5)
    parts.append(values)
    summary[RUN["seed"] + slot] = {"agreement": float((values.argmax(1) == teacher.argmax(1)).mean()),
                                  "class0_share": float((values.argmax(1) == 0).mean())}
mean = np.mean(parts, axis=0, dtype=np.float64)
summary["mean"] = {"agreement": float((mean.argmax(1) == teacher.argmax(1)).mean()),
                   "class0_share": float((mean.argmax(1) == 0).mean())}
sample[["id"]].to_csv(folder / "test_ids.csv", index=False)
(folder / "crop_metrics.json").write_text(json.dumps(summary, indent=2))
print(summary, flush=True)
'''
    write_job(slug, [write_file("dec5_inference.py"), cell("%%writefile train_crop.py\n" + train), cell(launcher)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slug", choices=JOBS)
    parser.add_argument("--crop", type=float, default=.75, choices=(.75,.85,.9))
    args = parser.parse_args()
    build(args.slug, args.crop)
