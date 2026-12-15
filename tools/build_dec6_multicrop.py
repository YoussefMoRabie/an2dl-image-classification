"""Stage the conditionally authorized inference-only Kaggle commit."""
from build_dec5_r7_jobs import common, write_file, write_job
from build_notebooks import cell

SLUG = "an2dl-r8-full-plus-crop-inference"


def passes_gate(cpu):
    if not cpu:
        return False
    values = cpu["scores"]
    gain = values["100+75"]["weighted_f1"] - max(values[name]["weighted_f1"] for name in ("100%", "75%"))
    return gain >= .003


def build(sources):
    launcher = f"SOURCES={sources!r}\n" + common() + '''
from concurrent.futures import ThreadPoolExecutor
from PIL import Image

cache = Path("/kaggle/multicrop_cache")
cache.mkdir(exist_ok=True)
out = Path("/kaggle/working/multicrop")
out.mkdir(exist_ok=True)
for slug, slots in SOURCES.items():
    matches = [p.parent for p in Path("/kaggle/input").rglob("cfg.json")
               if p.parent.name == slug]
    assert len(matches) == 1, (slug, matches)
    cfg = json.loads((matches[0] / "cfg.json").read_text())
    assert cfg["tta"] == 16 and cfg["crop_fraction"] == .75 and cfg["folds"] == slots
    ids = pd.read_csv(matches[0] / "test_ids.csv", dtype={"id": str})
    pd.testing.assert_series_equal(ids.id, sample.id)

def load_image(ident):
    with Image.open(sample_file.parent / "test" / f"{ident}.png") as image:
        return np.asarray(image.convert("RGB"))

images = np.lib.format.open_memmap(cache / "test.npy", mode="w+", dtype=np.uint8,
                                  shape=(len(sample), 256, 256, 3))
# Bound in-memory decoded data while reading the private images.
with ThreadPoolExecutor(max_workers=8) as pool:
    for start in range(0, len(sample), 128):
        chunk = list(pool.map(load_image, sample.id.iloc[start:start+128]))
        images[start:start+len(chunk)] = chunk
del images

jobs = []
for slug, slots in SOURCES.items():
    folder, = (p.parent for p in Path("/kaggle/input").rglob("cfg.json") if p.parent.name == slug)
    jobs.extend(dict(slug=slug, slot=slot, source=str(folder)) for slot in slots)
params = cache / "plan.json"
params.write_text(json.dumps({"jobs": jobs}))
processes = [subprocess.Popen([sys.executable, "-u", "dec6_multicrop_worker.py", str(k), str(params)]) for k in (0,1)]
assert [process.wait() for process in processes] == [0,0]
for item in jobs:
    predictions = np.load(out / item["slug"] / f"test_fold{item['slot']}.npy", allow_pickle=False)
    assert predictions.shape == (len(sample), 10) and np.isfinite(predictions).all()
    assert np.allclose(predictions.sum(1), 1, atol=1e-5)
sample[["id"]].to_csv(out / "test_ids.csv", index=False)
(out / "multicrop_manifest.json").write_text(json.dumps(SOURCES))
'''
    write_job(SLUG, [write_file("dec5_inference.py"), write_file("dec6_multicrop_worker.py"), cell(launcher)],
              [f"youssefrabie22/{slug}" for slug in sources])
