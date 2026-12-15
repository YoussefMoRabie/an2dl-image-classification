#!/usr/bin/env python3
"""Build artifacts/final/teammate/unpermute-all-youserabi3.ipynb and its concise instructions
for running D4 TTA un-permuted inference on the 4,804 RGB-permuted test images across all
4 teammate ViT-Large models on ONE Kaggle account (youserabi3)."""
import ast
import sys
from pathlib import Path
import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_unpermute_infer import INFER_SCRIPT, RUNNER_CELL  # noqa: E402

OUT_DIR = Path("artifacts/final/teammate")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_CELL = '''# === EDIT THESE SETTINGS ===
GPU_HOURS_AVAILABLE = 1.0       # Remaining Kaggle GPU quota (hours); hard guard = min(GPU_HOURS_AVAILABLE - 0.08, 11.5)
TTA_VIEWS = 4                   # D4 TTA (4 rotations); expected ~25-30 min total on T4 x2 for all 4 models

# Priority order: most valuable first (DINOv3-L -> EVA-02-L -> Haseeb DINOv2 22ep -> Belal DINOv2 11ep).
# Any notebook output not attached under /kaggle/input is automatically skipped.
MODELS = [
    {
        "key": "dinov3l_best_s42",
        "path_hints": ["an2dl-dinov3l-best-s42", "notebookef6a65ed45"],
        "ckpt": "model_ema_seed42.pt",
        "orig_npy": "test_seed42.npy",
        "backbone": "vit_large_patch16_dinov3.lvd1689m",
        "img_size": 384,
        "crop_fraction": 0.75,
        "set_img_size": True,
        "dynamic_img_size": False,
        "norm": "timm",
        "bs": 16,
        "est_min": 6.2,
    },
    {
        "key": "eva02l_best_s42",
        "path_hints": ["an2dl-eva02l-best-s42", "notebook7c1939e7e8"],
        "ckpt": "model_ema_seed42.pt",
        "orig_npy": "test_seed42.npy",
        "backbone": "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",
        "img_size": 336,
        "crop_fraction": 0.75,
        "set_img_size": True,
        "dynamic_img_size": False,
        "norm": "timm",
        "bs": 16,
        "est_min": 7.2,
    },
    {
        "key": "dinov2l_best_s43",
        "path_hints": ["an2dl-dinov2l-best-s43", "an2dl-youssef"],
        "ckpt": "model_ema_seed43.pt",
        "orig_npy": "test_seed43.npy",
        "backbone": "vit_large_patch14_reg4_dinov2.lvd142m",
        "img_size": 336,
        "crop_fraction": 0.75,
        "dynamic_img_size": True,
        "norm": "timm",
        "bs": 16,
        "est_min": 5.4,
    },
    {
        "key": "dinov2l_belal_s43",
        "path_hints": ["an2dl-dinov2l-s43", "yo-final"],
        "exclude_hints": ["best", "an2dl-youssef"],
        "ckpt": "model_ema_seed43.pt",
        "orig_npy": "test_seed43.npy",
        "backbone": "vit_large_patch14_reg4_dinov2.lvd142m",
        "img_size": 336,
        "crop_fraction": 0.75,
        "dynamic_img_size": True,
        "norm": "timm",
        "bs": 16,
        "est_min": 5.6,
    },
]

assert GPU_HOURS_AVAILABLE > 0.1 and TTA_VIEWS in (4, 8)
HARD_GUARD_HOURS = min(max(0.05, float(GPU_HOURS_AVAILABLE) - 0.08), 11.5)
print(f"Configured GPU_HOURS_AVAILABLE={GPU_HOURS_AVAILABLE:.2f} h -> hard wall-time guard={HARD_GUARD_HOURS:.2f} h | TTA_VIEWS={TTA_VIEWS}")
'''

PREFLIGHT_CELL = '''from pathlib import Path
import pandas as pd
import timm
import torch

errors = []
n_gpu = torch.cuda.device_count()
if n_gpu < 1:
    errors.append("Need at least 1 GPU (select Settings -> Accelerator -> GPU T4 x2).")
else:
    names = [torch.cuda.get_device_name(i) for i in range(n_gpu)]
    print(f"[OK] GPUs ({n_gpu}): {names} | timm={timm.__version__}")

def find_one(filename):
    hits = sorted(Path("/kaggle/input").rglob(filename))
    return hits[0] if hits else None

perm_csv = find_one("rgb_perm_flagged.csv")
sample_csv = find_one("sample_submission.csv")
if perm_csv is None:
    errors.append("Missing rgb_perm_flagged.csv under /kaggle/input. Fix: Add Input -> youssefrabie22/an2dl-teacher-ab25 (latest v2).")
else:
    perm_df = pd.read_csv(perm_csv, dtype={"id": str, "restore_perm": str})
    print(f"[OK] Found rgb_perm_flagged.csv: {perm_csv} ({len(perm_df)} flagged test rows)")

if sample_csv is None:
    errors.append("Missing sample_submission.csv under /kaggle/input. Fix: Add Input -> mohabahmedbahnassy/my-dataset.")
else:
    sample_df = pd.read_csv(sample_csv, dtype={"id": str})
    test_dir = sample_csv.parent / "test"
    if not (test_dir / f"{sample_df['id'].iloc[0]}.png").is_file():
        errors.append(f"Missing test PNGs under {test_dir}.")
    else:
        print(f"[OK] Found test PNG folder: {test_dir} ({len(sample_df)} total test rows)")

# Scan /kaggle/input for all attached checkpoints in MODELS (auto-skip any not attached)
all_pts = sorted(Path("/kaggle/input").rglob("*.pt"))
RESOLVED = []
for spec in MODELS:
    matches = []
    for p in all_pts:
        if p.name != spec["ckpt"]:
            continue
        ps = str(p).lower()
        if any(h.lower() in ps for h in spec["path_hints"]):
            if any(ex.lower() in ps for ex in spec.get("exclude_hints", [])):
                continue
            matches.append(p)
    if matches:
        ckpt_p = matches[0]
        orig_p = ckpt_p.parent / spec["orig_npy"]
        if not orig_p.is_file():
            alt_p = ckpt_p.parent.parent / spec["orig_npy"]
            if alt_p.is_file():
                orig_p = alt_p
        entry = dict(spec, ckpt_path=str(ckpt_p), orig_npy_path=str(orig_p) if orig_p.is_file() else None)
        RESOLVED.append(entry)
        print(f"  [FOUND] {spec['key']:18s} -> {ckpt_p} (orig_npy={'YES' if entry['orig_npy_path'] else 'NO'})")
    else:
        print(f"  [SKIP ] {spec['key']:18s} (not attached)")

if not RESOLVED:
    errors.append(
        "No matching teammate checkpoints (.pt) found under /kaggle/input! "
        "Attach at least one of: youserabi3/notebookef6a65ed45, youserabi3/notebook7c1939e7e8, "
        "haseeb1ali/an2dl-youssef, belalhamoudasobh/yo-final."
    )

if errors:
    raise RuntimeError("PREFLIGHT FAILED:\\n" + "\\n".join(f"  - {e}" for e in errors))

scale_tta = TTA_VIEWS / 4.0
est_total_min = 1.5 + sum(m["est_min"] * scale_tta for m in RESOLVED) * (2.0 / max(1, n_gpu))
print(f"\\n[OK] Preflight passed: {len(RESOLVED)}/4 teammate checkpoints ready | est total ~{est_total_min:.1f} min ({est_total_min/60:.2f} h) | hard guard {HARD_GUARD_HOURS:.2f} h")
'''


def test_path_matching():
    """Verify exact 1-to-1 matching with zero collisions under both Kaggle input mount layouts."""
    ns = {}
    exec(CONFIG_CELL, ns)
    models = ns["MODELS"]
    for layout_name, mock_paths in [
        ("classic_mount", [
            Path("/kaggle/input/notebookef6a65ed45/an2dl-dinov3l-best-s42/model_ema_seed42.pt"),
            Path("/kaggle/input/notebook7c1939e7e8/an2dl-eva02l-best-s42/model_ema_seed42.pt"),
            Path("/kaggle/input/an2dl-youssef/an2dl-dinov2l-best-s43/model_ema_seed43.pt"),
            Path("/kaggle/input/yo-final/an2dl-dinov2l-s43/model_ema_seed43.pt"),
        ]),
        ("notebooks_mount", [
            Path("/kaggle/input/notebooks/youserabi3/notebookef6a65ed45/an2dl-dinov3l-best-s42/model_ema_seed42.pt"),
            Path("/kaggle/input/notebooks/youserabi3/notebook7c1939e7e8/an2dl-eva02l-best-s42/model_ema_seed42.pt"),
            Path("/kaggle/input/notebooks/haseeb1ali/an2dl-youssef/an2dl-dinov2l-best-s43/model_ema_seed43.pt"),
            Path("/kaggle/input/notebooks/belalhamoudasobh/yo-final/an2dl-dinov2l-s43/model_ema_seed43.pt"),
        ]),
    ]:
        matched_paths = []
        for spec, expected in zip(models, mock_paths):
            hits = [
                p for p in mock_paths
                if p.name == spec["ckpt"]
                and any(h.lower() in str(p).lower() for h in spec["path_hints"])
                and not any(ex.lower() in str(p).lower() for ex in spec.get("exclude_hints", []))
            ]
            assert len(hits) == 1 and hits[0] == expected, f"{layout_name} mismatch for {spec['key']}: {hits}"
            matched_paths.append(hits[0])
        assert len(set(matched_paths)) == 4
        print(f"[MATCH OK] {layout_name}: 4/4 unique exact matches in priority order")


def main():
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python"}
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# AN2DL — Un-Permuted RGB Inference for All 4 Teammate ViT-Large Models (`youserabi3`)\n\n"
            "- **Goal:** Re-score ONLY the `4,804` RGB-permuted test images (`rgb_perm_flagged.csv`) after applying each image's inverse channel permutation `restore_perm`, using all **4 teammate ViT-Large EMA checkpoints** with each model's exact training preprocessing and **D4 TTA** on **2× T4**.\n"
            "- **Priority order (most valuable first):**\n"
            "  1. `dinov3l_best_s42` (`youserabi3/notebookef6a65ed45` — DINOv3-Large, crop75 → 384 px)\n"
            "  2. `eva02l_best_s42` (`youserabi3/notebook7c1939e7e8` — EVA-02-Large, crop75 → 336 px)\n"
            "  3. `dinov2l_best_s43` (`haseeb1ali/an2dl-youssef` — DINOv2-Large 22 ep, crop75 → 336 px)\n"
            "  4. `dinov2l_belal_s43` (`belalhamoudasobh/yo-final` — DINOv2-Large 11 ep, crop75 → 336 px)\n"
            "- **Safety & Offline:** **No Internet required** (`pretrained=False`); auto-skips any input not attached; runs a 32-image clean-row sanity check per model against original predictions; saves each `unperm_<key>.npy` immediately; enforces a synchronized hard wall-time guard (`GPU_HOURS_AVAILABLE - 0.08 h`). Expected total: **~25–30 min**."
        ),
        nbf.v4.new_markdown_cell("### Step 1 — Configure GPU Budget, TTA Views & 4-Model Registry\nDefault `GPU_HOURS_AVAILABLE = 1.0` h (runs all 4 models in ~25–30 min on T4×2)."),
        nbf.v4.new_code_cell(CONFIG_CELL),
        nbf.v4.new_markdown_cell("### Step 2 — Preflight Check (GPUs, `rgb_perm_flagged.csv`, PNGs & Attached Checkpoints)\nFinds `rgb_perm_flagged.csv` and `test/*.png` via glob and resolves each attached `.pt` checkpoint under `/kaggle/input` (auto-skipping any missing notebook)."),
        nbf.v4.new_code_cell(PREFLIGHT_CELL),
        nbf.v4.new_markdown_cell("### Step 3 — Write Multi-GPU Un-Permuted Inference Engine (`infer_unpermute.py`)\nDecodes only the 4,804 flagged images + 32 clean sanity images, runs each attached checkpoint with exact training preprocessing + D4 TTA, saves `unperm_<key>.npy` immediately, and stops cleanly before the wall-time guard."),
        nbf.v4.new_code_cell("%%writefile infer_unpermute.py\n" + INFER_SCRIPT),
        nbf.v4.new_markdown_cell("### Step 4 — Launch Parallel Inference Across All Attached Teammate Checkpoints"),
        nbf.v4.new_code_cell(RUNNER_CELL),
    ]
    out_path = OUT_DIR / "unpermute-all-youserabi3.ipynb"
    nbf.write(nb, out_path)

    nb_chk = nbf.read(out_path, as_version=4)
    code_cells = 0
    for idx, cell in enumerate(nb_chk.cells):
        if cell.cell_type != "code":
            continue
        code_cells += 1
        lines = cell.source.splitlines()
        src = "\n".join(lines[1:]) if lines and lines[0].startswith("%%writefile ") else cell.source
        compile(src, f"{out_path.name}#cell{idx}", "exec")
        ast.parse(src)
    print(f"[SYNTAX OK] {out_path} ({len(nb_chk.cells)} cells, {code_cells} code cells compiled & parsed cleanly)")
    test_path_matching()


if __name__ == "__main__":
    main()
