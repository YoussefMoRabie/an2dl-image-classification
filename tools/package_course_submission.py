#!/usr/bin/env python3
"""Build the complete professor-ready course submission package:
  1. Adds executed local CV/OOF notebooks (00a E1, 00b E2, 00c D1-A/B aug CV, plus 00d executed locally).
  2. Injects concise inline # comments (functions, key variables, main steps) into EVERY code cell
     across all notebooks while mathematically proving ZERO logic/parameter/output changes via
     `ast.dump(ast.parse(before)) == ast.dump(ast.parse(after))` + exact output/execution_count equality.
  3. Updates and executes 99_final_blend.ipynb with a top Local CV/OOF summary table and rich inline comments,
     verifying byte-for-byte SHA-256 identity of both selected submissions.
  4. Includes the 2 selected submission CSVs (`final_nor89_8d_g4.csv` 0.8858 and `final_per_run.csv` 0.8852).
  5. Writes README.md mapping each report section to the exact notebook(s) that show it.
  6. Rebuilds artifacts/final/submission_notebooks.zip (no .git, no .DS_Store, no weights, no tokens).
"""
import ast
import hashlib
import json
import shutil
import zipfile
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(".").resolve()
PKG_DIR = ROOT / "artifacts/final/submission_notebooks"
SUB_DIR = PKG_DIR / "submissions"
ZIP_PATH = ROOT / "artifacts/final/submission_notebooks.zip"

CV_NOTEBOOKS = [
    (
        "00a_e1_cnxs_5fold_oof.ipynb",
        "an2dl-dec4/an2dl-x-e1-cnxs/output/__notebook__.ipynb",
        "# 00a — Supervised 5-Fold Source-Grouped OOF Baseline: ConvNeXt-Small (`an2dl-x-e1-cnxs`)\n\n"
        "- **Role:** Leak-free 5-fold supervised baseline (zero pseudo-labels) trained on the cleaned 3,995-row manifest (`3,038` unique source groups).\n"
        "- **Local OOF Validation:** **`0.85028`** weighted F1 on all 3,995 OOF rows / **`0.84607`** on the 2,998 clean `is_eval` OOF rows (class-0 F1 `0.4605`).",
    ),
    (
        "00b_e2_effv2s_5fold_oof.ipynb",
        "an2dl-dec4/an2dl-x-e2-effv2s/output/__notebook__.ipynb",
        "# 00b — Supervised 5-Fold Source-Grouped OOF Baseline: EfficientNetV2-Small (`an2dl-x-e2-effv2s`)\n\n"
        "- **Role:** Second orthogonal CNN family on the exact same 5 source-grouped folds (zero pseudo-labels).\n"
        "- **Local OOF Validation:** **`0.84357`** weighted F1 on all 3,995 OOF rows / **`0.84530`** on the 2,998 clean `is_eval` OOF rows (class-0 F1 `0.4769`; `E1 + E2` 50/50 OOF = **`0.85168`** clean / **`0.85367`** all).",
    ),
    (
        "00c_d1_augmentation_cv.ipynb",
        "an2dl-dec4/out/d1-dec5/an2dl-d1-augmentation-cv/v1/__notebook__.ipynb",
        "# 00c — Leak-Free 2-Fold Augmentation Ablation CV (`an2dl-d1-augmentation-cv`: D1-A vs D1-B)\n\n"
        "- **Role:** Controlled 2-fold CV ablation (folds 0 & 1, `n = 1,199` clean `is_eval` OOF rows, zero pseudo-labels) comparing original photometric+rotation augmentation (`D1-A`) vs proposed extended augmentation (`D1-B`).\n"
        "- **Local OOF Validation:** `D1-A` pooled wF1 = **`0.83968`** (fold 0 `0.86415`, fold 1 `0.81554`, c0 F1 `0.4587`) vs `D1-B` pooled wF1 = **`0.83915`** (`-0.00052`, tie; `D1-A` kept and its held-out checkpoints reused for the Part A RGB-permutation & G4 OOF benchmarks in `00d`).",
    ),
]

# Concise domain-specific comments for recurring function names across training/inference notebooks
FUNC_COMMENTS = {
    "log": "Timestamped logger flushing immediately for live Kaggle run monitoring",
    "set_seed": "Fix Python, NumPy, and PyTorch random seeds for reproducible runs",
    "center_crop": "Apply central spatial crop (e.g. 75% = 192x192) to focus on galaxy morphology",
    "gpu_augment": "Apply GPU-side geometric (D8/rotation/affine) and photometric (color/blur/pedestal/noise) augmentations",
    "apply_mix": "Apply Mixup or CutMix regularization to soft labels and sample weights",
    "mixup_cutmix": "Apply Mixup or CutMix regularization to images and soft target distributions",
    "build_model": "Instantiate timm vision backbone with exact training resolution and drop-path settings",
    "build_optimizer": "Build AdamW optimizer with layer-wise LR decay (LLRD), higher head LR, and no weight decay on norms/biases",
    "ModelEMA": "Exponential Moving Average (EMA) model wrapper for smoother generalization",
    "EMA": "Exponential Moving Average (EMA) model wrapper for smoother generalization",
    "find_one": "Locate required competition/teacher file via glob under /kaggle/input",
    "find_root": "Locate input dataset root directory containing the requested file",
    "exact_input": "Locate input file and verify exact SHA-256 digest before use",
    "decode_unperm": "Decode flagged test PNGs in parallel and apply inverse RGB channel permutations",
    "decode_batch": "Decode target test PNGs in parallel, applying inverse RGB perm and optional inverse-gamma",
    "inverse_gamma_u8": "Restore gamma-brightened images via x^(log(target_bg)/log(bg_med)) when bg_med > target_bg",
    "run_phase": "Execute multi-GPU D4/D8 TTA inference phase with 32-row clean sanity check and hard wall-time guard",
    "prep_norm": "Resize images to model input resolution (bicubic) and normalize with model mean/std",
    "predict_subset": "Run batched multi-view dihedral TTA inference under FP16 autocast",
    "predict_tta": "Run multi-view dihedral TTA inference and return averaged class probabilities",
    "tta_predict": "Run multi-view dihedral TTA inference and return averaged class probabilities",
    "views": "Generate dihedral D4/D8/16-view geometric TTA transforms",
    "imagenet_norm": "Resize to 320px and apply standard ImageNet RGB normalization",
    "load_images": "Decode competition PNG images into memory-mapped uint8 arrays for fast epoch iteration",
    "train_one_epoch": "Run one training epoch with cosine LR, AMP FP16, gradient accumulation, and EMA updates",
    "train_fold": "Train a single fold/seed worker on its assigned GPU, save EMA checkpoint, and run TTA",
    "main": "Main orchestration entrypoint: data setup, training/inference loop, validation, and output saving",
}


def describe_node(node: ast.AST, line_text: str) -> str | None:
    """Return a concise, accurate explanatory comment for a top-level AST node (function/class/key step)."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        if node.name in FUNC_COMMENTS:
            return FUNC_COMMENTS[node.name]
        args = [a.arg for a in node.args.args if a.arg != "self"]
        arg_s = f"({', '.join(args[:4])})" if args else "()"
        return f"Helper function `{node.name}{arg_s}`"
    if isinstance(node, ast.ClassDef):
        if node.name in FUNC_COMMENTS:
            return FUNC_COMMENTS[node.name]
        return f"Class `{node.name}` definition"
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        var = node.targets[0].id
        var_hints = {
            "RUN": "Run hyperparameter and input/output path configuration dictionary",
            "CFG": "Training/inference hyperparameter configuration dictionary",
            "MODELS": "Ordered checkpoint registry specifying exact per-model preprocessing (resolution, crop, norm)",
            "INFER_CFG": "Serialized configuration payload passed to the multi-GPU distributed inference worker",
            "GPU_HOURS_AVAILABLE": "User-editable GPU quota budget used to derive safe wall-time guards",
            "HARD_GUARD_HOURS": "Hard wall-time stop threshold (hours) preserving all completed outputs",
            "TTA_VIEWS": "Number of dihedral Test-Time Augmentation views (4 = D4 rotations, 8 = full D8)",
            "RESOLVED": "List of attached model checkpoints discovered under /kaggle/input",
            "TEACHER_FILE": "Soft pseudo-label teacher file and expected SHA-256 verification digest",
            "IMAGENET_MEAN": "Standard ImageNet RGB channel normalization constants",
        }
        if var in var_hints:
            return var_hints[var]
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        src_l = line_text.strip()
        if "subprocess.run(" in src_l:
            return "Launch standalone training/inference script with configured environment"
    return None


def add_inline_comments(source: str) -> str:
    """Insert concise # comments into a code cell while guaranteeing identical AST."""
    lines = source.splitlines(keepends=True)
    if not lines:
        return source

    magic_prefix = ""
    body_lines = lines
    if lines[0].startswith("%%"):
        magic_prefix = lines[0]
        body_lines = lines[1:]

    body = "".join(body_lines)
    if not body.strip():
        return source

    try:
        tree_orig = ast.parse(body)
    except SyntaxError:
        # Leave non-Python magic/shell cells untouched
        return source

    # Collect (1-based line_no, indent, comment_text) insertions for top-level defs/classes/key vars + cell banner
    insertions: dict[int, tuple[str, str]] = {}

    # Check if cell already starts with a comment on its first non-blank line
    first_code_ln = None
    for idx, ln in enumerate(body_lines, start=1):
        st = ln.strip()
        if not st:
            continue
        if not st.startswith("#"):
            first_code_ln = idx
        break

    # Annotate top-level statements (functions, classes, key configs, subprocess launches)
    for node in tree_orig.body:
        ln_no = node.lineno
        if ln_no <= 0 or ln_no > len(body_lines):
            continue
        # Skip if preceding non-blank line is already a # comment or decorator
        prev_ln = ln_no - 1
        already_commented = False
        while prev_ln >= 1 and body_lines[prev_ln - 1].strip() == "":
            prev_ln -= 1
        if prev_ln >= 1 and body_lines[prev_ln - 1].lstrip().startswith("#"):
            already_commented = True
        if already_commented:
            continue

        # Handle decorators: insert comment above first decorator if present
        target_ln = ln_no
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.decorator_list:
            target_ln = min(d.lineno for d in node.decorator_list)
            p2 = target_ln - 1
            while p2 >= 1 and body_lines[p2 - 1].strip() == "":
                p2 -= 1
            if p2 >= 1 and body_lines[p2 - 1].lstrip().startswith("#"):
                continue

        raw_line = body_lines[target_ln - 1]
        indent = raw_line[:len(raw_line) - len(raw_line.lstrip())]
        desc = describe_node(node, raw_line)
        if desc:
            insertions[target_ln] = (indent, f"# {desc}\n")

    # If the cell had zero comments at the very top and wasn't annotated on first_code_ln, add a crisp step comment
    if first_code_ln is not None and first_code_ln not in insertions:
        first_txt = body_lines[first_code_ln - 1].strip()
        if magic_prefix.startswith("%%writefile "):
            fname = magic_prefix.split()[1]
            banner = f"# Standalone module `{fname}`: training/inference pipeline implementation\n"
        elif first_txt.startswith(("import ", "from ")):
            banner = "# Imports, environment setup, and input path verification\n"
        else:
            banner = "# Execute configured pipeline step and validate outputs\n"
        indent = body_lines[first_code_ln - 1][:len(body_lines[first_code_ln - 1]) - len(body_lines[first_code_ln - 1].lstrip())]
        insertions[first_code_ln] = (indent, banner)

    if not insertions:
        return source

    new_body_lines = []
    for idx, ln in enumerate(body_lines, start=1):
        if idx in insertions:
            ind, cmt = insertions[idx]
            new_body_lines.append(ind + cmt)
        new_body_lines.append(ln)

    new_body = "".join(new_body_lines)
    # MATHEMATICAL PROOF: identical AST -> zero logic, parameter, or behavior change!
    tree_new = ast.parse(new_body)
    assert ast.dump(tree_orig) == ast.dump(tree_new), "AST mismatch after adding comments!"
    return magic_prefix + new_body


def copy_with_header(dst_name: str, src_rel: str, header_md: str):
    src_path = ROOT / src_rel
    nb = nbf.read(src_path, as_version=4)
    nb.cells.insert(0, nbf.v4.new_markdown_cell(header_md))
    nbf.write(nb, PKG_DIR / dst_name)
    print(f"[ADDED CV NB] {dst_name}")


def comment_and_verify_notebook(nb_path: Path):
    """Add inline # comments to every code cell and assert 100% identical AST + outputs + execution_count."""
    nb = nbf.read(nb_path, as_version=4)
    n_cells = 0
    n_added_lines = 0
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        n_cells += 1
        orig_src = cell.source
        orig_ec = cell.get("execution_count")
        orig_out = json.dumps(cell.get("outputs", []), sort_keys=True)

        new_src = add_inline_comments(orig_src)
        n_added_lines += max(0, len(new_src.splitlines()) - len(orig_src.splitlines()))
        cell.source = new_src

        # Re-verify AST + outputs + execution_count untouched
        def strip_magic(s):
            ls = s.splitlines(keepends=True)
            return "".join(ls[1:]) if ls and ls[0].startswith("%%") else s
        b_orig, b_new = strip_magic(orig_src), strip_magic(new_src)
        if b_orig.strip():
            try:
                assert ast.dump(ast.parse(b_orig)) == ast.dump(ast.parse(b_new))
            except SyntaxError:
                assert orig_src == new_src
        assert cell.get("execution_count") == orig_ec
        assert json.dumps(cell.get("outputs", []), sort_keys=True) == orig_out

    nbf.write(nb, nb_path)
    print(f"[AST-VERIFIED] {nb_path.name:44s} | code_cells={n_cells:2d} | +{n_added_lines:2d} inline # comments | outputs 100% intact")


def build_and_execute_99():
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}

    cell1 = '''# Step 1: Locate repository root and verify alignment across canonical test IDs and restoration masks
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

# Resolve project root cleanly whether executed from repo root or submission_notebooks/
cwd = Path.cwd().resolve()
ROOT = next(p for p in [cwd, *cwd.parents] if (p / "an2dl-dec4/subs/final_nor89_8d_g4.csv").is_file())
print("Project root:", ROOT)

# Load official test ID ordering (14,736 unique galaxy IDs)
sample = pd.read_csv(ROOT / "artifacts/next-phase/sample_submission.csv", dtype={"id": str})
N = len(sample)
assert N == 14736 and list(sample.columns) == ["id", "label"] and sample["id"].is_unique
id_to_row = {tid: i for i, tid in enumerate(sample["id"])}

# Verify identical 6D flagged ID ordering across both un-permute inference runs (notebooks 14 & 15)
ids_6d_v2 = pd.read_csv(ROOT / "an2dl-dec4/out/unperm_infer/v2/unperm_ids.csv", dtype={"id": str})
ids_6d_tm = pd.read_csv(ROOT / "an2dl-dec4/out/unperm_infer/teammates/unperm_ids.csv", dtype={"id": str})
pd.testing.assert_series_equal(ids_6d_v2["id"], ids_6d_tm["id"])

# Load 8D detector partition (4,696 kept + 339 NEW/RePerm = 5,035; 29 6D FPs reverted) & G4_bright list (803)
ids_8d_all = pd.read_csv(ROOT / "artifacts/final/rgb_perm/rgb_perm_8d_all.csv", dtype={"id": str, "restore_perm": str})
ids_delta  = pd.read_csv(ROOT / "an2dl-dec4/out/unperm_infer/8d_g4/unperm8d_ids.csv", dtype={"id": str, "restore_perm": str})
ids_g4     = pd.read_csv(ROOT / "an2dl-dec4/out/unperm_infer/8d_g4/invgamma_ids.csv", dtype={"id": str, "restore_perm": str})
assert (ids_8d_all["id"].to_numpy() == sample["id"].to_numpy()).all()

# Map string test IDs to 0..14,735 integer row indices
fl6_rows   = np.array([id_to_row[tid] for tid in ids_6d_v2["id"]], dtype=np.int64)
delta_rows = np.array([id_to_row[tid] for tid in ids_delta["id"]], dtype=np.int64)
g4_rows    = np.array([id_to_row[tid] for tid in ids_g4["id"]], dtype=np.int64)

status = ids_8d_all["status"].to_numpy()
keep6_mask  = (status == "KEEP_6D")
revert_mask = (status == "REVERT_FP")
fl8_mask    = ids_8d_all["flagged_8d"].to_numpy(dtype=bool)
g4_mask     = np.zeros(N, dtype=bool); g4_mask[g4_rows] = True

# Select subset of the 4,804 6D predictions that remain valid under the 8D detector (4,696 rows)
keep6_in_6d = np.array([keep6_mask[r] for r in fl6_rows], dtype=bool)
keep6_global_rows = fl6_rows[keep6_in_6d]
assert len(fl6_rows) == 4804 and len(keep6_global_rows) == 4696 and len(delta_rows) == 339 and int(revert_mask.sum()) == 29 and len(g4_rows) == 803
print(f"Verified canonical test IDs ({N}): 6D={len(fl6_rows)}, 8D={int(fl8_mask.sum())} (4696 keep + 339 delta, 29 reverted), G4_bright={len(g4_rows)}")
'''

    cell2 = '''# Step 2: Load saved test probability matrices and patch 6D and 8D+G4 restored predictions
def norm(p: np.ndarray) -> np.ndarray:
    """Clip numerical underflow and normalize each row to sum to 1.0."""
    p = np.clip(p.astype(np.float64), 1e-12, None)
    return p / p.sum(axis=1, keepdims=True)

def load_arr(rel_path: str, expected_n: int) -> np.ndarray:
    """Load and validate a probability matrix (expected_n x 10, finite, non-negative, row-sum ~ 1)."""
    arr = np.load(ROOT / rel_path, allow_pickle=False).astype(np.float64)
    assert arr.shape == (expected_n, 10) and np.isfinite(arr).all() and (arr >= 0).all()
    assert np.allclose(arr.sum(axis=1), 1.0, atol=1e-4)
    return norm(arr)

def unsharpen(rel_path: str) -> np.ndarray:
    """Invert quadratic sharpening r = p^2 / sum(p^2) via p = sqrt(r) / sum(sqrt(r))."""
    arr = np.load(ROOT / rel_path, allow_pickle=False).astype(np.float64)
    assert arr.shape == (N, 10) and np.isfinite(arr).all() and (arr >= 0).all()
    return norm(np.sqrt(np.clip(arr, 0.0, None)))

# Registry mapping each model key to (original full-test .npy, 6D un-permuted 4,804-row .npy)
D8 = "an2dl-dec4/out/unperm_infer/8d_g4"
MODEL_PATHS = {
    "eva02b_crop75_s42":  ("an2dl-dec4/out/big-vits/an2dl-big-eva02b-crop75/v2/an2dl-big-eva02b-crop75/test_seed42.npy", "an2dl-dec4/out/unperm_infer/v2/unperm_eva02b_crop75_s42.npy"),
    "eva02b_full_s44":    ("an2dl-dec4/out/big-vits/an2dl-big-eva02b-full-s44/v1/an2dl-big-eva02b-full-s44/test_seed44.npy", "an2dl-dec4/out/unperm_infer/v2/unperm_eva02b_full_s44.npy"),
    "eva02b_crop75_s43":  ("an2dl-dec4/out/big-vits/an2dl-big-eva02b-crop75-s43/v1/an2dl-big-eva02b-crop75-s43/test_seed43.npy", "an2dl-dec4/out/unperm_infer/v2/unperm_eva02b_crop75_s43.npy"),
    "dinov2l_crop75_s42": ("an2dl-dec4/out/big-vits/an2dl-big-dinov2l-crop75/v1/an2dl-big-dinov2l-crop75/test_seed42.npy", "an2dl-dec4/out/unperm_infer/v2/unperm_dinov2l_crop75_s42.npy"),
    "dinov2l_best_s43":   ("an2dl-dec4/out/teammates/haseeb_dinov2l/an2dl-dinov2l-best-s43/test_seed43.npy", "an2dl-dec4/out/unperm_infer/teammates/unperm_dinov2l_best_s43.npy"),
    "eva02l_best_s42":    ("an2dl-dec4/out/teammates/youserabi3_eva02l/an2dl-eva02l-best-s42/test_seed42.npy", "an2dl-dec4/out/unperm_infer/teammates/unperm_eva02l_best_s42.npy"),
    "dinov3l_best_s42":   ("an2dl-dec4/out/teammates/youserabi3_dinov3l/an2dl-dinov3l-best-s42/test_seed42.npy", "an2dl-dec4/out/unperm_infer/teammates/unperm_dinov3l_best_s42.npy"),
    "effv2m_crop_f0":     ("an2dl-dec4/out/crop-students/an2dl-r8-effv2m-crop/v1/an2dl-r8-effv2m-crop/test_fold0.npy", "an2dl-dec4/out/unperm_infer/v2/unperm_effv2m_crop_f0.npy"),
    "effv2m_crop_f1":     ("an2dl-dec4/out/crop-students/an2dl-r8-effv2m-crop/v1/an2dl-r8-effv2m-crop/test_fold1.npy", "an2dl-dec4/out/unperm_infer/v2/unperm_effv2m_crop_f1.npy"),
    "effv2m_crop_f2":     ("an2dl-dec4/out/crop-students/an2dl-r8-effv2m-crop-s23/v1/an2dl-r8-effv2m-crop-s23/test_fold2.npy", "an2dl-dec4/out/unperm_infer/v2/unperm_effv2m_crop_f2.npy"),
    "effv2m_crop_f3":     ("an2dl-dec4/out/crop-students/an2dl-r8-effv2m-crop-s23/v1/an2dl-r8-effv2m-crop-s23/test_fold3.npy", "an2dl-dec4/out/unperm_infer/v2/unperm_effv2m_crop_f3.npy"),
    "cnxs_full_f0":       ("an2dl-dec4/out/r7c0/an2dl-r7-cnxs-s01/v1/an2dl-r7-cnxs-s01/test_fold0.npy", "an2dl-dec4/out/unperm_infer/v2/unperm_cnxs_full_f0.npy"),
    "cnxs_full_f1":       ("an2dl-dec4/out/r7c0/an2dl-r7-cnxs-s01/v1/an2dl-r7-cnxs-s01/test_fold1.npy", "an2dl-dec4/out/unperm_infer/v2/unperm_cnxs_full_f1.npy"),
    "cnxs_full_f2":       ("an2dl-dec4/out/r7c0/an2dl-r7c0-cnxs-s23/v1/an2dl-r7c0-cnxs-s23/test_fold2.npy", "an2dl-dec4/out/unperm_infer/v2/unperm_cnxs_full_f2.npy"),
    "cnxs_full_f3":       ("an2dl-dec4/out/r7c0/an2dl-r7c0-cnxs-s23/v1/an2dl-r7c0-cnxs-s23/test_fold3.npy", "an2dl-dec4/out/unperm_infer/v2/unperm_cnxs_full_f3.npy"),
}

# Assemble original, 6D-restored, and 8D+G4-restored probability matrices for every model
P_orig, P_6d, P_8dg = {}, {}, {}
for k, (orig_rel, unp6_rel) in MODEL_PATHS.items():
    o  = load_arr(orig_rel, N)
    u6 = load_arr(unp6_rel, 4804)
    u8 = load_arr(f"{D8}/unperm8d_{k}.npy", 339)
    ig = load_arr(f"{D8}/invgamma_{k}.npy", 803)

    p6 = o.copy(); p6[fl6_rows] = u6
    p8g = o.copy(); p8g[keep6_global_rows] = u6[keep6_in_6d]; p8g[delta_rows] = u8; p8g[g4_rows] = ig
    P_orig[k], P_6d[k], P_8dg[k] = o, p6, p8g

# Build CNN mega-ensemble: full 5-part blend on clean rows, 8 restored CNNs only (60/40) on restored rows
r8 = unsharpen("an2dl-dec4/out/r9_meta/pseudo_r8.npy")
r9 = unsharpen("an2dl-dec4/out/r9_meta/pseudo_r9.npy")
cnxs_bal = 0.5 * load_arr("an2dl-dec4/out/crop-students/an2dl-r8-cnxs-crop-balanced/v1/an2dl-r8-cnxs-crop-balanced/test_fold0.npy", N) + \\
           0.5 * load_arr("an2dl-dec4/out/crop-students/an2dl-r8-cnxs-crop-balanced/v1/an2dl-r8-cnxs-crop-balanced/test_fold1.npy", N)

eff_orig = np.mean([P_orig[f"effv2m_crop_f{i}"] for i in range(4)], axis=0)
cnx_orig = np.mean([P_orig[f"cnxs_full_f{i}"] for i in range(4)], axis=0)
mega_normal = 0.35 * r8 + 0.35 * r9 + 0.15 * eff_orig + 0.10 * cnx_orig + 0.05 * cnxs_bal

eff_6d = np.mean([P_6d[f"effv2m_crop_f{i}"] for i in range(4)], axis=0)
cnx_6d = np.mean([P_6d[f"cnxs_full_f{i}"] for i in range(4)], axis=0)
mega_6d = mega_normal.copy()
mega_6d[fl6_rows] = 0.60 * eff_6d[fl6_rows] + 0.40 * cnx_6d[fl6_rows]

eff_8dg = np.mean([P_8dg[f"effv2m_crop_f{i}"] for i in range(4)], axis=0)
cnx_8dg = np.mean([P_8dg[f"cnxs_full_f{i}"] for i in range(4)], axis=0)
mega_8dg = mega_normal.copy()
mod_8dg = fl8_mask | g4_mask  # 5,639 rows where our 8 CNNs are restored and r8/r9 are dropped
mega_8dg[mod_8dg] = 0.60 * eff_8dg[mod_8dg] + 0.40 * cnx_8dg[mod_8dg]

print(f"Loaded and validated all 15 model pipelines + r8/r9/cnxs_bal (mega_8dg replaces r8/r9 on {int(mod_8dg.sum())} restored rows).")
'''

    cell3 = '''# Step 3: Blend families, share-match class 0 to exact 689 rows, and verify byte-for-byte SHA-256 identity
def share_match(probs: np.ndarray, target_c0: int = 689):
    """Find the unique midpoint class-0 probability multiplier m yielding exact target_c0 class-0 predictions."""
    other_max = probs[:, 1:].max(axis=1)
    p0 = probs[:, 0]
    thresholds = np.sort(np.divide(other_max, p0, out=np.full(len(p0), np.inf), where=p0 > 0))
    lo, hi = float(thresholds[target_c0 - 1]), float(thresholds[target_c0])
    assert lo < hi
    m = lo + (hi - lo) / 2.0
    labels = norm(probs * np.r_[m, np.ones(9)]).argmax(axis=1).astype(np.int64)
    assert int((labels == 0).sum()) == target_c0
    return labels, m, lo, hi

# FINAL SELECTION 1 (Best LB 0.8858): 40% mega_8dg + 30% EVA-Base (3 runs) + 30% DINOv2-L s42
eva_8dg = (P_8dg["eva02b_crop75_s42"] + P_8dg["eva02b_full_s44"] + P_8dg["eva02b_crop75_s43"]) / 3.0
p_sel1 = 0.40 * mega_8dg + 0.30 * eva_8dg + 0.30 * P_8dg["dinov2l_crop75_s42"]

# FINAL SELECTION 2 (7-ViT Diversity Hedge, LB 0.8852): 40% mega_6d + 60% equal across 7 ViTs (4 families)
vit7_6d = np.mean([P_6d[k] for k in [
    "eva02b_crop75_s42", "eva02b_full_s44", "eva02b_crop75_s43",
    "dinov2l_crop75_s42", "dinov2l_best_s43", "eva02l_best_s42", "dinov3l_best_s42",
]], axis=0)
p_sel2 = 0.40 * mega_6d + 0.60 * vit7_6d

# MILESTONE REFERENCE (LB 0.8857): final_perm_all_nor89.csv
eva_6d = (P_6d["eva02b_crop75_s42"] + P_6d["eva02b_full_s44"] + P_6d["eva02b_crop75_s43"]) / 3.0
p_ref = 0.40 * mega_6d + 0.30 * eva_6d + 0.30 * P_6d["dinov2l_crop75_s42"]

# Verify exact byte-for-byte identity against BOTH an2dl-dec4/subs/ and packaged submissions/
for tag, fname, probs in [
    ("FINAL SELECTION 1 (LB 0.8858)", "final_nor89_8d_g4.csv",    p_sel1),
    ("FINAL SELECTION 2 (LB 0.8852)", "final_per_run.csv",        p_sel2),
    ("MILESTONE REF     (LB 0.8857)", "final_perm_all_nor89.csv", p_ref),
]:
    raw_c0 = int((probs.argmax(1) == 0).sum())
    labels, m, lo, hi = share_match(probs, target_c0=689)
    out_csv = Path(f"reproduced_{fname}")
    pd.DataFrame({"id": sample["id"], "label": labels}).to_csv(out_csv, index=False)

    got_bytes = out_csv.read_bytes()
    ref_bytes = (ROOT / "an2dl-dec4/subs" / fname).read_bytes()
    assert got_bytes == ref_bytes, f"Byte mismatch vs an2dl-dec4/subs/{fname}!"
    pkg_sub = Path("submissions") / fname
    if pkg_sub.is_file():
        assert got_bytes == pkg_sub.read_bytes(), f"Byte mismatch vs submissions/{fname}!"
    sha = hashlib.sha256(got_bytes).hexdigest()
    out_csv.unlink()
    print(f"[EXACT BYTE-FOR-BYTE MATCH] {tag} | {fname:24s} | SHA-256={sha[:12]} | raw_c0={raw_c0} -> m={m:.8f} | counts={np.bincount(labels, minlength=10).tolist()}")
'''

    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# 99 — Final Ensemble Blend (`final_nor89_8d_g4.csv` LB `0.8858` & `final_per_run.csv` LB `0.8852`)\n\n"
            "## Local Validation (Leak-Free CV / OOF) Summary\n"
            "All design choices were validated on leak-free source-grouped OOF splits (see notebooks `00a`–`00d` for full executed outputs):\n\n"
            "| Local Validation Benchmark | Notebook | Metric / OOF Weighted F1 | Key Finding |\n"
            "|---|---|---|---|\n"
            "| **E1 ConvNeXt-Small** (5-fold supervised OOF) | `00a` | **`0.85028`** all / **`0.84607`** clean `is_eval` | Strong full-frame CNN baseline (c0 F1 `0.4605`) |\n"
            "| **E2 EffNetV2-Small** (5-fold supervised OOF) | `00b` | **`0.84357`** all / **`0.84530`** clean `is_eval` | Orthogonal CNN; `E1 + E2` OOF = **`0.85168`** clean / **`0.85367`** all |\n"
            "| **D1-A vs D1-B Augmentation CV** (2-fold, `n=1,199`) | `00c` | `D1-A` **`0.83968`** vs `D1-B` `0.83915` | Original aug retained (`-0.0005` tie; c0 F1 `0.4587` vs `0.4182`) |\n"
            "| **RGB-Permutation Detector CV** (5-fold synthetic, `n=15,190`) | `00d` | 6D: `91.71%` rec (`87.90%` ex) → **8D: `98.28%` rec (`97.19%` ex)** | `@ 0.5%` FPR, adding `lap_var` cuts detector error by ~5× |\n"
            "| **Part A RGB-Perm OOF Benchmark** (`D1-A`, `n=1,199`) | `00d` | Clean `0.83759` → 1/3 perm `0.83432` → **Restored `0.83636` (`+0.00204`)** | Confirmed real restoration gain with `0.0000` clean FP cost |\n"
            "| **`G4_bright` Inverse-Gamma OOF** (`D1-A`) | `00d` | Natural bright (`n=402`): **`+0.01992`** (`0.8375 → 0.8574`); Syn `x^0.78`: **`+0.00631`** | Cleared `>= +0.002` gate by 3×–10×; outperformed pedestal sub |\n\n"
            "## Final Kaggle Selections Reproduced Byte-for-Byte Below\n"
            "1. **Final Selection #1 (`final_nor89_8d_g4.csv`, Public LB `0.8858`, SHA-256 `accfc1d898e0`):** `40%` CNN mega (`nor89` = our 8 restored CNNs on the `5,639` RGB-8D ∪ `G4_bright` rows) + `30%` EVA-02-Base family (`v2`, `full s44`, `crop s43`) + `30%` DINOv2-Large (`s42`), share-matched to exact `689` class-0 rows (`m = 0.98219378`).\n"
            "2. **Final Selection #2 (`final_per_run.csv`, Public LB `0.8852`, SHA-256 `d452ca93861a`):** `40%` CNN mega (`nor89` on the `4,804` 6D-flagged rows) + `60%` split equally (`1/7` each) across all **7 un-permuted ViTs** across **4 foundation-model families** (`EVA-02-Base`, `DINOv2-Large`, `EVA-02-Large`, `DINOv3-Large`), share-matched to exact `689` class-0 rows (`m = 0.99102702`)."
        ),
        nbf.v4.new_markdown_cell("### Step 1 — Setup, Canonical Test IDs & Restoration Mask Verification"),
        nbf.v4.new_code_cell(cell1),
        nbf.v4.new_markdown_cell("### Step 2 — Load All Model Probabilities & Patch Un-Permuted / Inverse-Gamma Predictions"),
        nbf.v4.new_code_cell(cell2),
        nbf.v4.new_markdown_cell("### Step 3 — Blend, Share-Match Class 0 to 689 Rows & Verify Exact Byte-for-Byte SHA-256 Identity"),
        nbf.v4.new_code_cell(cell3),
    ]

    client = NotebookClient(nb, timeout=120, kernel_name="python3", resources={"metadata": {"path": str(PKG_DIR)}})
    client.execute()
    dst = PKG_DIR / "99_final_blend.ipynb"
    nbf.write(nb, dst)
    print(f"[EXECUTED OK] {dst}")
    for c in nb.cells:
        if c.cell_type == "code":
            for out in c.get("outputs", []):
                if out.get("output_type") == "stream":
                    print(" ", out.get("text", "").rstrip().replace("\n", "\n  "))


def copy_selected_submissions():
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    for fn in ["final_nor89_8d_g4.csv", "final_per_run.csv"]:
        src = ROOT / "an2dl-dec4/subs" / fn
        dst = SUB_DIR / fn
        shutil.copy2(src, dst)
        assert src.read_bytes() == dst.read_bytes()
        sha = hashlib.sha256(dst.read_bytes()).hexdigest()
        print(f"[CSV COPIED] submissions/{fn} ({dst.stat().st_size} bytes, SHA-256={sha[:12]})")


def write_readme():
    readme = """# AN2DL [2026–2027] Image Classification — Course Submission Package (`0.8858` Public LB)

All **21 notebooks** in this package are **fully executed with ALL cell outputs visible** and **inline `#` comments** documenting functions, key variables, and pipeline steps. Both final Kaggle submission CSVs are included under `submissions/` and reproduced **byte-for-byte** by `99_final_blend.ipynb`:
- **Final Selection #1 (Best Public LB):** `submissions/final_nor89_8d_g4.csv` — **`0.8858` public weighted F1** (14,736 rows, SHA-256 `accfc1d898e0`)
- **Final Selection #2 (7-ViT Diversity Hedge):** `submissions/final_per_run.csv` — **`0.8852` public weighted F1** (14,736 rows, SHA-256 `d452ca93861a`)

No external data and no domain-specific pretrained checkpoints were used — only official general-purpose `timm` pretrained backbones trained on the cleaned competition dataset (`3,995` labeled images) and iterative soft pseudo-labels on the `14,736` unlabeled test images.

---

## Report Section → Notebook Mapping

| Report Section | Exact Notebook(s) Showing Code & Executed Outputs | Key Result Visible in Output Cells |
|---|---|---|
| **1. Data Cleaning, Source-Grouped 5-Fold CV & Supervised Baselines** | `00a_e1_cnxs_5fold_oof.ipynb`, `00b_e2_effv2s_5fold_oof.ipynb`, `00d_rgb_perm_and_g4_oof_benchmark.ipynb` | `E1` ConvNeXt-S OOF **`0.8503`** (`0.8461` clean), `E2` EffNetV2-S OOF **`0.8436`** (`0.8453` clean), `E1+E2` OOF **`0.8537`** (`0.8517` clean) |
| **2. Augmentation & Domain-Shift Ablation (Honest CV)** | `00c_d1_augmentation_cv.ipynb`, `00d_rgb_perm_and_g4_oof_benchmark.ipynb` | `D1-A` pooled OOF **`0.8397`** (c0 F1 `0.4587`) vs `D1-B` `0.8392` (c0 F1 `0.4182`) on `n=1,199` clean rows |
| **3. Iterative Pseudo-Labeling & CNN Mega-Ensemble (`r7`, `r7c0`, `r8` Crop/Full/Balanced)** | `01_an2dl-r7-cnxs-s01.ipynb`, `02_an2dl-r7c0-cnxs-s23.ipynb`, `03_an2dl-r8-effv2m-crop.ipynb`, `04_an2dl-r8-effv2m-crop-s23.ipynb`, `05_an2dl-r8-cnxs-crop-balanced.ipynb` | 10 CNN checkpoints (`EffV2M crop ×4`, `CNX-S full ×4`, `CNX-S bal ×2`); solo `EffV2M crop` LB **`0.8770`**, `r8` mega LB **`0.8787`** |
| **4. Orthogonal Foundation ViT Scaling (EVA-02-Base, DINOv2-Large, EVA-02-Large, DINOv3-Large)** | `06_an2dl-big-eva02b-crop75_v2.ipynb`, `07_an2dl-big-dinov2l-crop75.ipynb`, `08_an2dl-big-eva02b-full-s44.ipynb`, `09_an2dl-big-eva02b-crop75-s43.ipynb`, `10_an2dl-dinov2l-belal-s43.ipynb`, `11_an2dl-dinov2l-best-s43.ipynb`, `12_an2dl-eva02l-best-s42.ipynb`, `13_an2dl-dinov3l-best-s42.ipynb` | Adding EVA-02-Base + DINOv2-Large lifted LB from `0.8787` → `0.8825` (`AB_25`) → **`0.8837`** (`final_D_30`, 40/60 ViT optimum) |
| **5. Test-Time Data Forensics: RGB Channel Permutations (6D → 8D) & `G4_bright` Inverse-Gamma (Local OOF Proof)** | `00d_rgb_perm_and_g4_oof_benchmark.ipynb` | 5-fold detector CV: 6D `91.71%` → **8D `98.28%` recall** (`97.19%` exact @ `0.5%` FPR); `D1-A` OOF RGB fix **`+0.00204`** (`0.8343 → 0.8364`); `G4_bright` inverse-gamma OOF **`+0.01992`** (natural) / **`+0.00631`** (synthetic `x^0.78`) |
| **6. Test-Time Restored Multi-GPU TTA Inference (`4,804` 6D → `5,035` 8D + `803` `G4_bright`)** | `14_an2dl-unperm-infer-4vit-10cnn.ipynb`, `15_an2dl-unperm-infer-4teammates.ipynb`, `16_an2dl-unperm-8d-delta-g4-invgamma.ipynb` | Clean sanity `0.938–1.000` (`mad 0.0000–0.0076`), lifting LB `0.8828 → 0.8855 → 0.8857 →` **`0.8858`** |
| **7. Final Ensembling, Class-0 Share-Matching & Byte-for-Byte Reproducibility** | `99_final_blend.ipynb` + `submissions/final_nor89_8d_g4.csv` + `submissions/final_per_run.csv` | Exact byte-for-byte SHA-256 reproduction of **`0.8858`** (`accfc1d898e0`) and **`0.8852`** (`d452ca93861a`) |

---

## Complete Notebook Inventory (21 Executed Notebooks)

### A. Local CV, OOF Validation & Forensic Benchmarks (`00a`–`00d`)
| Notebook | Description | Visible Local Score |
|---|---|---|
| `00a_e1_cnxs_5fold_oof.ipynb` | 5-fold supervised ConvNeXt-Small on cleaned 3,995 rows (`an2dl-x-e1-cnxs`) | OOF wF1 **`0.8503`** all / **`0.8461`** clean |
| `00b_e2_effv2s_5fold_oof.ipynb` | 5-fold supervised EfficientNetV2-Small on same 5 folds (`an2dl-x-e2-effv2s`) | OOF wF1 **`0.8436`** all / **`0.8453`** clean (`E1+E2` **`0.8517`**) |
| `00c_d1_augmentation_cv.ipynb` | Leak-free 2-fold augmentation ablation (`D1-A` original vs `D1-B` proposed) | Pooled OOF **`0.8397`** (`D1-A`) vs `0.8392` (`D1-B`) |
| `00d_rgb_perm_and_g4_oof_benchmark.ipynb` | Consolidated local OOF check: `E1/E2`, `D1-A/B`, 6D vs 8D detector CV, Part A RGB-perm OOF, `G4_bright` inverse-gamma OOF | 8D rec **`98.28%`**, RGB OOF **`+0.00204`**, G4 OOF **`+0.01992` / `+0.00631`** |

### B. CNN & ViT Model Training Notebooks (`01`–`13`)
| Notebook | Architecture & Training Recipe | Key Outputs |
|---|---|---|
| `01_an2dl-r7-cnxs-s01.ipynb` | ConvNeXt-Small full-frame (`320 px`, seeds 42–43, 30 ep, D8 TTA) on `r7` | `test_fold{0,1}.npy`, EMA weights |
| `02_an2dl-r7c0-cnxs-s23.ipynb` | ConvNeXt-Small full-frame (`320 px`, seeds 44–45, 30 ep, 16-view TTA) on `r7c0` | `test_fold{2,3}.npy`, EMA weights |
| `03_an2dl-r8-effv2m-crop.ipynb` | EfficientNetV2-M 75%-crop (`320 px`, seeds 42–43, 30 ep, 16-view TTA) on `r8` | `test_fold{0,1}.npy`, EMA weights |
| `04_an2dl-r8-effv2m-crop-s23.ipynb` | EfficientNetV2-M 75%-crop (`320 px`, seeds 44–45, 30 ep, 16-view TTA) on `r8` | `test_fold{2,3}.npy`, EMA weights |
| `05_an2dl-r8-cnxs-crop-balanced.ipynb` | Balanced ConvNeXt-Small 75%-crop (`320 px`, classes 0/4 ×2, seeds 42–43) on `r8` | `test_fold{0,1}.npy`, EMA weights |
| `06_an2dl-big-eva02b-crop75_v2.ipynb` | EVA-02-Base-448 75%-crop (`448 px`, 2× T4 DDP, 24 ep, LLRD 0.80, D8 TTA, s42) | `test_seed42.npy`, `model_ema_seed42.pt` |
| `07_an2dl-big-dinov2l-crop75.ipynb` | DINOv2-Large-reg4 75%-crop (`336 px`, 2× T4 DDP, 17 ep, LLRD 0.82, D8 TTA, s42) | `test_seed42.npy`, `model_ema_seed42.pt` |
| `08_an2dl-big-eva02b-full-s44.ipynb` | EVA-02-Base-448 **full-frame** (`448 px`, 2× T4 DDP, 13 ep, D8 TTA, s44) | `test_seed44.npy`, `model_ema_seed44.pt` |
| `09_an2dl-big-eva02b-crop75-s43.ipynb` | EVA-02-Base-448 75%-crop (`448 px`, 2× T4 DDP, 20 ep, D8 TTA, s43) | `test_seed43.npy`, `model_ema_seed43.pt` |
| `10_an2dl-dinov2l-belal-s43.ipynb` | DINOv2-Large-reg4 75%-crop (`336 px`, 11 ep, D8 TTA, s43, `belalhamoudasobh`) | `test_seed43.npy`, `model_ema_seed43.pt` |
| `11_an2dl-dinov2l-best-s43.ipynb` | DINOv2-Large-reg4 75%-crop (`336 px`, 22 ep, D8 TTA, s43, `haseeb1ali`, `AB_25`) | `test_seed43.npy`, `model_ema_seed43.pt` |
| `12_an2dl-eva02l-best-s42.ipynb` | **EVA-02-Large** 75%-crop (`336 px`, 14 ep, D8 TTA, s42, `youserabi3`, `AB_25`) | `test_seed42.npy`, `model_ema_seed42.pt` |
| `13_an2dl-dinov3l-best-s42.ipynb` | **DINOv3-Large** (`vit_large_patch16_dinov3.lvd1689m`, `384 px`, 20 ep, D8 TTA, s42) | `test_seed42.npy`, `model_ema_seed42.pt` |

### C. Test-Time Restored Inference & Final Blend (`14`–`16`, `99`)
| Notebook | What it does | Key Result |
|---|---|---|
| `14_an2dl-unperm-infer-4vit-10cnn.ipynb` | Un-permuted D4 TTA on `4,804` 6D-flagged rows (4 core ViTs + 8 CNNs) | LB `0.8828 → 0.8855 → 0.8857` |
| `15_an2dl-unperm-infer-4teammates.ipynb` | Un-permuted **D8 TTA** on `4,804` rows for all 4 teammate ViTs | `sanity32 = 1.0000 (mad = 0.0)` on all 4 |
| `16_an2dl-unperm-8d-delta-g4-invgamma.ipynb` | Phase 1: `339` NEW+RePerm 8D rows; Phase 2: `803` `G4_bright` inverse-gamma rows (all 16 models) | LB **`0.8858`** (`final_nor89_8d_g4.csv`) |
| `99_final_blend.ipynb` | Reproduces **`final_nor89_8d_g4.csv` (`0.8858`)** and **`final_per_run.csv` (`0.8852`)** byte-for-byte on CPU | Exact SHA-256 verified |

---

## Teammate Artifacts Attribution
- **Mohab Ahmed Bahnassy (`mohabahmedbahnassy/an2dl-meta`):** `train_list.csv` (3,995 cleaned, source-grouped rows), `00a` (`E1`), `00b` (`E2`), `pseudo_r7.npy`, `pseudo_r8.npy` (LB `0.8787`), and `pseudo_r9.npy` (LB `0.8781`).
- **Haseeb Ali (`haseeb1ali/an2dl-youssef`):** Notebook `11` (DINOv2-Large 22 ep on `AB_25`).
- **Belal Hamouda Sobh (`belalhamoudasobh/yo-final`):** Notebook `10` (DINOv2-Large 11 ep).
- **`youserabi3`:** Notebooks `12` (EVA-02-Large), `13` (DINOv3-Large), `15` (D8 TTA un-perm for 4 teammate ViTs), and `16` (8D delta + `G4_bright` inverse-gamma across all 16 models).
"""
    (PKG_DIR / "README.md").write_text(readme)
    print(f"[README OK] {PKG_DIR / 'README.md'}")


def rebuild_zip():
    # Collect ONLY notebooks, README.md, and the 2 selected CSVs (strictly zero .git, .DS_Store, weights, tokens)
    nb_files = sorted(p for p in PKG_DIR.iterdir() if p.is_file() and p.suffix == ".ipynb")
    csv_files = sorted(p for p in SUB_DIR.iterdir() if p.is_file() and p.suffix == ".csv")
    assert len(nb_files) == 21, f"Expected 21 notebooks, got {len(nb_files)}: {[p.name for p in nb_files]}"
    assert [p.name for p in csv_files] == ["final_nor89_8d_g4.csv", "final_per_run.csv"]

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.write(PKG_DIR / "README.md", arcname="submission_notebooks/README.md")
        for p in nb_files:
            zf.write(p, arcname=f"submission_notebooks/{p.name}")
        for p in csv_files:
            zf.write(p, arcname=f"submission_notebooks/submissions/{p.name}")

    # Audit every single archive entry
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        names = zf.namelist()
        assert len(names) == 24, f"Expected 24 files in zip, got {len(names)}"
        for n in names:
            assert ".git" not in n and ".DS_Store" not in n
            assert n.endswith((".ipynb", ".csv", "README.md")), f"Unexpected file in zip: {n}"
            content = zf.read(n).decode("utf-8", errors="ignore")
            assert "KGAT_" not in content, f"Token pattern found in {n}!"
            if n.endswith(".ipynb"):
                nb = nbf.reads(content, as_version=4)
                n_out = sum(len(c.get("outputs", [])) for c in nb.cells if c.cell_type == "code")
                assert n_out > 0, f"Notebook {n} has ZERO visible cell outputs!"
    size_bytes = ZIP_PATH.stat().st_size
    sha = hashlib.sha256(ZIP_PATH.read_bytes()).hexdigest()
    print(f"\n[ZIP AUDIT PASSED] {ZIP_PATH}")
    print(f"  Files: {len(names)} (21 executed notebooks + README.md + 2 selected CSVs)")
    print(f"  Size:  {size_bytes:,} bytes ({size_bytes/1024:.1f} KB) | SHA-256={sha[:12]}")


def main():
    # 1. Copy executed CV/OOF notebooks 00a, 00b, 00c
    for dst_name, src_rel, header_md in CV_NOTEBOOKS:
        copy_with_header(dst_name, src_rel, header_md)

    # 2. Copy the 2 selected submission CSVs BEFORE executing 99_final_blend so 99 verifies them too
    copy_selected_submissions()

    # 3. Verify 00d exists (executed locally)
    assert (PKG_DIR / "00d_rgb_perm_and_g4_oof_benchmark.ipynb").is_file(), "Run build_00d_local_cv_notebook.py first!"

    # 4. Build & execute 99_final_blend.ipynb (with Local CV summary table + rich inline comments)
    build_and_execute_99()

    # 5. Add inline # comments to all 19 other executed notebooks (00a-00c, 01-16) with mathematical AST verification
    for p in sorted(PKG_DIR.glob("*.ipynb")):
        if p.name in ("00d_rgb_perm_and_g4_oof_benchmark.ipynb", "99_final_blend.ipynb"):
            continue  # Already richly commented & freshly executed!
        comment_and_verify_notebook(p)

    # 6. Write report-mapped README.md and rebuild & audit submission_notebooks.zip
    write_readme()
    rebuild_zip()


if __name__ == "__main__":
    main()
