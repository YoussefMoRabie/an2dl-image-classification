"""Stage the same investment worker for a private single-GPU Colab runtime."""
import argparse
from pathlib import Path

from build_investment import build, SINGLE
from build_notebooks import ROOT
from investment_inputs import DEST, digest

PREFLIGHT = r'''
import os
import torch
from pathlib import Path
from zipfile import ZipFile

assert torch.cuda.is_available(), "A CUDA GPU runtime is required."
gpu = torch.cuda.get_device_properties(0)
assert gpu.total_memory >= 15_000_000_000, "The GPU needs at least 15 GB of memory."
print(f"CUDA device {gpu.name}, {gpu.total_memory / 1e9:.2f} GB", flush=True)
data_root = Path("/content/an2dl/input")
assets = Path("/content/an2dl/assets")
data_root.mkdir(parents=True, exist_ok=True)
archive = assets / "an2dl2627.zip"
bundle = data_root / "investment_teacher_bundle.npz"
assert archive.is_file() and bundle.is_file(), "Place the verified competition ZIP and teacher bundle on this private runtime."

def archive_sha(path):
    import hashlib
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

assert archive_sha(archive) == ARCHIVE_SHA, "The competition archive differs from the verified local copy."
with ZipFile(archive) as z:
    members = [Path(name) for name in z.namelist()]
    assert all(not p.is_absolute() and ".." not in p.parts for p in members)
    z.extractall(data_root)
os.environ["AN2DL_INPUT_ROOT"] = str(data_root)
os.environ["AN2DL_OUTPUT_ROOT"] = "/content/an2dl/results"
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    bundle = DEST/"team/investment_teacher_bundle.npz"
    slug = build("single", portable_sha=digest(bundle))
    import json
    notebook = ROOT/"notebooks"/f"{slug}.ipynb"
    code = [f"ARCHIVE_SHA={digest(args.archive)!r}\n", PREFLIGHT]
    code += ["".join(cell["source"]) for cell in json.loads(notebook.read_text())["cells"]
             if cell["cell_type"]=="code"]
    source = "\n\n".join(code)
    compile(source,"colab_investment","exec")
    out = DEST/"colab_investment.py"
    out.write_text(source)
    print(out)


if __name__ == "__main__":
    main()
