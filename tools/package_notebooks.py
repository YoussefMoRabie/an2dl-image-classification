"""Create the course notebook ZIP from verified executed notebook downloads."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebooks", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seen = set()
    for path in args.notebooks:
        if path.name in seen:
            raise ValueError(f"Duplicate notebook filename: {path.name}")
        seen.add(path.name)
        notebook = json.loads(path.read_text())
        cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        if not cells or not any(cell.get("outputs") for cell in cells):
            raise ValueError(f"Notebook has no saved results: {path}")
        for cell in cells:
            if cell.get("execution_count") is None:
                raise ValueError(f"Unexecuted code cell in {path}")
            if any(output.get("output_type") == "error" for output in cell.get("outputs", [])):
                raise ValueError(f"Notebook contains an execution error: {path}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "w", compression=ZIP_DEFLATED) as archive:
        for path in args.notebooks:
            archive.write(path, path.name)
    with ZipFile(args.output) as archive:
        if archive.testzip() is not None or set(archive.namelist()) != seen:
            raise RuntimeError("Course archive verification failed")
    print(f"Verified {len(seen)} executed notebooks in {args.output.resolve()}")


if __name__ == "__main__":
    main()
