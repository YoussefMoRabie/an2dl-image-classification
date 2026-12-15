"""Stage the missing folds of the original EfficientNet-B2 recipe."""
from pathlib import Path
import json
from followup import make_training, ORIGINAL, ROOT, Config
from build_notebooks import cell, write_notebook, stage, DATASET, WEIGHTS

if __name__ == "__main__":
    cfg = Config(**json.loads((ORIGINAL/"runs/e02_effnet_full/config.json").read_text()))
    for fold in (1,2,3,4):
        job = f"e02-rotate-f{fold}"
        folder = Path("/tmp")/job
        make_training(job, fold, cfg, folder)
        path = ROOT/"notebooks"/f"recipe_{job}.ipynb"
        cells = json.loads(path.read_text())["cells"]
        body = "".join(cells[-2]["source"])
        assert "report_dihedral=True" in body
        body = body.replace("report_dihedral=True", "report_dihedral=False").replace('run["dihedral8"]','run["rotate4"]').replace('"D4"','"rotate4"')
        cells[-2] = cell(body)
        write_notebook(path, cells)
        stage(folder,path,"an2dl-recipe-"+job,"AN2DL Recipe "+job,[DATASET,WEIGHTS])
