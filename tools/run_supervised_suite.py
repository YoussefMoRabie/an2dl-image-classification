"""Resume the supervised stages and package each completed five-fold experiment."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import run as process
import time
import json
from run_cv_study import OUT, PLAN, PY, run, score_screen
from score_cv import read_run

SUITE = Path("artifacts/experiment-suite")


def package(exp, folder, parent, description):
    process([PY, "tools/package_cv_experiment.py", exp, folder, "--parent", parent,
             "--change", description], check=True)
    return json.loads((SUITE / "exp" / exp / "metrics.json").read_text())


def main():
    OUT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(2) as pool:
        baseline = pool.submit(run, "e03-baseline", existing=True, limit=6000)
        diagnostics = pool.submit(run, "a0-domain-shift", existing=True, limit=1800)
        diagnostics.result()
        b2 = pool.submit(run, "b2-baseline", ("--reuse","--test"), limit=6000)
        root = baseline.result()
        best = package("B1", root, "", "ConvNeXt-Tiny baseline")
        parent, parent_root, settings = "B1", root, {}
        candidates = [
            ("B2","native", "Native 256-pixel resize", {"image_size":256}),
            ("B3","b3-crop208","Center crop 208 pixels",{"crop_size":208}),
            ("B4","b4-ema999","EMA decay 0.999",{"ema_decay":.999}),
            ("B4a","b4a-ema99","EMA decay 0.99",{"ema_decay":.99}),
            ("B4b","b4b-ema995","EMA decay 0.995",{"ema_decay":.995}),
            ("B5","b5-llrd075","Layer-wise learning rate decay 0.75",{"layer_lr_decay":.75}),
            ("B6","b6-mixup","Mixup alpha 0.2",{"mixup_alpha":.2}),
            ("B7","b7-small","ConvNeXt-Small",{"backbone":"convnext_small","batch_size":16}),
            ("F1","f1-rotation","Continuous rotation",{"continuous_rotation":True}),
            ("F2a","f2-smooth01","Label smoothing 0.10",{"smoothing":.1}),
            ("F2b","f2-smooth015","Label smoothing 0.15",{"smoothing":.15}),
        ]
        if (OUT / "b4-ema999" / ".retrieved").is_file():
            for _ in range(270):
                if (OUT/"d1-capped1-screen"/".retrieved").exists():
                    break
                time.sleep(20)
            else:
                raise TimeoutError("Capped preview is not available")
        b_parent = None
        for exp,slug,description,changes in candidates:
            if exp.startswith("F") and b_parent is None:
                b_parent = (parent,parent_root,best,settings)
            if b_parent:
                parent,parent_root,best,settings = b_parent
            opts = settings | changes
            config = ",".join(f"{key}={value!r}" for key,value in opts.items())
            if exp=="B5" and parent!="B1":
                slug += "-" + parent.lower()
            screen = run(slug,("--folds","0","1","--settings",config),existing=exp=="B2")
            p,_ = read_run([parent_root],PLAN)
            # Lock the screen view to the parent's full OOF choice.
            gains = score_screen(screen,p["dihedral8"])
            if (sum(gains)/len(gains)<=.003 or min(gains)<-.015) and exp != "B7":
                (SUITE / f"{exp}_screen.json").write_text(json.dumps(
                    {"parent":parent,"change":description,"fold_gains":gains,"note":"Screened only"},indent=2)+"\n")
                print(exp,"screened only",gains,flush=True)
                continue
            name = slug+"-full"
            full = run(name,("--settings",config,"--test",
                             "--resume-from",f"youssefrabie22/an2dl-cv-{slug}"),limit=15500 if exp=="F1" else 7600)
            result = package(exp,full,parent,description)
            print(exp,result["weighted"],result["fold_std"],flush=True)
            if exp.startswith("B") and result["weighted"] > best["weighted"]:
                parent,parent_root,best,settings=exp,full,result,opts
        package("B8",b2.result(),"B1","EfficientNet-B2")


if __name__=="__main__":
    main()
