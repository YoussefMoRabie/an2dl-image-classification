"""Score paired preprocessing experiments using the original fold assignments."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from followup import ROOT, interval

STUDY = ROOT / "artifacts/morphology-study"
COLS = [f"p{i}" for i in range(10)]


def evaluate(control, trial):
    pd.testing.assert_frame_equal(control[["id", "label"]], trial[["id", "label"]])
    y = trial.label.to_numpy()
    a, b = [frame[COLS].to_numpy() for frame in (control, trial)]
    for p in (a, b):
        assert np.isfinite(p).all() and np.allclose(p.sum(1), 1, atol=1e-5)
    ref, pred = a.argmax(1), b.argmax(1)
    wf1 = f1_score(y, pred, average="weighted")
    gain = wf1 - f1_score(y, ref, average="weighted")
    ci = interval(y, pred, ref)
    result = dict(weighted_f1=float(wf1), macro_f1=float(f1_score(y,pred,average="macro")),
                  gain=float(gain), paired_ci=ci, promotes=bool(gain>=.005 and ci[0]>=0), n=len(y))
    if "fold" in trial:
        pd.testing.assert_series_equal(trial.fold, control.fold)
        result["fold_gains"] = [float(f1_score(y[m], pred[m], average="weighted") -
                                      f1_score(y[m], ref[m], average="weighted"))
                                for m in (trial.fold.eq(f) for f in sorted(trial.fold.unique()))]
    return result


def write_label_review():
    root = ROOT / "artifacts/recipe-study/oof"
    a, b = [pd.read_csv(root / f"oof_{v}.csv") for v in ("dihedral8", "identity")]
    pd.testing.assert_frame_equal(a[["id", "fold", "label"]], b[["id", "fold", "label"]])
    d4, plain = a[COLS].to_numpy(), b[COLS].to_numpy()
    flags = ((a.prediction != a.label) & (a.prediction == b.prediction)
             & (d4.max(1) >= .90) & (plain.max(1) >= .90))
    table = a[["id", "fold", "label", "prediction"]].assign(
        self_confidence=d4[np.arange(len(a)), a.label], model_confidence=d4.max(1))
    table[flags].sort_values("self_confidence").to_csv(STUDY / "label_review.csv", index=False)


if __name__ == "__main__":
    write_label_review()
    results = {}
    views = STUDY / "view-study"
    if (views / "original.csv").is_file():
        archived = pd.read_csv(ROOT/"artifacts/recipe-study/oof/oof_dihedral8.csv")
        control = pd.read_csv(views/"original.csv")
        pd.testing.assert_frame_equal(archived[["id","label","fold"]], control[["id","label","fold"]])
        np.testing.assert_array_equal(archived.prediction, control[COLS].to_numpy().argmax(1))
        for variant in ("stretch","large"):
            results[variant] = evaluate(control, pd.read_csv(views/f"{variant}.csv"))
    if (STUDY/"finetune/ensemble_validation.csv").is_file():
        control = pd.read_csv(ROOT/"artifacts/original-ensemble/validation_predictions.csv")
        results["finetune_pair"] = evaluate(control, pd.read_csv(STUDY/"finetune/ensemble_validation.csv"))
    robust_files = [STUDY / f"e16-robust-f{fold}/experiment/runs/e16_robust/validation_dihedral8.csv"
                    for fold in (0, 3)]
    if all(path.is_file() for path in robust_files):
        ctrl = pd.read_csv(ROOT / "artifacts/recipe-study/oof/oof_dihedral8.csv")
        ctrl = ctrl[ctrl.fold.isin((0, 3))].sort_values("id").reset_index(drop=True)
        trial = pd.concat([pd.read_csv(path).assign(fold=fold)
                           for fold,path in zip((0, 3),robust_files)]).sort_values("id").reset_index(drop=True)
        result = evaluate(ctrl, trial)
        result["promotes"] = bool(result["promotes"] and min(result["fold_gains"]) > 0)
        results["robust_loss"] = result
    denoise = STUDY / "denoise/denoise.csv"
    if denoise.is_file():
        control = pd.read_csv(ROOT/"artifacts/recipe-study/oof/oof_dihedral8.csv")
        results["denoise"] = evaluate(control, pd.read_csv(denoise))
    folders = [ROOT/"artifacts/gpu-training/experiment"] + [
        STUDY/f"e02-rotate-f{f}/experiment" for f in range(1,5)]
    if all((folder/"runs/e02_effnet_full/validation_rotate4.csv").exists() for folder in folders):
        plan = pd.read_csv(ROOT/"artifacts/recipe-study/fold_plan.csv")
        frames = []
        for f,folder in enumerate(folders):
            split = pd.read_csv(folder/"split.csv")
            pd.testing.assert_frame_equal(split[["id","label","group"]],plan[["id","label","group"]])
            assert np.array_equal(split.split.eq("validation"), plan.fold.eq(f))
            held = pd.read_csv(folder/"runs/e02_effnet_full/validation_rotate4.csv")
            pd.testing.assert_frame_equal(held[["id","label"]], plan.loc[plan.fold.eq(f),["id","label"]].reset_index(drop=True))
            frames.append(held.assign(fold=f))
        eff = pd.concat(frames).set_index("id").loc[plan.id].reset_index()
        ctrl = pd.read_csv(ROOT/"artifacts/recipe-study/oof/oof_dihedral8.csv")
        pd.testing.assert_frame_equal(eff[["id","label","fold"]],ctrl[["id","label","fold"]])
        pair = eff.copy()
        pair[COLS] = (eff[COLS] + ctrl[COLS]) / 2
        pair.to_csv(STUDY/"two_backbone_oof.csv",index=False)
        results["two_backbone"] = evaluate(ctrl,pair)
    print(json.dumps(results,indent=2))
    (STUDY/"results.json").write_text(json.dumps(results,indent=2)+"\n")
