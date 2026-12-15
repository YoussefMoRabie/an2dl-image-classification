"""Reconstruct the r6/r7 teachers and estimate unlabeled target priors."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from collect_dec4_d1 import RECOVERED, load_run, probabilities

ARTIFACTS = RECOVERED.parent / "artifacts/next-phase"
REFERENCE = ARTIFACTS / "mohab-avg-reference"
CV = RECOVERED / "out/d1-dec5/an2dl-d1-augmentation-cv/v1"
CV_ARM = CV / "d1-a-original-aug-cv01"


def em(probs, source):
    likelihood = probs / source
    prior = source.copy()
    for iteration in range(1, 10001):
        posterior = likelihood * prior
        posterior /= posterior.sum(axis=1, keepdims=True)
        updated = posterior.mean(axis=0)
        if np.max(np.abs(updated - prior)) < 1e-6:
            return updated, iteration
        prior = updated
    raise RuntimeError("EM did not converge")


def calibration(probs, labels):
    log_probs = np.log(np.maximum(probs, 1e-15))
    rows = np.arange(len(labels))

    def loss(params):
        inverse_t = np.exp(-params[0])
        logits = inverse_t * log_probs + np.r_[params[1:], 0.]
        normalizers = logsumexp(logits, axis=1)
        loss_value = (normalizers - logits[rows, labels]).mean()
        residuals = np.exp(logits - normalizers[:, None])
        residuals[rows, labels] -= 1
        gradient = np.r_[-inverse_t * (log_probs * residuals).sum(axis=1).mean(),
                         residuals.mean(axis=0)[:9]]
        return loss_value, gradient

    result = minimize(loss, np.zeros(10), jac=True, method="L-BFGS-B", options={"gtol": 1e-9, "ftol": 1e-13})
    if not result.success:
        raise RuntimeError(result.message)
    biases = np.r_[result.x[1:], 0.]
    return np.exp(result.x[0]), biases - biases.mean(), loss(np.zeros(10))[0], result.fun


def export(sample, filename, values):
    assert values.shape == (len(sample), 10) and np.isfinite(values).all()
    assert (values >= 0).all() and np.allclose(values.sum(axis=1), 1, atol=1e-5)
    frame = sample.assign(label=values.argmax(1))
    path = RECOVERED / "subs" / filename
    frame.to_csv(path, index=False)
    pd.testing.assert_frame_equal(pd.read_csv(path, dtype={"id": str}), frame)
    return frame.label.to_numpy()


def normalized(probs):
    return probs / probs.sum(axis=1, keepdims=True)


def counts(predictions):
    return np.bincount(predictions, minlength=10)


def main():
    sample = pd.read_csv(ARTIFACTS / "sample_submission.csv", dtype={"id": str})
    assert len(sample) == 14736 and sample.id.is_unique
    labels = pd.read_csv(RECOVERED / "meta/train_list.csv")
    assert len(labels) == 3995 and labels.id.is_unique and labels.is_high.dtype == bool
    n_train = counts(labels.label)
    n_original = counts(labels.loc[~labels.is_high, "label"])
    source = n_original / n_original.sum()

    teachers = {}
    for round_number, folder in [(6, RECOVERED / "meta"), (7, REFERENCE)]:
        sharpened = probabilities(folder / f"pseudo_r{round_number}.npy", len(sample)).astype(np.float64)
        teacher = normalized(np.sqrt(sharpened))
        np.testing.assert_allclose(normalized(teacher ** 2), normalized(sharpened), atol=1e-12)
        teachers[round_number] = teacher
        np.save(RECOVERED / "out" / f"teacher_r{round_number}.npy", teacher)

    teacher = teachers[7]
    plain = teacher.argmax(1)
    reference = {}
    for path in sorted(REFERENCE.glob("*.raw")):
        frame = pd.read_csv(path, dtype={"id": str})
        pd.testing.assert_series_equal(frame.id, sample.id)
        assert frame.label.between(0, 9).all()
        reference[int(path.stem)] = frame.label.to_numpy()
    print("Teacher r7 disagreements by submission ID", {key: int((plain != value).sum()) for key, value in reference.items()})
    x2 = reference[59387878]
    mohab_plain = reference[59376380]
    mohab_changes = x2 != mohab_plain

    e13_parts = []
    for suffix, slots in [("s01", [0, 1]), ("s23", [2, 3])]:
        name = f"e13-cnxs320-full-pl5-{suffix}"
        e13_parts.extend(load_run(RECOVERED / f"an2dl-x-{name}" / "output" / name, sample, slots))
    e13 = np.mean(e13_parts, axis=0, dtype=np.float64)
    e13_csv = pd.read_csv(RECOVERED / "subs/b12_full4seeds_r5.csv", dtype={"id": str})
    pd.testing.assert_frame_equal(e13_csv, sample.assign(label=e13.argmax(1)))

    cv_probs, cv_labels = [], []
    for fold in (0, 1):
        ids = np.load(CV_ARM / f"oof_idx_fold{fold}.npy", allow_pickle=False)
        np.testing.assert_array_equal(ids, np.flatnonzero(labels.fold.eq(fold)))
        real = labels.iloc[ids]
        mask = real.is_eval.astype(bool).to_numpy()
        cv_probs.append(probabilities(CV_ARM / f"oof_fold{fold}.npy", len(ids))[mask])
        cv_labels.append(real.label.to_numpy()[mask])
    cv_probs = np.concatenate(cv_probs).astype(np.float64)
    cv_labels = np.concatenate(cv_labels)
    assert len(cv_labels) == 1199
    d1a = probabilities(CV_ARM / "test.npy", len(sample)).astype(np.float64)
    d1a_csv = pd.read_csv(CV / "submission_d1-a-original-aug-cv01.csv", dtype={"id": str})
    pd.testing.assert_frame_equal(d1a_csv, sample.assign(label=d1a.argmax(1)))
    temperature, bias, nll_before, nll_after = calibration(cv_probs, cv_labels)
    calibrated = softmax(np.log(np.maximum(d1a, 1e-15)) / temperature + bias, axis=1)

    estimates = {name: em(p, source) for name, p in
                 [("r7", teacher), ("e13", e13), ("d1a", d1a), ("d1a_cal", calibrated)]}
    print("EM iterations", {name: iterations for name, (_, iterations) in estimates.items()})
    print("D1-A T", temperature, "biases", bias, "in-sample OOF NLL", nll_before, nll_after)
    frame = pd.DataFrame({"cleaned_n": n_train, "original_n": n_original,
                          "cleaned_prior": n_train / n_train.sum(), "original_prior": source})
    for name, (prior, _) in estimates.items():
        frame[f"{name}_prior"] = prior
        frame[f"{name}_weight"] = prior / source
    print(frame.round(6).to_string())
    weights = estimates["r7"][0] / source
    for name, matrix in [("r7_plain", teacher), ("r7_em", normalized(teacher * weights)),
                         ("r7_em_half", normalized(teacher * np.sqrt(weights)))]:
        outcome = export(sample, name + ".csv", matrix)
        changed = outcome != plain
        print(name, "changed", changed.sum(), "from", counts(plain[changed]),
              "to", counts(outcome[changed]), "overlap", np.sum(changed & mohab_changes),
              "same_new_label_overlap", np.sum(changed & mohab_changes & (outcome == x2)),
              "different_from_x2", np.sum(outcome != x2))


if __name__ == "__main__":
    main()
