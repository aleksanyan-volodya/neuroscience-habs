"""D6 experiments E1-E3: what the three model files share (E1: d6e1_models.py).

Question of E1-E3: is the low R2 of the EEG due to its representation (5 features) or to the
model (ridge)? Every model file reads the same trials and the same 310 EEG numbers
(d6e_features.py), uses the same outer folds, the same two targets and the same scores. This
file holds these common parts, so that E1, E2 and E3 cannot drift apart.

The two targets (the model is fitted and scored on each of them, in the same job):
    t1  arousal_z of d6_features.csv: the rating z-scored within each participant over ALL of his
        ratings, test trials included. Comparable with the earlier experiments (A, B, C, T8).
        LEAK: the mean and standard deviation of a test participant use his own test ratings.
        Write it as a limit in the report.
    t2  the raw rating (rating_arousal) minus the mean and divided by the standard deviation of the
        TRAINING trials of the outer fold, the same two numbers for the training and the test trials
        (target_t2). No statistic of a test trial or of a test participant is used. It still holds
        the "style" of each person (some people rate high, some low), which a model cannot guess for
        a person it never saw: R2 is expected to be lower than for t1 [Hypothesis].
    The two statistics change from one outer fold to the next, so y of t2 is not the same number in
    every fold. R2 is computed on all out-of-fold trials together, as in the earlier experiments.

Trials: a trial is kept if it is inside its file, has both targets, and has at least one of the 310
numbers (a trial whose window is cut by the end of the file has none, as in d6b_01_covariances.py:
this gives the same trials as experiment C, 17 114 in the job of 23 Nov 2026 [to check at the next
job]). A NaN left in the 310 numbers is replaced by the training median (d6c_models.Prep).

Also here, taken from the earlier files so that every experiment scores the same way:
- video_mean: control with no signal, mean target of the same video in the training trials;
- R2, MAE, RMSE on all out-of-fold predictions;
- the bootstrap over participants (2 000 draws, seed 0): the same method and the same draws as
  d6c_models.bootstrap, for any list of models.
"""

import sys

import numpy as np
import pandas as pd

from d6_02_models import EEG, PHYSIO, TARGET, interval, r2
from d6e_features import index_path
from trials import KEY

TARGET_1 = TARGET  # "arousal_z"
RAW_RATING = "rating_arousal"
TARGET_KEYS = ("t1", "t2")
TARGET_LABELS = {"t1": "arousal_z (z-score of the person, leak)", "t2": "rating, z-scored with training statistics"}


def load(features_path, eeg310_path):
    """Trials of the experiments: returns (table, eeg310) with row i of one = row i of the other.

    Reads out/d6_features.csv (d6_01_features.py) and out/d6e_eeg310.npy (d6e_features.py).
    """
    table = pd.read_csv(features_path)
    missing = [c for c in [TARGET_1, RAW_RATING, "in_file", "video", *KEY, *EEG, *PHYSIO] if c not in table.columns]
    if missing:
        sys.exit(f"Columns not found in {features_path}: {missing}. Run d6_01_features.py again.")
    values = np.load(eeg310_path)
    keys = pd.read_csv(index_path(eeg310_path))
    if len(values) != len(table) or not keys.equals(table[KEY]):
        sys.exit("The 310-number file and the feature table do not go together. Run d6e_features.py again.")
    has_targets = table[TARGET_1].notna() & table[RAW_RATING].notna()
    inside = (table["in_file"].astype(bool) & has_targets).to_numpy()
    has_numbers = np.isfinite(values).any(axis=1)
    print(f"{int(inside.sum())} labelled trials in a file, {int((inside & ~has_numbers).sum())} of them "
          f"without the 310 numbers (dropped).")
    keep = inside & has_numbers
    return table[keep].reset_index(drop=True), values[keep]


def target_t2(y_train, y_test):
    """Target t2 of one outer fold: (y - mean) / std, with the mean and std of the TRAINING ratings only.

    Returns (train targets, test targets, mean, std). The same two numbers are used for both parts.
    """
    y_train = np.asarray(y_train, dtype=float)
    mean, std = float(np.mean(y_train)), float(np.std(y_train, ddof=1))
    if not std > 0:
        raise ValueError("The training ratings are all equal: no standard deviation for the target t2.")
    return (y_train - mean) / std, (np.asarray(y_test, dtype=float) - mean) / std, mean, std


def fold_targets(table, train_idx, test_idx):
    """Both targets of one outer fold: {"t1": (train, test), "t2": (train, test)} and (mean, std) of t2."""
    t1 = table[TARGET_1].to_numpy(dtype=float)
    raw = table[RAW_RATING].to_numpy(dtype=float)
    t2_train, t2_test, mean, std = target_t2(raw[train_idx], raw[test_idx])
    return {"t1": (t1[train_idx], t1[test_idx]), "t2": (t2_train, t2_test)}, (mean, std)


def video_mean_prediction(videos_train, y_train, videos_test):
    """Mean target of each test video in the training trials; the training mean if the video is new.

    Returns (predictions, share of test trials whose video is in the training trials).
    """
    by_video = pd.Series(np.asarray(y_train, dtype=float)).groupby(np.asarray(videos_train)).mean()
    test = pd.Series(np.asarray(videos_test))
    pred = test.map(by_video).fillna(float(np.mean(y_train)))
    return pred.to_numpy(dtype=float), float(test.isin(by_video.index).mean())


def metrics(pred, models):
    """R2, MAE and RMSE of each model on all out-of-fold predictions (pred: columns y and the models)."""
    rows = []
    for name in models:
        err = pred["y"] - pred[name]
        rows.append({"model": name, "R2": r2(pred["y"].to_numpy(), pred[name].to_numpy()),
                     "MAE": err.abs().mean(), "RMSE": float(np.sqrt((err**2).mean()))})
    return pd.DataFrame(rows).set_index("model")


def bootstrap(pred, models, n_boot, seed):
    """R2 of each model on participants resampled with replacement: a table (n_boot, len(models)).

    Same method as d6c_models.bootstrap (same random numbers for the same seed and participants).
    pred: columns participant_id, y and the models.
    """
    rng = np.random.default_rng(seed)
    ids = pred["participant_id"].unique()
    by = pred.groupby("participant_id")
    stats = pd.DataFrame({"n": by.size(), "sy": by["y"].sum(), "syy": (pred["y"] ** 2).groupby(pred["participant_id"]).sum()})
    for name in models:
        stats[name] = ((pred["y"] - pred[name]) ** 2).groupby(pred["participant_id"]).sum()
    stats = stats.loc[ids].to_numpy()
    draws = np.empty((n_boot, len(models)))
    for b in range(n_boot):
        s = stats[rng.integers(0, len(ids), len(ids))].sum(axis=0)
        total = s[2] - s[1] ** 2 / s[0]  # total sum of squares of y in this resample
        draws[b] = 1.0 - s[3:] / total
    return pd.DataFrame(draws, columns=list(models))


def score(pred, models, n_boot, seed):
    """Result table of one target: R2, MAE, RMSE and the 95 % bootstrap interval of R2; and the draws."""
    result = metrics(pred, models)
    draws = bootstrap(pred, models, n_boot, seed)
    for name in models:
        result.loc[name, ["R2_low", "R2_high"]] = interval(draws[name])
    return result, draws


def difference(result, draws, model, reference):
    """R2 of model minus R2 of reference, with the 95 % bootstrap interval (descriptive, no p-value)."""
    low, high = interval(draws[model] - draws[reference])
    return {"comparison": f"{model} - {reference}", "delta_R2": result.loc[model, "R2"] - result.loc[reference, "R2"],
            "low": low, "high": high}
