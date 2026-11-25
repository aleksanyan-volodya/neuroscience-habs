"""Scores, intervals and chance level, as in reports/evaluation_rules.md (section 5).

A predictor is a function `predict(train, test, target)` returning one
prediction per test row. `cross_val_predict` runs it over the participant folds;
`evaluate` scores the result, adds participant-resampled intervals and the
within-participant shuffle chance level (which is also negative control (a)).
"""

import numpy as np
import pandas as pd

from splits import fold_roles

N_RESAMPLES = 2000
N_SHUFFLES = 1000
MIN_TRIALS = 5  # fewer test trials: participant left out of the within-participant correlation
METRICS = ("r_within", "r2", "mae")


def per_participant(df, target="y", pred="pred"):
    """Sums per participant from which every metric can be rebuilt (adds up over participants)."""
    y, p = df[target].to_numpy(float), df[pred].to_numpy(float)
    parts = pd.DataFrame({"participant_id": df["participant_id"].to_numpy(), "n": 1.0,
                          "y": y, "y2": y**2, "sq_err": (y - p)**2, "abs_err": np.abs(y - p)})
    sums = parts.groupby("participant_id").sum()
    sums["r"] = df.groupby("participant_id").apply(lambda g: within_r(g[target], g[pred]),
                                                   include_groups=False)
    return sums


def within_r(y, pred):
    """Pearson r inside one participant; NaN when too few trials or a constant side."""
    # np.ptp, not np.std: the std of a constant float array can be 1e-17 instead of 0
    if len(y) < MIN_TRIALS or np.ptp(y) == 0 or np.ptp(pred) == 0:
        return np.nan
    return np.corrcoef(y, pred)[0, 1]


def metrics_from_sums(weights, sums):
    """Metrics for one or many weightings of the participants (rows of `weights`).

    weights[k, i] = how many times participant i is drawn in resample k
    (all ones = the observed sample). Returns an array (n_weightings, 3).
    """
    w = np.atleast_2d(weights)
    tot = {c: w @ sums[c].to_numpy() for c in ["n", "y", "y2", "sq_err", "abs_err"]}
    ss_tot = tot["y2"] - tot["y"]**2 / tot["n"]
    r = sums["r"].to_numpy()
    valid = ~np.isnan(r)
    with np.errstate(invalid="ignore", divide="ignore"):
        r_within = (w[:, valid] @ r[valid]) / w[:, valid].sum(axis=1)
    return np.column_stack([r_within, 1 - tot["sq_err"] / ss_tot, tot["abs_err"] / tot["n"]])


def scores(df, target="y", pred="pred"):
    """The two metrics of the rules: within-participant r, pooled R² and MAE."""
    sums = per_participant(df, target, pred)
    values = metrics_from_sums(np.ones(len(sums)), sums)[0]
    return dict(zip(METRICS, values)) | {"n_trials": len(df), "n_participants": len(sums),
                                         "n_left_out_of_r": int(sums["r"].isna().sum())}


def participant_weights(n_participants, seed=0):
    """(N_RESAMPLES, n) array: how many times each participant is drawn in each resample."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_participants, size=(N_RESAMPLES, n_participants))
    weights = np.zeros((N_RESAMPLES, n_participants))
    np.add.at(weights, (np.arange(N_RESAMPLES)[:, None], draws), 1)
    return weights


def interval(df, target="y", pred="pred", seed=0):
    """95% intervals of the three metrics from resampling participants (not trials)."""
    sums = per_participant(df, target, pred)
    values = metrics_from_sums(participant_weights(len(sums), seed), sums)
    low, high = np.nanpercentile(values, [2.5, 97.5], axis=0)
    return {f"{m}_low": lo for m, lo in zip(METRICS, low)} | {f"{m}_high": hi for m, hi in zip(METRICS, high)}


def cross_val_predict(trials, predict, target, person_fold, unseen_videos=False):
    """Out-of-fold predictions: participant_id, y and pred for every test trial."""
    out = []
    for fold in sorted(person_fold.unique()):
        roles = fold_roles(trials, person_fold, fold, unseen_videos)
        train, test = trials[roles == "train"], trials[roles == "test"]
        out.append(pd.DataFrame({"participant_id": test["participant_id"], "y": test[target],
                                 "pred": predict(train, test, target)}))
    return pd.concat(out)


def shuffle_within(trials, target, rng):
    """Copy of the trials with the target permuted inside each participant."""
    shuffled = trials.copy()
    shuffled[target] = trials.groupby("participant_id")[target].transform(
        lambda x: rng.permutation(x.to_numpy()))
    return shuffled


def chance(trials, predict, target, person_fold, unseen_videos=False, seed=0):
    """Scores of N_SHUFFLES refits on ratings shuffled within participant (control (a))."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(N_SHUFFLES):
        shuffled = shuffle_within(trials, target, rng)
        rows.append(scores(cross_val_predict(shuffled, predict, target, person_fold, unseen_videos)))
    return pd.DataFrame(rows)[list(METRICS)]


def evaluate(trials, predict, target, person_fold, unseen_videos=False, with_chance=True):
    """One row: scores, participant-resampled intervals, and (optionally) chance mean and p.

    p = share of shuffles at least as good as the real score (higher r and R²,
    lower MAE). A metric that is undefined (NaN) gets no p.
    """
    oof = cross_val_predict(trials, predict, target, person_fold, unseen_videos)
    row = scores(oof) | interval(oof)
    if with_chance:
        row |= chance_columns(row, chance(trials, predict, target, person_fold, unseen_videos))
    return row


def chance_columns(row, null):
    """Chance mean and p of each metric, from the shuffle scores `null` (one row per shuffle)."""
    out = {}
    for m in METRICS:
        better = null[m] <= row[m] if m == "mae" else null[m] >= row[m]
        out[f"{m}_chance"] = null[m].mean()
        out[f"{m}_p"] = better.mean() if not np.isnan(row[m]) else np.nan
    return out
