"""The signals together (C1-C3), from each signal's out-of-fold "opinion".

C1: a signal's opinion on a test trial is its ridge prediction from a model that never saw
that participant. C2: a second ridge on the opinions of a subset of signals; nested, so the
second ridge of outer fold k learns from opinions that are themselves out-of-fold inside
fold k's training participants. C3: each signal alone, the loss when it is removed, and its
Shapley value, all with the same participant resamples (paired).
"""

from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd

from baselines import ridge_predict
from evaluate import cross_val_predict, interval, metrics_from_sums, participant_weights, per_participant, scores
from section10.ridge import ridge_on
from splits import fold_roles, participant_folds


def subsets(signals):
    """All non-empty subsets, as names like 'EEG+GSR', in the order of `signals`."""
    return ["+".join(s) for k in range(1, len(signals) + 1) for s in combinations(signals, k)]


def stacked_predictions(trials, columns, target, person_fold):
    """Per test trial: y, each signal's opinion (C1, column '<signal> opinion') and every
    subset's prediction (C2, column 'EEG+GSR' etc.; a single signal's subset is the second
    ridge on its opinion alone). columns = {signal: feature columns}. Unseen participants only.
    """
    out = []
    for fold in sorted(person_fold.unique()):
        roles = fold_roles(trials, person_fold, fold)
        train, test = trials[roles == "train"], trials[roles == "test"]
        inner = participant_folds(train["participant_id"].unique(), 5, seed=0)
        train_op = train[["participant_id", target]].copy()
        test_op = test[["participant_id", "video", target]].copy()
        for signal, cols in columns.items():
            train_op[signal] = cross_val_predict(train, ridge_on(cols), target, inner)["pred"]
            test_op[signal] = ridge_on(cols)(train, test, target)
        # a separate frame: a single-signal subset has its signal's name and must not
        # overwrite the raw opinion that the larger subsets take as input
        pred = test_op.rename(columns={signal: f"{signal} opinion" for signal in columns})
        for name in subsets(list(columns)):
            pred[name] = ridge_predict(train_op, test_op, target, name.split("+"))
        out.append(pred)
    return pd.concat(out).rename(columns={target: "y"})


def resampled_r(pred, names, seed=0):
    """Within-participant r of each subset: row 0 observed, rows 1.. participant resamples."""
    n = pred["participant_id"].nunique()
    weights = np.vstack([np.ones(n), participant_weights(n, seed)])
    return pd.DataFrame({name: metrics_from_sums(weights, per_participant(pred, "y", name))[:, 0]
                         for name in names})


def contributions(r, signals):
    """C3 per signal (rows 0 / resamples as in `r`); the empty set scores 0."""
    def value(members):
        name = "+".join(s for s in signals if s in members)
        return r[name] if name else 0.0
    n, full = len(signals), set(signals)
    out = {}
    for s in signals:
        others = [x for x in signals if x != s]
        shapley = sum(factorial(k) * factorial(n - k - 1) / factorial(n) * (value(set(S) | {s}) - value(set(S)))
                      for k in range(n) for S in combinations(others, k))
        out[s] = pd.DataFrame({"alone": value({s}), "loss_when_removed": value(full) - value(full - {s}),
                               "shapley": shapley})
    return out


def summary(values):
    """Observed value (row 0) and the 95% participant-resampled interval (rows 1..)."""
    return {"value": values.iloc[0], "low": np.nanpercentile(values.iloc[1:], 2.5),
            "high": np.nanpercentile(values.iloc[1:], 97.5)}


def all_against_best(r, signals):
    """Main test C: all signals minus the best single one (chosen on the observed scores).

    One-sided p = share of participant resamples where the difference is <= 0.
    """
    best = max(signals, key=lambda s: r[s].iloc[0])
    difference = r["+".join(signals)] - r[best]
    return {"best_single": best} | summary(difference) | {"p": float((difference.iloc[1:] <= 0).mean())}


def c_tables(pred, signals):
    """Rows of the results tables: C2 (score and interval of every subset), C3 and main test C."""
    names = subsets(signals)
    rows = [{"analysis": "C2 subset", "signal": name, "n_features": name.count("+") + 1}
            | scores(pred, "y", name) | interval(pred, "y", name) for name in names]
    r = resampled_r(pred, names)
    parts = [{"signal": s, "measure": m} | summary(values[m])
             for s, values in contributions(r, signals).items() for m in values]
    parts.append({"signal": "all against best single", "measure": "r_within difference"}
                 | all_against_best(r, signals))
    return rows, parts
