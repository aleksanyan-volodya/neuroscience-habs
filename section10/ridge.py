"""The ridge of baselines.ridge_predict, solved for many targets at once.

Same model and penalty choice (ALPHAS, inner GroupKFold by participant, lowest
mean squared error), but every column of Y gets its own penalty from one
eigendecomposition per fold. This makes the 1,000 refits of the shuffle chance
level (evaluate.chance) one solve instead of 1,000. Missing feature values are
replaced by the median of the training fold (evaluation rules, part 4).
tests/test_section10.py checks both functions against baselines.py and evaluate.py.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import evaluate
from baselines import ALPHAS, INNER_FOLDS
from splits import fold_roles


def ridge_all_alphas(X, Y, X_test):
    """Ridge with intercept for each alpha and each column of Y: array (alphas, test rows, columns)."""
    mean_x, mean_y = X.mean(axis=0), Y.mean(axis=0)
    centred = X - mean_x
    eigenvalues, V = np.linalg.eigh(centred.T @ centred)
    projected_y = V.T @ (centred.T @ (Y - mean_y))
    projected_test = (X_test - mean_x) @ V
    return np.stack([projected_test @ (projected_y / (eigenvalues + a)[:, None]) for a in ALPHAS]) + mean_y


def ridge_each_x(X, Y, X_test):
    """As ridge_all_alphas, but column k of Y has its own features X[:, :, k] (few features).

    Used for the second ridge of C2 under shuffles: each shuffle has its own opinions.
    """
    mean_x, mean_y = X.mean(axis=0), Y.mean(axis=0)
    centred = X - mean_x
    gram = np.einsum("nfk,ngk->kfg", centred, centred)
    cross = np.einsum("nfk,nk->kf", centred, Y - mean_y)
    eye = np.eye(X.shape[1])
    weights = [np.linalg.solve(gram + a * eye, cross[..., None])[..., 0] for a in ALPHAS]
    return np.stack([np.einsum("nfk,kf->nk", X_test - mean_x, w) for w in weights]) + mean_y


def ridge_many(X, Y, groups, X_test, solve=ridge_all_alphas):
    """Predictions (test rows, columns of Y); each column's penalty from the inner grouped CV."""
    errors = np.zeros((len(ALPHAS), Y.shape[1]))
    for fit, check in GroupKFold(INNER_FOLDS).split(X, groups=groups):
        errors += ((solve(X[fit], Y[fit], X[check]) - Y[check]) ** 2).mean(axis=1)
    best = errors.argmin(axis=0)
    return solve(X, Y, X_test)[best, :, np.arange(Y.shape[1])].T


def filled(train, test, columns):
    """Feature arrays of train and test, missing values = median of the training fold."""
    fill = train[columns].median()
    return train[columns].fillna(fill).to_numpy(float), test[columns].fillna(fill).to_numpy(float)


def ridge_on(columns):
    """Predictor for evaluate.py: ridge on these columns."""
    def predict(train, test, target):
        X, X_test = filled(train, test, columns)
        return ridge_many(X, train[[target]].to_numpy(float), train["participant_id"], X_test)[:, 0]
    return predict


def ridge_chance(trials, columns, target, person_fold, seed=0):
    """evaluate.chance(trials, ridge_on(columns), ...) for unseen participants, in one solve per fold."""
    rng = np.random.default_rng(seed)
    labels = trials[["participant_id", target]]
    Y = np.column_stack([evaluate.shuffle_within(labels, target, rng)[target]
                         for _ in range(evaluate.N_SHUFFLES)])
    pred = np.full_like(Y, np.nan)
    for fold in sorted(person_fold.unique()):
        roles = fold_roles(trials, person_fold, fold).to_numpy()
        train, test = roles == "train", roles == "test"
        X, X_test = filled(trials[train], trials[test], columns)
        pred[test] = ridge_many(X, Y[train], trials.loc[train, "participant_id"], X_test)
    people = trials["participant_id"].to_numpy()
    rows = [evaluate.scores(pd.DataFrame({"participant_id": people, "y": Y[:, k], "pred": pred[:, k]}))
            for k in range(Y.shape[1])]
    return pd.DataFrame(rows)[list(evaluate.METRICS)]
