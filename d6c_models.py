"""D6 experiment C: experiments A and B again, with the three corrections of 23 Nov 2026.

Same question (are EEG and physiology redundant or complementary for arousal_z?) and same
features as experiments A (d6_02_models.py) and B (d6b_02_models.py). Three changes only:

1. Ridge strength chosen by an INNER GroupKFold over the training participants (nested
   cross-validation). A and B used RidgeCV, which leaves out one trial: the other trials of the
   same participant stayed in its training part.
2. Fusion with ONE PENALTY PER BLOCK: |y - XE bE - XP bP|^2 + lam_eeg |bE|^2 + lam_physio |bP|^2.
   In B, one alpha for 1953 EEG numbers and 5 physiology numbers drowned the physiology.
   The fusion with one shared penalty is kept too ("*_both_1"), to see what each change does.
3. A and B use EXACTLY the same trials (a trial with no covariance matrix is dropped from both)
   and the same outer folds.

Models (all predict arousal_z, out of fold, on participants the model never saw):
    a_eeg      5 EEG band-power features (experiment A)
    physio     5 physiology features (the same for A and B)
    a_both_1   a_eeg + physio, one shared penalty
    a_both_2   a_eeg + physio, one penalty per block
    b_eeg      1953 tangent-space numbers of the 62x62 EEG covariance (experiment B)
    b_both_1   b_eeg + physio, one shared penalty
    b_both_2   b_eeg + physio, one penalty per block
    video_mean control, no signal (same as A and B)

How the ridge is computed (class TwoBlockRidge):
- On each training set: median of each column for NaN, then mean and standard deviation of each
  column, all from the training rows only. Test rows get the same values. The penalties apply to
  these standardised columns. y is centred on its training mean (the intercept is not penalised).
- XE'XE is split once into eigenvalues and eigenvectors; the physiology block is solved through
  its Schur complement. Every pair of penalties then costs only small products, so a full grid
  of pairs is cheap even with 1953 EEG numbers. A tiny JITTER is added to the diagonal.
- tests/test_d6c_models.py checks the result against sklearn's Ridge.

Tangent space (b_*): the reference point is fitted on the training matrices of each OUTER fold.
With INNER_TANGENT_REFIT = True it is fitted again inside each inner fold, on the inner training
matrices only (strict, slower). With False, the inner folds use the outer reference point: it
uses the matrices of the inner validation participants, never their ratings.

Limits that do not change (see d6_02_models.py and d6b_02_models.py): arousal_z and the features
are z-scored within each participant over all of his trials (no ratings for the features);
"oas" covariances; window 0-10 s; one person can have several participant ids.

Run from the repository root:

    python d6c_models.py --features out/d6_features.csv --covariances out/d6b_covariances.npy --out-dir out
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from pyriemann.tangentspace import TangentSpace
from sklearn.model_selection import GroupKFold

from d6_02_models import EEG, PHYSIO, TARGET, interval, r2, video_mean_prediction
from d6b_02_models import load, zscore_by_participant

PENALTIES = np.logspace(-2, 7, 37)  # 4 values per decade; the same grid for every block and model
INNER_FOLDS = 5
INNER_TANGENT_REFIT = True
JITTER = 1e-10  # times the number of training rows, added to the diagonal for numerical safety
MIN_PARTICIPANTS = 7  # 5 outer folds; each training part (at least 5 participants) is split again in 5 inner folds

MODELS = ["a_eeg", "physio", "a_both_1", "a_both_2", "b_eeg", "b_both_1", "b_both_2", "video_mean"]
EXPERIMENTS = {"a": ("a_eeg", "a_both_1", "a_both_2"), "b": ("b_eeg", "b_both_1", "b_both_2")}


class Prep:
    """Median for NaN, then standardisation; every value is learnt on the rows given to __init__."""

    def __init__(self, x):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a column with only NaN
            median = np.nanmedian(x, axis=0)
        self.median = np.where(np.isfinite(median), median, 0.0)
        filled = np.where(np.isnan(x), self.median, x)
        self.mean = filled.mean(axis=0)
        std = filled.std(axis=0)
        self.scale = np.where(std > 0, std, 1.0)  # a constant column becomes 0 everywhere

    def __call__(self, x):
        return (np.where(np.isnan(x), self.median, x) - self.mean) / self.scale


class TwoBlockRidge:
    """Ridge with one penalty for the EEG block and one for the physiology block.

    Fitted once on a training set (xe, xp, y). Then:
    - sse_grids(...) gives the squared error on validation rows for every penalty (pair);
    - predict(...) gives the predictions of one model for chosen penalties.
    """

    def __init__(self, xe, xp, y):
        self.prep_e, self.prep_p = Prep(xe), Prep(xp)
        ze, zp = self.prep_e(xe), self.prep_p(xp)
        self.y_mean = float(np.mean(y))
        yc = np.asarray(y, dtype=float) - self.y_mean
        self.jitter = JITTER * len(yc)
        s, self.v = np.linalg.eigh(ze.T @ ze)
        self.s = np.clip(s, 0.0, None)  # tiny negative values are rounding errors
        self.w = self.v.T @ (ze.T @ zp)  # (n EEG, n physio)
        self.u = self.v.T @ (ze.T @ yc)
        self.gpp = zp.T @ zp
        self.bp = zp.T @ yc
        self.eye_p = np.eye(zp.shape[1])

    def _eeg_part(self, lam_e):
        d = 1.0 / (self.s + lam_e + self.jitter)
        return d, self.w.T @ (d[:, None] * self.w), self.w.T @ (d * self.u)

    def coefficients(self, model, lam_e=None, lam_p=None):
        """(beta_eeg, beta_physio) on the standardised columns; model is "eeg", "physio" or "both"."""
        if model == "physio":
            beta_p = np.linalg.solve(self.gpp + (lam_p + self.jitter) * self.eye_p, self.bp)
            return np.zeros(len(self.s)), beta_p
        d, m, r0 = self._eeg_part(lam_e)
        if model == "eeg":
            return self.v @ (d * self.u), np.zeros(len(self.bp))
        beta_p = np.linalg.solve(self.gpp + (lam_p + self.jitter) * self.eye_p - m, self.bp - r0)
        return self.v @ (d * (self.u - self.w @ beta_p)), beta_p

    def predict(self, xe, xp, model, lam_e=None, lam_p=None):
        beta_e, beta_p = self.coefficients(model, lam_e, lam_p)
        return self.y_mean + self.prep_e(xe) @ beta_e + self.prep_p(xp) @ beta_p

    def sse_grids(self, xe, xp, y):
        """Sum of squared errors on (xe, xp, y): eeg (one per penalty), physio (idem), both (pairs)."""
        ze, zp = self.prep_e(xe), self.prep_p(xp)
        yc = np.asarray(y, dtype=float) - self.y_mean
        zv = ze @ self.v
        n = len(PENALTIES)
        eeg, both = np.empty(n), np.empty((n, n))
        lam_p_eye = (PENALTIES + self.jitter)[:, None, None] * self.eye_p  # (n, n physio, n physio)
        for i, lam_e in enumerate(PENALTIES):
            d, m, r0 = self._eeg_part(lam_e)
            p0 = zv @ (d * self.u)  # EEG-only prediction (centred)
            p1 = zv @ (d[:, None] * self.w)
            eeg[i] = np.sum((yc - p0) ** 2)
            beta_p = np.linalg.solve(self.gpp - m + lam_p_eye, np.broadcast_to(self.bp - r0, (n, len(self.bp)))[..., None])[..., 0]
            pred = p0[:, None] + (zp - p1) @ beta_p.T  # (rows, n)
            both[i] = np.sum((yc[:, None] - pred) ** 2, axis=0)
        beta_p = np.linalg.solve(self.gpp + lam_p_eye, np.broadcast_to(self.bp, (n, len(self.bp)))[..., None])[..., 0]
        physio = np.sum((yc[:, None] - zp @ beta_p.T) ** 2, axis=0)
        return {"eeg": eeg, "physio": physio, "both": both}


def tangent(covs_fit, covs_list, groups_list):
    """Tangent-space numbers of each array in covs_list, reference point fitted on covs_fit,
    then z-scored within each participant (as in d6b_02_models.py)."""
    space = TangentSpace(metric="riemann").fit(covs_fit)
    return [zscore_by_participant(space.transform(c), g) for c, g in zip(covs_list, groups_list)]


def choose(grids):
    """Penalties with the smallest validation error, summed over the inner folds."""
    eeg, physio, both = grids["eeg"], grids["physio"], grids["both"]
    i, j = np.unravel_index(np.argmin(both), both.shape)
    k = int(np.argmin(np.diag(both)))
    return {
        "eeg": (PENALTIES[np.argmin(eeg)], None),
        "physio": (None, PENALTIES[np.argmin(physio)]),
        "both_1": (PENALTIES[k], PENALTIES[k]),
        "both_2": (PENALTIES[i], PENALTIES[j]),
    }


def inner_search(xe, xp, y, groups, covs=None):
    """Summed validation errors over the inner GroupKFold. covs: B (tangent space computed here)."""
    total = None
    for fit_idx, val_idx in GroupKFold(n_splits=INNER_FOLDS).split(xp, groups=groups):
        assert set(groups[fit_idx]).isdisjoint(groups[val_idx])
        if covs is not None and INNER_TANGENT_REFIT:
            xe_fit, xe_val = tangent(covs[fit_idx], [covs[fit_idx], covs[val_idx]], [groups[fit_idx], groups[val_idx]])
        else:
            xe_fit, xe_val = xe[fit_idx], xe[val_idx]
        grids = TwoBlockRidge(xe_fit, xp[fit_idx], y[fit_idx]).sse_grids(xe_val, xp[val_idx], y[val_idx])
        total = grids if total is None else {k: total[k] + grids[k] for k in total}
    return total


def penalty_columns(name, lam_e, lam_p):
    """Fold-table columns of the penalties a model uses (an EEG-only model has no physiology penalty)."""
    cols = {}
    if lam_e is not None:
        cols[f"lam_eeg_{name}"] = lam_e
    if lam_p is not None:
        cols[f"lam_physio_{name}"] = lam_p
    return cols


def cross_validate(table, covs, n_folds):
    """Out-of-fold predictions of every model. Returns (predictions, one row per fold)."""
    groups = table["participant_id"].to_numpy()
    y = table[TARGET].to_numpy(dtype=float)
    xa, xp = table[EEG].to_numpy(dtype=float), table[PHYSIO].to_numpy(dtype=float)
    pred = pd.DataFrame({"participant_id": groups, "y": y})
    folds = []
    for fold, (train_idx, test_idx) in enumerate(GroupKFold(n_splits=n_folds).split(table, groups=groups)):
        began = time.time()
        assert set(groups[train_idx]).isdisjoint(groups[test_idx])  # no participant in both
        g_train, y_train = groups[train_idx], y[train_idx]
        row = {"fold": fold, "test_participants": ",".join(sorted(set(groups[test_idx]))), "n_test": len(test_idx)}

        # experiment A (and the physiology model, shared with B)
        chosen = choose(inner_search(xa[train_idx], xp[train_idx], y_train, g_train))
        ridge = TwoBlockRidge(xa[train_idx], xp[train_idx], y_train)
        for name, model in [("a_eeg", "eeg"), ("physio", "physio"), ("a_both_1", "both"), ("a_both_2", "both")]:
            key = model if name in ("a_eeg", "physio") else name[2:]
            lam_e, lam_p = chosen[key]
            pred.loc[test_idx, name] = ridge.predict(xa[test_idx], xp[test_idx], model, lam_e, lam_p)
            row.update(penalty_columns(name, lam_e, lam_p))

        # experiment B
        xb_train, xb_test = tangent(covs[train_idx], [covs[train_idx], covs[test_idx]], [g_train, groups[test_idx]])
        chosen = choose(inner_search(xb_train, xp[train_idx], y_train, g_train, covs[train_idx]))
        ridge = TwoBlockRidge(xb_train, xp[train_idx], y_train)
        for name, model, key in [("b_eeg", "eeg", "eeg"), ("b_both_1", "both", "both_1"), ("b_both_2", "both", "both_2")]:
            lam_e, lam_p = chosen[key]
            pred.loc[test_idx, name] = ridge.predict(xb_test, xp[test_idx], model, lam_e, lam_p)
            row.update(penalty_columns(name, lam_e, lam_p))

        pred.loc[test_idx, "video_mean"], row["video_known_share"] = video_mean_prediction(
            table.iloc[train_idx], table.iloc[test_idx])
        row["seconds"] = round(time.time() - began, 1)
        print(f"fold {fold + 1}/{n_folds} done in {row['seconds']} s", flush=True)
        folds.append(row)
    return pred, pd.DataFrame(folds)


def metrics(pred):
    rows = []
    for name in MODELS:
        err = pred["y"] - pred[name]
        rows.append({"model": name, "R2": r2(pred["y"].to_numpy(), pred[name].to_numpy()),
                     "MAE": err.abs().mean(), "RMSE": float(np.sqrt((err ** 2).mean()))})
    return pd.DataFrame(rows).set_index("model")


def bootstrap(pred, n_boot, seed):
    """R2 of every model on resampled participants (as d6_02_models.bootstrap, for MODELS)."""
    rng = np.random.default_rng(seed)
    ids = pred["participant_id"].unique()
    by = pred.groupby("participant_id")
    stats = pd.DataFrame({"n": by.size(), "sy": by["y"].sum(), "syy": (pred["y"] ** 2).groupby(pred["participant_id"]).sum()})
    for name in MODELS:
        stats[name] = ((pred["y"] - pred[name]) ** 2).groupby(pred["participant_id"]).sum()
    stats = stats.loc[ids].to_numpy()
    columns = ["n", "sy", "syy", *MODELS]
    draws = np.empty((n_boot, len(MODELS)))
    for b in range(n_boot):
        s = stats[rng.integers(0, len(ids), len(ids))].sum(axis=0)
        total = s[2] - s[1] ** 2 / s[0]
        draws[b] = 1.0 - s[3:] / total
    assert columns[3:] == MODELS
    return pd.DataFrame(draws, columns=MODELS)


def report(result, draws, fold_table, n_people):
    print("\nFolds (penalties chosen by the inner GroupKFold):")
    print(fold_table.to_string(index=False))
    lam_columns = [c for c in fold_table.columns if c.startswith("lam_")]
    values = fold_table[lam_columns].to_numpy(dtype=float)
    if np.any(np.isin(values[np.isfinite(values)], [PENALTIES.min(), PENALTIES.max()])):
        print(f"Note: a penalty is at the edge of the grid ({PENALTIES.min():g} or {PENALTIES.max():g}).")
    print("\nOut-of-fold results (R2 interval: 95 % bootstrap over participants):")
    print(result.round(3).to_string())
    for exp, (eeg, both_1, both_2) in EXPERIMENTS.items():
        best = max([eeg, "physio"], key=lambda m: result.loc[m, "R2"])
        print(f"\nExperiment {exp.upper()} (best single modality: {best})")
        for both in (both_1, both_2):
            low, high = interval(draws[both] - draws[best])
            print(f"  {both} minus {best}: {result.loc[both, 'R2'] - result.loc[best, 'R2']:+.3f}, "
                  f"95 % interval [{low:+.3f}, {high:+.3f}]")
        low, high = interval(draws[both_2] - draws[best])
        delta = result.loc[both_2, "R2"] - result.loc[best, "R2"]
        if min(result.loc[eeg, "R2_low"], result.loc["physio", "R2_low"]) <= 0:
            print("  Reading: a modality alone is not clearly above 0 -> no conclusion on redundancy or complementarity.")
        elif low > 0:
            print(f"  Reading ({both_2}): fusion better than the best single modality -> complementary information.")
        elif delta >= 0:
            print(f"  Reading ({both_2}): fusion about equal to the best single modality -> redundant information.")
        else:
            print(f"  Reading ({both_2}): fusion worse than the best single modality -> estimation error.")
    low, high = interval(draws["b_eeg"] - draws["a_eeg"])
    print(f"\nb_eeg minus a_eeg: {result.loc['b_eeg', 'R2'] - result.loc['a_eeg', 'R2']:+.3f}, "
          f"95 % interval [{low:+.3f}, {high:+.3f}]")
    if n_people < 20:
        print(f"Warning: {n_people} participants only. Use this to test the pipeline, not to conclude.")


def run(features_path, covariances_path, out_dir, folds=5, n_boot=2000, seed=0):
    """Fit and score the eight predictors, print the report and save the three result files."""
    began = time.time()
    table, covs = load(features_path, covariances_path)  # same trials for A and B
    n_people = table["participant_id"].nunique()
    if n_people < max(folds, MIN_PARTICIPANTS):
        raise ValueError(f"Only {n_people} participants for {folds} outer and {INNER_FOLDS} inner folds: too few.")
    print(f"{len(table)} trials, {n_people} participants, {folds} outer x {INNER_FOLDS} inner folds, "
          f"{len(PENALTIES)} penalties per block ({PENALTIES.min():g} to {PENALTIES.max():g}), "
          f"INNER_TANGENT_REFIT = {INNER_TANGENT_REFIT}")

    pred, fold_table = cross_validate(table, covs, folds)
    result = metrics(pred)
    draws = bootstrap(pred, n_boot, seed)
    for name in MODELS:
        result.loc[name, ["R2_low", "R2_high"]] = interval(draws[name])
    report(result, draws, fold_table, n_people)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_dir / "d6c_results.csv")
    pred.to_csv(out_dir / "d6c_predictions.csv", index=False)
    fold_table.to_csv(out_dir / "d6c_folds.csv", index=False)
    print(f"\nSaved: {out_dir / 'd6c_results.csv'}, {out_dir / 'd6c_predictions.csv'}, "
          f"{out_dir / 'd6c_folds.csv'} ({time.time() - began:.0f} s)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, default=Path("out") / "d6_features.csv")
    parser.add_argument("--covariances", type=Path, default=Path("out") / "d6b_covariances.npy")
    parser.add_argument("--out-dir", type=Path, default=Path("out"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        run(args.features, args.covariances, args.out_dir, args.folds, args.n_boot, args.seed)
    except ValueError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
