"""D6 experiment B, step 2: EEG as a 62-channel Riemannian representation against physiology.

Same question and same protocol as d6_02_models.py (experiment A), with one change: the
"eeg" model uses the covariance matrix of the 62 EEG channels instead of 5 band powers.

    eeg         tangent-space vector of the 62x62 covariance matrix: 62 * 63 / 2 = 1953 numbers
    physio      the 5 physiology features of experiment A (ECG, GSR, respiration)
    both        the 1953 EEG numbers and the 5 physiology features together (fusion)
    video_mean  control, no signal (same as experiment A)

Reads out/d6_features.csv (d6_01_features.py) and out/d6b_covariances.npy (d6b_01_covariances.py).
The functions that score the models (metrics, bootstrap, video control) are those of
d6_02_models.py: GroupKFold with 5 folds over participants, R2 on all out-of-fold predictions,
95 % bootstrap over participants. The ridge is the same (median for NaN, RidgeCV, alpha chosen
inside the training fold) with a wider grid of alphas (ALPHAS below).

What is specific to experiment B:
- The tangent space is fitted INSIDE each fold, on the training covariance matrices only: its
  reference point is their Riemannian mean. The test matrices are projected on that point.
- After the projection, each of the 1953 numbers is z-scored within each participant, as the
  features of experiment A (a participant's own rows only, NaN ignored).
- A trial with no covariance matrix is dropped for ALL models, so that they use the same trials.
  The trial set can therefore be smaller than in experiment A, and the folds can differ a little.

Limits to write in the report (the first four come from experiment A):
- arousal_z uses the mean and standard deviation of ALL ratings of a participant.
- One person can have several participant ids. Not handled.
- RidgeCV picks alpha by leave-one-trial-out; the trials of a participant are not independent.
- The "both" model has 1953 EEG numbers for 5 physiology numbers and ONE ridge strength: the
  physiology numbers can be drowned. A "both" worse than "physio" is then an estimation error,
  not a proof of redundancy. Scaling the two blocks is a variant, not done here.
- The covariance matrices are "oas" shrunk because nearly every window has directions with no
  signal (average reference, ICA). The shrinkage fills these directions; the effect on the
  features is not measured. The number of such directions changes between sessions (2 to 29
  on the 20 local sessions).
- Window, frequency band and power normalisation: see d6b_01_covariances.py.

Run from the repository root:

    python d6b_02_models.py --features out/d6_features.csv --covariances out/d6b_covariances.npy --out-dir out
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pyriemann.tangentspace import TangentSpace
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline

from d6_02_models import MODELS, PHYSIO, TARGET, bootstrap, interval, metrics, video_mean_prediction
from d6b_01_covariances import index_path
from trials import KEY

# Experiment A's grid (4 values per decade, 1e-2 to 1e3) extended to 1e6: 1953 numbers need a
# stronger penalty than 5. On the 5 physiology numbers the choice is the same as in A.
ALPHAS = np.logspace(-2, 6, 33)
MIN_PARTICIPANTS = 5  # GroupKFold needs at least as many groups as folds


def make_ridge():
    """Median replaces NaN (fitted on the training fold only), then ridge with its own alpha."""
    return make_pipeline(SimpleImputer(strategy="median"), RidgeCV(alphas=ALPHAS))


def load(features_path, covariances_path):
    """Trials with a target, a recording and a covariance matrix; returns (table, covariances)."""
    table = pd.read_csv(features_path)
    missing = [c for c in [TARGET, "in_file", *KEY, *PHYSIO] if c not in table.columns]
    if missing:
        sys.exit(f"Columns not found in {features_path}: {missing}. Run d6_01_features.py again.")
    covs = np.load(covariances_path)
    keys = pd.read_csv(index_path(covariances_path))
    if len(covs) != len(table) or not keys.equals(table[KEY]):
        sys.exit("The covariance file and the feature table do not go together. Run d6b_01_covariances.py again.")
    keep = (table["in_file"] & table[TARGET].notna()).to_numpy()
    has_cov = np.isfinite(covs).all(axis=(1, 2))
    print(f"{int(keep.sum())} labelled trials in a file, {int((keep & ~has_cov).sum())} of them without a covariance matrix (dropped).")
    keep = keep & has_cov
    return table[keep].reset_index(drop=True), covs[keep]


def zscore_by_participant(values, participants):
    """z-score of every column within each participant (ddof 1); NaN if the std is 0 or the participant has one trial."""
    out = np.full(values.shape, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        for person in np.unique(participants):
            rows = participants == person
            if rows.sum() < 2:
                continue
            std = values[rows].std(axis=0, ddof=1)
            out[rows] = (values[rows] - values[rows].mean(axis=0)) / np.where(std > 0, std, np.nan)
    return out


def cross_validate(table, covs, n_folds):
    """Out-of-fold predictions of every model. Returns (predictions, one row per fold)."""
    groups = table["participant_id"]
    pred = pd.DataFrame({"participant_id": groups, "y": table[TARGET]})
    folds = []
    for fold, (train_idx, test_idx) in enumerate(GroupKFold(n_splits=n_folds).split(table, groups=groups)):
        began = time.time()
        train, test = table.iloc[train_idx], table.iloc[test_idx]
        assert set(train["participant_id"]).isdisjoint(test["participant_id"])  # no participant in both
        space = TangentSpace(metric="riemann").fit(covs[train_idx])  # reference point: training matrices only
        eeg_train = zscore_by_participant(space.transform(covs[train_idx]), train["participant_id"].to_numpy())
        eeg_test = zscore_by_participant(space.transform(covs[test_idx]), test["participant_id"].to_numpy())
        physio_train, physio_test = train[PHYSIO].to_numpy(), test[PHYSIO].to_numpy()
        inputs = {
            "eeg": (eeg_train, eeg_test),
            "physio": (physio_train, physio_test),
            "both": (np.hstack([eeg_train, physio_train]), np.hstack([eeg_test, physio_test])),
        }
        row = {"fold": fold, "test_participants": ",".join(sorted(test["participant_id"].unique())), "n_test": len(test)}
        for name, (x_train, x_test) in inputs.items():
            model = make_ridge().fit(x_train, train[TARGET])
            pred.loc[test.index, name] = model.predict(x_test)
            row[f"alpha_{name}"] = model[-1].alpha_
        pred.loc[test.index, "video_mean"], row["video_known_share"] = video_mean_prediction(train, test)
        row["seconds"] = round(time.time() - began, 1)
        print(f"fold {fold + 1}/{n_folds} done in {row['seconds']} s", flush=True)
        folds.append(row)
    return pred, pd.DataFrame(folds)


def run(features_path, covariances_path, out_dir, folds=5, n_boot=2000, seed=0):
    """Fit and score the four predictors, print the report and save the three result files."""
    table, covs = load(features_path, covariances_path)
    n_people = table["participant_id"].nunique()
    if n_people < max(folds, MIN_PARTICIPANTS):
        raise ValueError(f"Only {n_people} participants for {folds} folds: too few.")
    print(f"{len(table)} trials, {n_people} participants, {folds} folds, "
          f"{covs.shape[1]} channels -> {covs.shape[1] * (covs.shape[1] + 1) // 2} tangent-space numbers")
    print("Share of NaN per physiology feature (replaced by the training median):")
    print(table[PHYSIO].isna().mean().round(3).to_string())

    pred, fold_table = cross_validate(table, covs, folds)
    result = metrics(pred)
    draws, best_single = bootstrap(pred, n_boot, seed)
    for name in MODELS:
        result.loc[name, ["R2_low", "R2_high"]] = interval(draws[name])

    print("\nFolds (alpha = ridge strength chosen inside the fold):")
    print(fold_table.round(3).to_string(index=False))
    alpha_columns = [c for c in fold_table.columns if c.startswith("alpha_")]
    if (fold_table[alpha_columns].to_numpy() >= ALPHAS.max()).any():
        print(f"Note: an alpha is at the top of the grid ({ALPHAS.max():g}): the model keeps almost no signal.")
    print("\nOut-of-fold results (R2 interval: 95 % bootstrap over participants):")
    print(result.round(3).to_string())
    low, high = interval(draws["both_minus_best"])
    delta = result.loc["both", "R2"] - result.loc[best_single, "R2"]
    print(f"\nFusion minus best single modality ({best_single}): {delta:+.3f}, 95 % interval [{low:+.3f}, {high:+.3f}]")

    if min(result.loc["eeg", "R2_low"], result.loc["physio", "R2_low"]) <= 0:
        print("Reading: a modality alone is not clearly above 0 (its interval includes 0 or less)")
        print("         -> no conclusion on redundancy or complementarity.")
    elif low > 0:
        print("Reading: fusion is better than the best single modality -> complementary information.")
    elif delta >= 0:
        print("Reading: fusion is about equal to the best single modality -> redundant information.")
    else:
        print("Reading: fusion is worse than the best single modality -> estimation error, not a proof of redundancy.")
    if n_people < 20:
        print(f"Warning: {n_people} participants only. Use this to test the pipeline, not to conclude.")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_dir / "d6b_results.csv")
    pred.to_csv(out_dir / "d6b_predictions.csv", index=False)
    fold_table.to_csv(out_dir / "d6b_folds.csv", index=False)
    print(f"\nSaved: {out_dir / 'd6b_results.csv'}, {out_dir / 'd6b_predictions.csv'}, {out_dir / 'd6b_folds.csv'}")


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
