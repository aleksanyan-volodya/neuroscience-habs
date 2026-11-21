"""D6 step 2: are EEG and physiology redundant or complementary for the arousal?

Reads out/d6_features.csv (made by d6_01_features.py) and fits four predictors of
`arousal_z` (the arousal rating, z-scored within each participant):

    eeg         the 5 EEG features         (columns ending in _z)
    physio      the 5 physiology features  (ECG, GSR, respiration)
    both        the 10 features together   (fusion)
    video_mean  control, no signal: mean arousal_z of the same video in the
                training participants (the global training mean if the video is new)

Decisions of 21 Nov 2026 (see claude/plan_redondance_2026-11-21.md):
- Ridge regression; the strength alpha is chosen inside each training fold (RidgeCV).
- GroupKFold, 5 folds, groups = participants: a test fold holds participants that
  the model never saw.
- A missing feature (NaN) is replaced by the median of the training fold only.
- Main metric R2; secondary MAE and RMSE. R2 is computed on all out-of-fold
  predictions together. R2 < 0 means worse than predicting the mean.
- 95 % intervals: bootstrap over participants (whole participants are resampled).

Limits to write in the report:
- arousal_z uses the mean and standard deviation of ALL ratings of a participant,
  also of a test participant (see d6_01_features.py).
- One person can have several participant ids: a person can be in the training
  and in the test fold. Not handled.
- RidgeCV picks alpha by leave-one-trial-out inside the training fold. It never
  sees the test fold, but its trials of one participant are not independent.
- With few participants (9 on a laptop) a test fold holds 1 or 2 participants:
  use the result to test the pipeline, not to conclude.

How to read the result (also printed):
- Each modality alone must be clearly above 0 (lower end of its 95 % interval > 0),
  else no conclusion. This is stricter than "R2 > 0" in the plan: a small positive R2
  with an interval that includes 0 is not a signal.
- fusion > best single modality, interval of the difference above 0: complementary.
- fusion about equal to the best single: redundant (only if both singles have R2 > 0).
- fusion < best single: estimation error (too many features, noise), not a proof of redundancy.

Run from the repository root:

    python d6_02_models.py --features out/d6_features.csv --out-dir out
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline

TARGET = "arousal_z"
EEG = ["eeg_alpha_log_z", "eeg_theta_log_z", "eeg_beta_log_z", "eeg_alpha_theta_log_z", "eeg_beta_alpha_log_z"]
PHYSIO = ["ecg_hr_z", "gsr_scl_mean_z", "gsr_scl_slope_z", "resp_rate_z", "resp_amp_z"]
FEATURE_SETS = {"eeg": EEG, "physio": PHYSIO, "both": EEG + PHYSIO}
MODELS = [*FEATURE_SETS, "video_mean"]
ALPHAS = np.logspace(-2, 3, 21)
MIN_PARTICIPANTS = 5  # GroupKFold needs at least as many groups as folds


def load(path):
    """Trials with a target and a recording; checks that the columns exist."""
    table = pd.read_csv(path)
    missing = [c for c in [TARGET, "participant_id", "video", "in_file", *EEG, *PHYSIO] if c not in table.columns]
    if missing:
        sys.exit(f"Columns not found in {path}: {missing}. Run d6_01_features.py again.")
    table = table[table["in_file"] & table[TARGET].notna()].reset_index(drop=True)
    return table


def make_ridge():
    """Median replaces NaN (fitted on the training fold only), then ridge with its own alpha."""
    return make_pipeline(SimpleImputer(strategy="median"), RidgeCV(alphas=ALPHAS))


def video_mean_prediction(train, test):
    """Mean target of each test video in the training trials; the training mean if the video is new."""
    by_video = train.groupby("video")[TARGET].mean()
    known = test["video"].isin(by_video.index)
    pred = test["video"].map(by_video).fillna(train[TARGET].mean())
    return pred.to_numpy(), float(known.mean())


def cross_validate(table, n_folds):
    """Out-of-fold predictions of every model. Returns (predictions, one row per fold)."""
    groups = table["participant_id"]
    pred = pd.DataFrame({"participant_id": groups, "y": table[TARGET]})
    folds = []
    for fold, (train_idx, test_idx) in enumerate(GroupKFold(n_splits=n_folds).split(table, groups=groups)):
        train, test = table.iloc[train_idx], table.iloc[test_idx]
        assert set(train["participant_id"]).isdisjoint(test["participant_id"])  # no participant in both
        row = {"fold": fold, "test_participants": ",".join(sorted(test["participant_id"].unique())), "n_test": len(test)}
        for name, columns in FEATURE_SETS.items():
            model = make_ridge().fit(train[columns], train[TARGET])
            pred.loc[test.index, name] = model.predict(test[columns])
            row[f"alpha_{name}"] = model[-1].alpha_
        pred.loc[test.index, "video_mean"], row["video_known_share"] = video_mean_prediction(train, test)
        folds.append(row)
    return pred, pd.DataFrame(folds)


def r2(y, p):
    return 1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def metrics(pred):
    rows = []
    for name in MODELS:
        err = pred["y"] - pred[name]
        rows.append({"model": name, "R2": r2(pred["y"].to_numpy(), pred[name].to_numpy()),
                     "MAE": err.abs().mean(), "RMSE": float(np.sqrt((err**2).mean()))})
    return pd.DataFrame(rows).set_index("model")


def bootstrap(pred, n_boot, seed):
    """R2 of every model, and of fusion minus the best single modality, on resampled participants."""
    rng = np.random.default_rng(seed)
    ids = pred["participant_id"].unique()
    # per participant: n, sum y, sum y^2, sum of squared errors of every model
    stats = pd.DataFrame({"n": pred.groupby("participant_id").size(),
                          "sy": pred.groupby("participant_id")["y"].sum(),
                          "syy": (pred["y"] ** 2).groupby(pred["participant_id"]).sum()})
    for name in MODELS:
        stats[name] = ((pred["y"] - pred[name]) ** 2).groupby(pred["participant_id"]).sum()
    stats = stats.loc[ids]
    best_single = max(["eeg", "physio"], key=lambda m: r2(pred["y"].to_numpy(), pred[m].to_numpy()))
    draws = {name: [] for name in MODELS}
    for _ in range(n_boot):
        pick = rng.integers(0, len(ids), len(ids))
        s = stats.iloc[pick].sum()
        total = s["syy"] - s["sy"] ** 2 / s["n"]
        for name in MODELS:
            draws[name].append(1.0 - s[name] / total)
    draws = pd.DataFrame(draws)
    draws["both_minus_best"] = draws["both"] - draws[best_single]
    return draws, best_single


def interval(values):
    low, high = np.percentile(values, [2.5, 97.5])
    return low, high


def run(features_path, out_dir, folds=5, n_boot=2000, seed=0):
    """Fit and score the four predictors, print the report and save the two result files."""
    table = load(features_path)
    n_people = table["participant_id"].nunique()
    if n_people < max(folds, MIN_PARTICIPANTS):
        raise ValueError(f"Only {n_people} participants for {folds} folds: too few.")
    print(f"{len(table)} trials, {n_people} participants, {folds} folds")
    print("Share of NaN per feature (replaced by the training median):")
    print(table[EEG + PHYSIO].isna().mean().round(3).to_string())

    pred, fold_table = cross_validate(table, folds)
    result = metrics(pred)
    draws, best_single = bootstrap(pred, n_boot, seed)
    for name in MODELS:
        result.loc[name, ["R2_low", "R2_high"]] = interval(draws[name])

    print("\nFolds (alpha = ridge strength chosen inside the fold):")
    print(fold_table.round(3).to_string(index=False))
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
    result.to_csv(out_dir / "d6_results.csv")
    pred.to_csv(out_dir / "d6_predictions.csv", index=False)
    fold_table.to_csv(out_dir / "d6_folds.csv", index=False)
    print(f"\nSaved: {out_dir / 'd6_results.csv'}, {out_dir / 'd6_predictions.csv'}, {out_dir / 'd6_folds.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, default=Path("out") / "d6_features.csv")
    parser.add_argument("--out-dir", type=Path, default=Path("out"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        run(args.features, args.out_dir, args.folds, args.n_boot, args.seed)
    except ValueError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
