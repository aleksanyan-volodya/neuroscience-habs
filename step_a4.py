"""
A4: Does each physiological signal predict ratings on unseen participants?

Primary: z-scored arousal.
Secondary: z-scored and raw valence.

Uses:
- A3-selected windows
- Five outer participant-grouped folds
- Five inner participant-grouped folds for ridge alpha selection
- Training-fold median imputation
- Participant bootstrap intervals
- Within-participant rating-shuffle chance distributions

Negative controls:
(a) within-participant shuffled ratings (implemented by evaluate.chance)
(b) pre-video signal features: -3 to 0 seconds
(c) next-trial signal features
(d) trial position only

Run from the repository root:
    python step_a4.py

Quick pipeline test:
    python step_a4.py --fast
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline

import step_a
import evaluate
import baselines

from splits import participant_folds


# ------------------------------------------------------------
# Configuration

SEED = 0

N_OUTER_FOLDS = 5
N_INNER_FOLDS = 5

ALPHAS = np.logspace(-3, 3, 7)

# Four preregistered signals
SIGNALS = [
    "eeg_alpha_occipital",
    "heart_rate",
    "breath_rate",
    "skin_fast",
]

# Established pre-video interval
PRE_VIDEO_START = -3.0
PRE_VIDEO_END = 0.0


# ------------------------------------------------------------
# Feature preprocessing

def zscore_features_by_participant_day(X, meta):
    """
    Z-score each signal within participant-day, using all available
    trial/time observations and no ratings.

    Does NOT subtract each trial's baseline.
    """

    X = X.copy()

    for indices in meta.groupby("pday").indices.values():
        for c in range(X.shape[2]):
            values = X[indices, :, c]

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mu = np.nanmean(values)
                sd = np.nanstd(values)

            if np.isfinite(sd) and sd > 0:
                X[indices, :, c] = (values - mu) / sd
            else:
                X[indices, :, c] = np.nan

    return X


def window_indices(start, end):
    """Return time-bin indices whose centres fall inside a window."""

    T = step_a.T
    indices = np.flatnonzero(
        (T >= start - 1e-8) &
        (T <= end + 1e-8)
    )

    if len(indices) == 0:
        raise ValueError(f"No time bins found for window [{start}, {end}]")

    return indices


def extract_window_feature(X, signal, window, names):
    """Average a signal over its A3-selected time bins for each trial."""

    if window is None:
        return None

    start, end = window
    indices = window_indices(start, end)
    signal_index = names.index(signal)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        values = np.nanmean(X[:, indices, signal_index], axis=1)

    return values


def get_a3_window(window_data, signal):
    """
    Retrieve the A3-selected window.

    EEG uses window_wo_first_s.
    Other signals use window.

    A missing window remains missing; it is never invented.
    """

    if signal not in window_data:
        return None

    if signal.startswith("eeg_"):
        return window_data[signal].get("window_wo_first_s")

    return window_data[signal].get("window")


# ------------------------------------------------------------
# Targets

def add_targets(data):
    """
    Create participant-wise z-scored targets.

    Standard deviation uses ddof=0, matching step_a.py's A3
    standardisation convention.
    """

    data = data.copy()

    def participant_zscore(values):
        sd = values.std(ddof=0)
        if not np.isfinite(sd) or sd == 0:
            return pd.Series(np.nan, index=values.index)
        return (values - values.mean()) / sd

    data["arousal_z"] = data.groupby(
        "participant_id"
    )["rating_arousal"].transform(participant_zscore)

    data["valence_z"] = data.groupby(
        "participant_id"
    )["rating_valence"].transform(participant_zscore)

    data["valence_raw"] = data["rating_valence"]

    return data


# ------------------------------------------------------------
# Ridge regression

def ridge_predict(train, test, target, feature):
    """
    Ridge regression with:
    - Median imputation fitted within each inner training fold
    - Alpha selected by participant-grouped inner CV
    """

    pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True
            )
        ),
        ("ridge", Ridge()),
    ])

    search = GridSearchCV(
        estimator=pipeline,
        param_grid={"ridge__alpha": ALPHAS},
        cv=GroupKFold(n_splits=N_INNER_FOLDS),
        scoring="neg_mean_squared_error",
        n_jobs=-1,
    )

    search.fit(
        train[[feature]],
        train[target],
        groups=train["participant_id"]
    )

    return search.predict(test[[feature]])


def ridge_predictor(feature):
    """Create the predictor signature expected by evaluate.py."""

    def predict(train, test, target):
        return ridge_predict(train, test, target, feature)

    return predict


# ------------------------------------------------------------
# Evaluation

def run_oof(data, predictor, target, person_fold):
    """Run the five outer folds and return out-of-fold predictions."""

    return evaluate.cross_val_predict(
        data,
        predictor,
        target,
        person_fold,
        unseen_videos=False
    )


def evaluate_model(
    data,
    predictor,
    target,
    person_fold,
    model_name,
    target_name,
    run_chance=True,
):
    """Calculate scores, bootstrap intervals, and optional chance band."""

    oof = run_oof(data, predictor, target, person_fold)

    row = {
        "target": target_name,
        "model": model_name,
        "status": "ok",
    }

    row.update(evaluate.scores(oof))
    row.update(evaluate.interval(oof, seed=SEED))

    if run_chance:
        null = evaluate.chance(
            data,
            predictor,
            target,
            person_fold,
            unseen_videos=False,
            seed=SEED
        )

        for metric in evaluate.METRICS:
            row[f"{metric}_chance_mean"] = null[metric].mean()
            row[f"{metric}_chance_low"] = null[metric].quantile(0.025)
            row[f"{metric}_chance_high"] = null[metric].quantile(0.975)

            if metric == "mae":
                better = null[metric] <= row[metric]
            else:
                better = null[metric] >= row[metric]

            row[f"{metric}_p"] = (
                better.mean() if pd.notna(row[metric]) else np.nan
            )

    return row, oof


# ------------------------------------------------------------
# Negative controls

def add_next_trial_feature(data, feature):
    """
    Replace each trial's feature with the next trial's feature
    within the same participant and recording day.

    The final trial in each recording day receives NaN.
    """

    out = data.copy()

    ordered = out.sort_values(
        ["participant_id", "recording_day", "onset_s"],
        kind="stable"
    )

    next_values = ordered.groupby(
        ["participant_id", "recording_day"]
    )[feature].shift(-1)

    out.loc[ordered.index, feature] = next_values.to_numpy()

    return out


def add_trial_position(data):
    """Add trial position within each participant recording."""

    out = data.copy()
    out["position"] = baselines.trial_position(out).to_numpy()
    return out


def run_negative_controls(data, target, target_name, person_fold, rows):
    """Run the pre-video, next-trial, and trial-position controls."""

    for signal in SIGNALS:
        feature = f"feature_{signal}"

        if feature not in data:
            continue

        # (b) Pre-video features, -3 to 0 seconds
        pre_feature = f"pre_{signal}"

        if pre_feature in data:
            row, _ = evaluate_model(
                data,
                ridge_predictor(pre_feature),
                target,
                person_fold,
                f"negative_control_pre_video_{signal}",
                target_name,
                run_chance=False,
            )
            rows.append(row)

        # (c) Trial n rating predicted using trial n+1 signals
        next_data = add_next_trial_feature(data, feature)

        row, _ = evaluate_model(
            next_data,
            ridge_predictor(feature),
            target,
            person_fold,
            f"negative_control_next_trial_{signal}",
            target_name,
            run_chance=False,
        )
        rows.append(row)

    # (d) Trial position only
    positioned = add_trial_position(data)

    row, _ = evaluate_model(
        positioned,
        ridge_predictor("position"),
        target,
        person_fold,
        "negative_control_trial_position",
        target_name,
        run_chance=False,
    )
    rows.append(row)


# ------------------------------------------------------------
# Trivial baselines

def run_baselines(data, target, target_name, person_fold, rows):
    """Add the three reference baselines from the evaluation rules."""

    predictors = [
        ("baseline_training_mean", baselines.overall_mean),
        ("baseline_video_mean", baselines.video_mean),
        ("baseline_participant_mean_oracle", baselines.own_participant_mean),
    ]

    for name, predictor in predictors:
        row, _ = evaluate_model(
            data,
            predictor,
            target,
            person_fold,
            name,
            target_name,
            run_chance=False,
        )
        rows.append(row)


# ------------------------------------------------------------
# Main A4 analysis

def run_a4(X, meta, names, windows_dir, out, n_boot, n_shuf):

    windows_dir = Path(windows_dir)

    arousal_file = windows_dir / "a3_windows_rating_arousal.json"
    valence_file = windows_dir / "a3_windows_rating_valence.json"

    with open(arousal_file) as f:
        arousal_windows = json.load(f)

    with open(valence_file) as f:
        valence_windows = json.load(f)

    # Participant-day feature standardisation, without ratings.
    Xz = zscore_features_by_participant_day(X, meta)

    data = meta.copy().reset_index(drop=True)
    data = add_targets(data)

    # Construct A3-window and pre-video features.
    for signal in SIGNALS:
        if signal not in names:
            print(f"WARNING: {signal} not found in feature table")
            continue

        arousal_window = get_a3_window(arousal_windows, signal)
        if arousal_window is not None:
            data[f"feature_{signal}"] = extract_window_feature(
                Xz, signal, arousal_window, names
            )

        valence_window = get_a3_window(valence_windows, signal)
        if valence_window is not None:
            data[f"valence_feature_{signal}"] = extract_window_feature(
                Xz, signal, valence_window, names
            )

        pre_indices = window_indices(
            PRE_VIDEO_START,
            PRE_VIDEO_END - 0.001
        )

        signal_index = names.index(signal)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            data[f"pre_{signal}"] = np.nanmean(
                Xz[:, pre_indices, signal_index],
                axis=1
            )

    # Set resampling counts used by evaluate.py.
    evaluate.N_RESAMPLES = n_boot
    evaluate.N_SHUFFLES = n_shuf

    # Outer participant folds.
    person_fold = participant_folds(
        sorted(data["participant_id"].unique()),
        n_folds=N_OUTER_FOLDS,
        seed=SEED
    )

    all_rows = []
    all_predictions = []

    target_specs = [
        ("arousal_z", "arousal_z", arousal_windows),
        ("valence_z", "valence_z", valence_windows),
        ("valence_raw", "valence_raw", valence_windows),
    ]

    for target, target_name, window_data in target_specs:
        print(f"\n========== A4: {target_name} ==========")

        target_data = data[data[target].notna()].copy()

        current_fold = person_fold.loc[
            person_fold.index.isin(
                target_data["participant_id"].unique()
            )
        ]

        # One ridge model per signal.
        for signal in SIGNALS:
            if signal not in names:
                continue

            window = get_a3_window(window_data, signal)

            if window is None:
                print(
                    f"{signal}: no A3-selected window for {target_name}; "
                    "not modelled."
                )
                all_rows.append({
                    "target": target_name,
                    "model": f"ridge_{signal}",
                    "status": "no_A3_window",
                })
                continue

            feature = (
                f"feature_{signal}"
                if target == "arousal_z"
                else f"valence_feature_{signal}"
            )

            if feature not in target_data:
                all_rows.append({
                    "target": target_name,
                    "model": f"ridge_{signal}",
                    "status": "feature_missing",
                })
                continue

            print(f"Fitting ridge: {signal}, window={window}")

            row, oof = evaluate_model(
                target_data,
                ridge_predictor(feature),
                target,
                current_fold,
                f"ridge_{signal}",
                target_name,
                run_chance=True,
            )

            all_rows.append(row)

            oof["target"] = target_name
            oof["model"] = f"ridge_{signal}"
            all_predictions.append(oof)

        # Trivial baselines.
        run_baselines(
            target_data,
            target,
            target_name,
            current_fold,
            all_rows
        )

        # Negative controls are part of the primary arousal analysis.
        if target == "arousal_z":
            run_negative_controls(
                target_data,
                target,
                target_name,
                current_fold,
                all_rows
            )

    results = pd.DataFrame(all_rows)
    results.to_csv(out / "a4_results.csv", index=False)

    if all_predictions:
        predictions = pd.concat(all_predictions, ignore_index=True)
        predictions.to_csv(out / "a4_predictions.csv", index=False)

    print("\n========== A4 RESULTS ==========")

    display_columns = [
        "target",
        "model",
        "status",
        "r_within",
        "r_within_low",
        "r_within_high",
        "r_within_chance_mean",
        "r_within_chance_low",
        "r_within_chance_high",
        "r_within_p",
        "r2",
        "mae",
    ]

    available = [c for c in display_columns if c in results.columns]
    print(results[available].to_string(index=False))

    print(f"\nSaved: {out / 'a4_results.csv'}")
    print(f"Saved: {out / 'a4_predictions.csv'}")


# ------------------------------------------------------------
# Command line

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--features",
        default="data/features/feature_table"
    )
    parser.add_argument(
        "--labels",
        default="data/labels_train.csv"
    )
    parser.add_argument(
        "--split",
        default="split_files/participants.csv"
    )
    parser.add_argument(
        "--windows",
        default="results/stepA"
    )
    parser.add_argument(
        "--out",
        default="results/stepA4"
    )
    parser.add_argument("--exclude-sessions", default=None,
                        help="CSV of GSR-failed sessions (participant_id, recording_day)")
    parser.add_argument("--exclude-scope", choices=["skin", "all"], default="skin")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use reduced bootstrap and shuffle counts for testing only."
    )

    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.fast:
        n_boot = 100
        n_shuf = 20
    else:
        n_boot = 2000
        n_shuf = 1000

    print("Loading discovery feature table...")

    X, meta, names = step_a.load(
        args.features,
        args.labels,
        args.split,
        args.exclude_sessions,
        args.exclude_scope
    )

    print(f"Loaded {len(meta)} trials.")
    print(f"Loaded {len(names)} physiological signals.")

    run_a4(
        X,
        meta,
        names,
        args.windows,
        out,
        n_boot,
        n_shuf
    )


if __name__ == "__main__":
    main()
