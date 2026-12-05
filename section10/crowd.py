"""Step B on z-scored arousal: own rating, crowd rating and deviation (B1), predicted from physiology (B4).

B1. In each outer fold, the crowd rating of a video is the mean z-scored arousal of that fold's
training participants: each counts once per video (repeated views averaged first) and a training
trial's own participant is left out of its crowd. Only videos rated by at least MIN_RATERS
training participants are kept, for all three targets. deviation = own - crowd. Ratings come
from all labelled trials of the group, cohorts pooled (cohort_check says whether that is fair).
B4. Each signal alone (ridge on Clarisa's A4 feature: A3 window, section10/a4_features.py; only
signals with an arousal window) and all of them together (the second ridge of C2 on their
out-of-fold opinions), in the two situations of B3. Folds as in step_a4.py. Chance: 1,000 shuffles of
the fold's target inside each participant, with refit, all solved at once (section10/ridge.py).
Negative controls (b)-(d) with the same model and shuffles, for the signals together.
Choices: reports/frozen_choices_draft.md, part 4.
    python -m section10.crowd                discovery
    python -m section10.crowd confirmation   refused until reports/frozen_choices.md exists
Writes results/crowd_<group>.csv and results/crowd_<group>_cohorts.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate
from baselines import trial_position, video_mean
from evaluate import chance_columns, interval, scores
from section10.a4_features import a4_data
from section10.models import zscore
from section10.ridge import filled, ridge_each_x, ridge_many
from splits import fold_roles, participant_folds, participant_table
from trials import load_trials

ROOT = Path(__file__).resolve().parent.parent
MIN_RATERS = 20
TARGETS = ["own", "crowd", "deviation"]
SITUATIONS = {"unseen participant": False, "unseen participant + video": True}


def person_video_means(group="discovery"):
    """Mean z-scored arousal of each participant for each video, over all their labelled trials."""
    labels = load_trials(group)
    labels["arousal_z"] = zscore(labels["rating_arousal"], labels["participant_id"])
    return labels.groupby(["participant_id", "video"])["arousal_z"].mean().dropna()


def fold_targets(trials, means, training):
    """own, crowd and deviation of each trial, the crowd from the participants in `training` only.

    NaN for all three when the video has fewer than MIN_RATERS training raters.
    """
    rated = means[means.index.get_level_values("participant_id").isin(training)]
    per_video = rated.groupby(level="video").agg(["sum", "size"]).reindex(trials["video"])
    own_mean = rated.reindex(pd.MultiIndex.from_frame(trials[["participant_id", "video"]]))
    total = per_video["sum"].to_numpy() - own_mean.fillna(0).to_numpy()
    others = per_video["size"].to_numpy() - own_mean.notna().to_numpy()
    enough = per_video["size"].to_numpy() >= MIN_RATERS
    with np.errstate(invalid="ignore", divide="ignore"):
        crowd = np.where(enough, total / others, np.nan)
    out = pd.DataFrame({"own": trials["arousal_z"].to_numpy(), "crowd": crowd}, index=trials.index)
    out["deviation"] = out["own"] - out["crowd"]
    out.loc[~enough, "own"] = np.nan
    return out


def with_shuffles(values, people, rng):
    """(rows, 1 + N_SHUFFLES): column 0 = values, the others permuted inside each participant."""
    codes = pd.factorize(people)[0]
    order = np.argsort(codes, kind="stable")
    columns = [values]
    for _ in range(evaluate.N_SHUFFLES):
        index = np.empty(len(codes), dtype=int)
        index[order] = np.lexsort((rng.random(len(codes)), codes))
        columns.append(values[index])
    return np.column_stack(columns)


def opinions(train, test, columns, Y):
    """Each signal's ridge predictions of every column of Y: out-of-fold on train (inner
    participant folds), from all training rows on test. Arrays (rows, signals, columns of Y)."""
    people = train["participant_id"]
    inner = people.map(participant_folds(people.unique(), 5, seed=0)).to_numpy()
    train_op = np.empty((len(train), len(columns), Y.shape[1]))
    test_op = np.empty((len(test), len(columns), Y.shape[1]))
    for j, cols in enumerate(columns.values()):
        X, X_test = filled(train, test, cols)
        test_op[:, j] = ridge_many(X, Y, people, X_test)
        for k in np.unique(inner):
            fit = inner != k
            X_fit, X_check = filled(train[fit], train[~fit], cols)
            train_op[~fit, j] = ridge_many(X_fit, Y[fit], people[fit], X_check)
    return train_op, test_op


def residualised(rows, y, train, columns, covariates):
    """rows with `columns` and the target y minus their linear fit (with intercept) on the
    `covariates`, fitted on the training rows only; missing values = training median first."""
    A = np.column_stack([np.ones(len(rows)), filled(rows[train], rows, covariates)[1]])
    V = np.column_stack([y, filled(rows[train], rows, columns)[1]])
    V = V - A @ np.linalg.lstsq(A[train], V[train], rcond=None)[0]
    return rows.assign(**dict(zip(columns, V[:, 1:].T))), V[:, 0]


def fold_predictions(trials, columns, targets, person_fold, unseen_videos, target, seed=0, covariates=()):
    """Out-of-fold targets (real in column 0, then shuffled) and the predictions of each signal,
    of all signals together ('EEG+Resp+...') and of baseline (c) (real target only).
    columns = {signal: feature columns}; targets = {fold: fold_targets}.
    covariates: columns that target and features are residualised on in each outer fold
    (section10/confound.py); the residual target is then shuffled and scored."""
    rng = np.random.default_rng(seed)
    together = "+".join(columns)
    out = {"people": [], "y": [], "video mean": [], "n_test_trials": 0} | {name: [] for name in [*columns, together]}
    # one signal: 'together' is that signal's own prediction, no second ridge
    for fold in sorted(person_fold.unique()):
        roles = fold_roles(trials, person_fold, fold, unseen_videos)
        y = targets[fold][target]
        out["n_test_trials"] += int((roles == "test").sum())
        keep = (roles.notna() & y.notna()).to_numpy()
        rows, role, y = trials[keep], roles[keep].to_numpy(), y[keep].to_numpy()
        if covariates:
            used = [c for cols in columns.values() for c in cols]
            rows, y = residualised(rows, y, role == "train", used, list(covariates))
        Y = with_shuffles(y, rows["participant_id"].to_numpy(), rng)
        train, test = role == "train", role == "test"
        train_op, test_op = opinions(rows[train], rows[test], columns, Y[train])
        for j, name in enumerate(columns):
            out[name].append(test_op[:, j])
        if len(columns) > 1:
            out[together].append(ridge_many(train_op, Y[train], rows["participant_id"][train], test_op, ridge_each_x))
        ratings = rows[["participant_id", "video"]].assign(t=Y[:, 0])
        out["video mean"].append(video_mean(ratings[train], ratings[test], "t"))
        out["people"].append(rows["participant_id"].to_numpy()[test])
        out["y"].append(Y[test])
    return {k: v if k == "n_test_trials" else np.concatenate(v) for k, v in out.items()}


def result_row(people, y, pred):
    """Scores and participant intervals of the real target; chance from the shuffled columns, if any."""
    frame = lambda k: pd.DataFrame({"participant_id": people, "y": y[:, k], "pred": pred[:, k]})  # noqa: E731
    row = scores(frame(0)) | interval(frame(0))
    if y.shape[1] > 1:
        row |= chance_columns(row, pd.DataFrame([scores(frame(k)) for k in range(1, y.shape[1])]))
    return row


def cohort_check(means, n_permutations=1000, seed=0):
    """Do cohorts rate the same video differently?

    Share of the within-video variance of the person means that lies between cohorts, against
    the same share with the participants' cohorts permuted; and how many videos have
    MIN_RATERS raters inside a single cohort (a within-cohort crowd needs them).
    """
    df = means.rename("z").reset_index()
    df["cohort"] = df["participant_id"].map(participant_table()["cohort"])
    video_mean_z = df.groupby("video")["z"].transform("mean")
    total = ((df["z"] - video_mean_z) ** 2).sum()

    def share(cohort):
        return ((df.groupby([df["video"], cohort])["z"].transform("mean") - video_mean_z) ** 2).sum() / total

    people = df["participant_id"].unique()
    cohort_of = df.drop_duplicates("participant_id").set_index("participant_id")["cohort"]
    rng = np.random.default_rng(seed)
    null = np.array([share(df["participant_id"].map(pd.Series(rng.permutation(cohort_of[people].to_numpy()),
                                                              index=people))) for _ in range(n_permutations)])
    observed = share(df["cohort"])
    per_cohort = df.groupby(["cohort", "video"]).size()
    return {"between_cohort_share": observed, "chance_share": null.mean(), "p": (null >= observed).mean(),
            "n_videos": df["video"].nunique(),
            "videos_with_enough_raters_in_one_cohort": int((per_cohort >= MIN_RATERS).sum())}


def with_controls(trials, columns, features):
    """trials with the columns of negative controls (b)-(d) added, and {control: {name: columns}}.

    (b) each signal's pre-video feature (-3 to 0 s); (c) the next rated trial's features in the
    same recording (NaN for the last one: training median); (d) trial position alone.
    """
    ordered = trials.sort_values(["participant_id", "recording_day", "onset_s"])
    used = [c for cols in columns.values() for c in cols]
    following = ordered.groupby(["participant_id", "recording_day"])[used].shift(-1).add_prefix("next|")
    extra = following.reindex(trials.index).assign(position=trial_position(trials))
    controls = {"control (b) pre-video only": {s: [features["pre"][s]] for s in columns},
                "control (c) trial n+1": {s: [f"next|{c}" for c in cols] for s, cols in columns.items()},
                "control (d) position only": {"position": ["position"]}}
    return pd.concat([trials, extra], axis=1), controls


def main(group="discovery"):
    data, features = a4_data(group)
    trials = data[data["arousal_z"].notna()].reset_index(drop=True)
    columns = {signal: [column] for signal, column in features["arousal_z"].items()}
    trials, controls = with_controls(trials, columns, features)
    means = person_video_means(group)
    folds = participant_folds(sorted(trials["participant_id"].unique()), 5, seed=0)
    targets = {k: fold_targets(trials, means, folds.index[folds != k]) for k in sorted(folds.unique())}
    rows = []
    for situation, unseen_videos in SITUATIONS.items():
        for target in TARGETS:
            out = fold_predictions(trials, columns, targets, folds, unseen_videos, target)
            head = {"situation": situation, "target": target, "n_test_trials_before_rater_rule": out["n_test_trials"]}
            base = out["video mean"][:, None]
            rows.append(head | {"analysis": "baseline (c) video mean"} | result_row(out["people"], out["y"][:, :1], base))
            for name in [*columns, "+".join(columns)]:
                rows.append(head | {"analysis": "B4", "signal": name} | result_row(out["people"], out["y"], out[name]))
                print(situation, target, name, round(rows[-1]["r_within"], 3), rows[-1]["r_within_p"], flush=True)
            for control, control_columns in controls.items():
                together = "+".join(control_columns)
                out = fold_predictions(trials, control_columns, targets, folds, unseen_videos, target)
                rows.append(head | {"analysis": control, "signal": together}
                            | result_row(out["people"], out["y"], out[together]))
                print(situation, target, control, round(rows[-1]["r_within"], 3), rows[-1]["r_within_p"], flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / f"crowd_{group}.csv", index=False)
    pd.DataFrame([cohort_check(means)]).to_csv(ROOT / "results" / f"crowd_{group}_cohorts.csv", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
