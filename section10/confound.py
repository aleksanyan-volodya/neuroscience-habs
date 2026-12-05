"""Why do the pre-video seconds predict ratings (control b)? Two checks of rules part 7 (TODO 10.1).

Part 1, order of the videos, discovery, ratings and event timing only (no signal). The sequence
of a recording is every video event of its metadata, by onset, rated or not. Within-participant
r between video n and video n-1 of the same recording, for (i) the crowd arousal of the video
(as in B1, with all other participants of the group as raters, at least MIN_RATERS) and (ii) the
participant's own z-scored arousal (pairs where both are rated). Blocks: share of consecutive
videos with the same default_emotion_label. Chance: 1,000 random orders inside each recording.
Part 2, rules part 7: the A4 breathing model (arousal, unseen participant), B-crowd and
B-deviation (all signals together, as in section10/crowd.py) and their control (b), again with
trial position and the previous video's rating (own z-scored arousal; training median when that
video is unrated or first) as covariates: target and features residualised on them in each outer
fold, fitted on its training rows (crowd.residualised). Both versions are written side by side.
    python -m section10.confound
Writes results/confound_<group>.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate
from evaluate import interval, scores
from section10.a4_features import a4_data
from section10.crowd import fold_predictions, fold_targets, person_video_means, result_row
from section10.models import zscore
from splits import participant_folds, participant_table, participants
from trials import KEY, load_all_events, load_trials

ROOT = Path(__file__).resolve().parent.parent
RECORDING = ["participant_id", "recording_day"]
COVARIATES = ["position", "previous_rating"]
ORDERS = {"cohorts 1-2": [1, 2], "cohorts 3-5": [3, 4, 5]}  # random order / emotion blocks (part 1)


def sequences(group="discovery"):
    """Every video event of the group's recordings, in order, with own z-scored arousal (NaN if
    unrated), crowd arousal (other participants), default emotion and position in the recording."""
    events = load_all_events()
    events = events[events["participant_id"].isin(participants(group))]
    labels = load_trials(group)
    labels["arousal_z"] = zscore(labels["rating_arousal"], labels["participant_id"])
    seq = events.merge(labels[KEY + ["arousal_z"]], on=KEY, how="left", validate="one_to_one")
    seq = seq.sort_values(RECORDING + ["onset_s"]).reset_index(drop=True)
    seq["cohort"] = seq["participant_id"].map(participant_table()["cohort"])
    seq["emotion"] = seq["video"].map(labels.drop_duplicates("video").set_index("video")["default_emotion_label"])
    means = person_video_means(group)
    seq["crowd"] = fold_targets(seq, means, means.index.unique("participant_id"))["crowd"]
    seq["recording"] = pd.factorize(seq["participant_id"] + "_" + seq["recording_day"].astype(str))[0]
    seq["position"] = seq.groupby(RECORDING).cumcount()
    seq["previous_rating"] = seq.groupby(RECORDING)["arousal_z"].shift(1)
    return seq


def random_orders(seq, rng):
    """N_SHUFFLES row orders of seq, each a random order inside every recording (blocks kept)."""
    return [np.lexsort((rng.random(len(seq)), seq["recording"])) for _ in range(evaluate.N_SHUFFLES)]


def previous(seq, values):
    """values of the row before in the same recording; NaN for a recording's first row."""
    recording = seq["recording"].to_numpy()
    before = pd.Series(values).shift(1).to_numpy(copy=True)
    before[np.r_[True, recording[1:] != recording[:-1]]] = np.nan
    return before


def lag_frame(seq, column, order):
    """Pairs (video n, video n-1) of the same recording, both known, in this row order."""
    values = seq[column].to_numpy(float)[order]
    frame = pd.DataFrame({"participant_id": seq["participant_id"].to_numpy(), "y": values,
                          "pred": previous(seq, values)})
    return frame.dropna()


def same_emotion(seq, order):
    """Share of consecutive videos of a recording with the same default emotion, in this row order."""
    emotion = seq["emotion"].to_numpy()[order]
    before = previous(seq, emotion)
    known = pd.notna(before)
    return (emotion[known] == before[known]).mean()


def order_rows(seq, seed=0):
    """Part 1: lag-1 r of crowd and own arousal, and the same-emotion share, per cohort and pooled."""
    rows = []
    for cohort in ["all", *sorted(seq["cohort"].unique())]:
        part = seq if cohort == "all" else seq[seq["cohort"] == cohort].reset_index(drop=True)
        real, orders = np.arange(len(part)), random_orders(part, np.random.default_rng(seed))
        head = {"part": "1 order", "cohort": cohort, "n_recordings": part.groupby(RECORDING).ngroups,
                "n_participants": part["participant_id"].nunique()}
        for column in ["crowd", "arousal_z"]:
            frame = lag_frame(part, column, real)
            null = pd.DataFrame([scores(lag_frame(part, column, o)) for o in orders])
            row = scores(frame) | interval(frame) | evaluate.chance_columns(scores(frame), null)
            rows.append(head | {"analysis": f"lag-1 r, {column}"}
                        | {k: row[k] for k in ["n_trials", "r_within", "r_within_low", "r_within_high",
                                               "r_within_chance", "r_within_p"]})
        null = np.array([same_emotion(part, o) for o in orders])
        observed = same_emotion(part, real)
        rows.append(head | {"analysis": "same default emotion as video n-1", "share": observed,
                            "share_chance": null.mean(), "share_p": (null >= observed).mean(),
                            "mean_run_length": 1 / (1 - observed), "mean_run_length_chance": 1 / (1 - null.mean())})
    return rows


def by_order(people, y, pred):
    """Within-participant r of the real target inside each group of cohorts of ORDERS (exploratory)."""
    cohort = pd.Series(people).map(participant_table()["cohort"]).to_numpy()
    frame = pd.DataFrame({"participant_id": people, "y": y[:, 0], "pred": pred[:, 0]})
    out = {}
    for name, members in ORDERS.items():
        part = frame[np.isin(cohort, members)]
        out |= {f"{k} {name}": v for k, v in (scores(part) | interval(part)).items()
                if k in ["r_within", "r_within_low", "r_within_high", "n_trials"]}
    return out


def covariate_rows(seq, group="discovery"):
    """Part 2: A4 Resp, B-crowd, B-deviation and their control (b), without and with covariates."""
    data, features = a4_data(group)
    trials = data[data["arousal_z"].notna()].reset_index(drop=True)
    trials = trials.merge(seq[KEY + COVARIATES], on=KEY, how="left", validate="one_to_one")
    folds = participant_folds(sorted(trials["participant_id"].unique()), 5, seed=0)
    means = person_video_means(group)
    crowd_targets = {k: fold_targets(trials, means, folds.index[folds != k]) for k in sorted(folds.unique())}
    signals = features["arousal_z"]
    tests = {"A4 Resp": ("arousal_z", False, {k: trials for k in crowd_targets}, ["Resp"]),
             "B-crowd": ("crowd", True, crowd_targets, list(signals)),
             "B-deviation": ("deviation", False, crowd_targets, list(signals))}
    rows = []
    for test, (target, unseen_videos, targets, names) in tests.items():
        models = {"main": {s: [signals[s]] for s in names},
                  "control (b) pre-video only": {s: [features["pre"][s]] for s in names}}
        for model, columns in models.items():
            for version, covariates in {"original": (), "covariates": COVARIATES}.items():
                out = fold_predictions(trials, columns, targets, folds, unseen_videos, target, covariates=covariates)
                rows.append({"part": "2 covariates", "analysis": test, "model": model, "version": version,
                             "situation": "unseen participant + video" if unseen_videos else "unseen participant",
                             "signal": "+".join(columns)}
                            | result_row(out["people"], out["y"], out["+".join(columns)])
                            | by_order(out["people"], out["y"], out["+".join(columns)]))
                print(test, model, version, round(rows[-1]["r_within"], 3), rows[-1]["r_within_p"], flush=True)
    return rows


def main(group="discovery"):
    seq = sequences(group)
    rows = order_rows(seq) + covariate_rows(seq, group)
    pd.DataFrame(rows).to_csv(ROOT / "results" / f"confound_{group}.csv", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
