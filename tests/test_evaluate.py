"""evaluate.py and baselines.py on toy data whose answer is known.

Run from the repo root:  pytest tests/test_evaluate.py
"""

import numpy as np
import pandas as pd
import pytest

import evaluate
from baselines import overall_mean, trial_position, video_mean
from evaluate import chance, cross_val_predict, interval, scores, shuffle_within


def toy(n_people=10, n_trials=8, seed=0):
    """Participants P0..P9, each with n_trials trials; y = x + small noise."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"participant_id": np.repeat([f"P{i}" for i in range(n_people)], n_trials),
                       "video": np.tile([f"v{j}" for j in range(n_trials)], n_people),
                       "x": rng.normal(size=n_people * n_trials)})
    df["y"] = df["x"] + 0.1 * rng.normal(size=len(df))
    return df


def test_perfect_prediction():
    df = toy().assign(pred=lambda d: d["y"])
    s = scores(df)
    assert s["r_within"] == pytest.approx(1)
    assert s["r2"] == pytest.approx(1)
    assert s["mae"] == pytest.approx(0)


def test_known_pooled_values():
    # y = 1..10 for one person, prediction off by exactly 1: MAE 1, R² = 1 - 10 / 82.5.
    df = pd.DataFrame({"participant_id": "P0", "y": np.arange(1.0, 11)})
    df["pred"] = df["y"] + 1
    s = scores(df)
    assert s["mae"] == pytest.approx(1)
    assert s["r2"] == pytest.approx(1 - 10 / 82.5)
    assert s["r_within"] == pytest.approx(1)


def test_within_r_is_mean_over_participants_and_skips_small_ones():
    # P0 predicted perfectly (r = 1), P1 reversed (r = -1), P2 has 3 trials (left out).
    y = np.arange(6.0)
    df = pd.DataFrame({"participant_id": ["P0"] * 6 + ["P1"] * 6 + ["P2"] * 3,
                       "y": np.r_[y, y, 0, 1, 2], "pred": np.r_[y, -y, 2, 1, 0]})
    s = scores(df)
    assert s["r_within"] == pytest.approx(0)
    assert s["n_left_out_of_r"] == 1


def test_constant_prediction_has_no_within_r():
    # 6 trials of 0.7: the float std of this constant is about 1e-16, not 0
    df = toy(n_trials=6).assign(pred=0.7)
    s = scores(df)
    assert np.isnan(s["r_within"])
    assert s["n_left_out_of_r"] == s["n_participants"]


def test_interval_resamples_participants():
    # Every participant identical: any resample gives the same values.
    one = pd.DataFrame({"y": np.arange(6.0), "pred": np.arange(6.0) + 0.5})
    df = pd.concat([one.assign(participant_id=f"P{i}") for i in range(5)])
    ci = interval(df)
    assert ci["mae_low"] == pytest.approx(0.5) and ci["mae_high"] == pytest.approx(0.5)
    # Different participants: the interval has width and contains the estimate.
    df = toy().assign(pred=lambda d: d["x"])
    ci, s = interval(df), scores(df)
    assert ci["r2_low"] < s["r2"] < ci["r2_high"]


def test_shuffle_keeps_each_participants_ratings():
    df = toy()
    shuffled = shuffle_within(df, "y", np.random.default_rng(1))
    for pid, g in df.groupby("participant_id"):
        assert sorted(g["y"]) == sorted(shuffled.loc[g.index, "y"])
    assert not np.allclose(df["y"], shuffled["y"])


def linear_fit(train, test, target):
    slope, intercept = np.polyfit(train["x"], train[target], 1)
    return intercept + slope * test["x"].to_numpy()


def test_chance_is_near_zero_and_real_signal_beats_it(monkeypatch):
    monkeypatch.setattr(evaluate, "N_SHUFFLES", 50)
    monkeypatch.setattr(evaluate, "fold_roles", fake_roles)
    df = toy(n_people=20)
    folds = pd.Series(np.arange(20) % 5, index=[f"P{i}" for i in range(20)])
    null = chance(df, linear_fit, "y", folds)
    assert abs(null["r_within"].mean()) < 0.1
    real = scores(cross_val_predict(df, linear_fit, "y", folds))
    assert real["r_within"] > null["r_within"].max()


def fake_roles(trials, person_fold, test_fold, unseen_videos=False):
    """Participant-only roles for the toy data (the real fold_roles reads the video folds)."""
    test = trials["participant_id"].map(person_fold) == test_fold
    return pd.Series(np.where(test, "test", "train"), index=trials.index)


def test_video_mean_uses_training_participants_only():
    train = pd.DataFrame({"participant_id": ["A", "A", "B"], "video": ["v1", "v1", "v1"],
                          "y": [0.0, 2.0, 4.0]})
    test = pd.DataFrame({"participant_id": ["C", "C"], "video": ["v1", "v2"], "y": [100.0, 100.0]})
    # v1: A's two views averaged first (1), then mean over A and B = 2.5.
    # v2 unseen in training: training mean = 2.
    assert video_mean(train, test, "y").tolist() == [2.5, 2.0]
    assert overall_mean(train, test, "y").tolist() == [2.0, 2.0]


def test_trial_position_follows_onsets_per_recording():
    df = pd.DataFrame({"participant_id": ["A"] * 4, "recording_day": [1, 1, 2, 2],
                       "onset_s": [50.0, 10.0, 30.0, 20.0]})
    assert trial_position(df).tolist() == [1, 0, 1, 0]
