"""section10/crowd.py: no crowd rating of a fold uses its test participants (B1), and the batched
pipeline gives the same predictions as section10/combine.py.

Toy data with real discovery IDs (the folds need their cohorts). Run: pytest tests/test_crowd.py
"""

import numpy as np
import pandas as pd
import pytest

import evaluate
from section10 import crowd
from section10.combine import stacked_predictions
from section10.ridge import ridge_all_alphas, ridge_each_x
from splits import participant_folds, participants


def toy(n_people=15, n_videos=6, seed=0):
    """Every participant sees every video twice; arousal_z depends on x0 and the video."""
    rng = np.random.default_rng(seed)
    ids = np.repeat(participants()[:n_people], 2 * n_videos)
    df = pd.DataFrame(rng.normal(size=(len(ids), 3)), columns=["x0", "x1", "x2"])
    df["participant_id"] = ids
    df["video"] = np.tile([f"v{k}" for k in range(n_videos)], 2 * n_people)
    df["arousal_z"] = df["x0"] + df["video"].str[1:].astype(int) / 3 + rng.normal(size=len(df))
    return df


def means_of(df):
    return df.groupby(["participant_id", "video"])["arousal_z"].mean()


def test_test_participants_never_change_a_crowd(monkeypatch):
    """B1 done-when: changing a test participant's ratings changes no crowd rating of that fold."""
    monkeypatch.setattr(crowd, "MIN_RATERS", 3)
    df = toy()
    folds = participant_folds(df["participant_id"].unique(), 5, seed=0)
    for fold in range(5):
        training = folds.index[folds != fold]
        person = folds.index[folds == fold][0]
        changed = df.copy()
        changed.loc[changed["participant_id"] == person, "arousal_z"] = 100.0
        before = crowd.fold_targets(df, means_of(df), training)
        after = crowd.fold_targets(changed, means_of(changed), training)
        assert after["crowd"].to_numpy() == pytest.approx(before["crowd"].to_numpy())
        own = (df["participant_id"] == person).to_numpy()
        assert not np.allclose(after.loc[own, "deviation"], before.loc[own, "deviation"])


def test_crowd_leaves_own_views_out(monkeypatch):
    """A training trial's crowd = mean of the other training participants' per-video means."""
    monkeypatch.setattr(crowd, "MIN_RATERS", 3)
    df = toy()
    training = df["participant_id"].unique()[:10]
    targets = crowd.fold_targets(df, means_of(df), training)
    person, video = training[0], "v2"
    others = means_of(df).loc[list(training[1:]), video]
    row = df.index[(df["participant_id"] == person) & (df["video"] == video)][0]
    assert targets.loc[row, "crowd"] == pytest.approx(others.mean())


def test_shuffles_stay_inside_participants():
    people = np.repeat(["a", "b", "c"], [4, 5, 3])
    values = np.arange(12.0)
    shuffled = crowd.with_shuffles(values, people, np.random.default_rng(0))
    assert (shuffled[:, 0] == values).all()
    for person in "abc":
        own = people == person
        assert (np.sort(shuffled[own], axis=0) == np.sort(values[own])[:, None]).all()


def test_ridge_each_x_equals_ridge_all_alphas():
    rng = np.random.default_rng(0)
    X, Y, X_test = rng.normal(size=(40, 3)), rng.normal(size=(40, 4)), rng.normal(size=(7, 3))
    same_x = np.repeat(X[:, :, None], 4, axis=2)
    same_x_test = np.repeat(X_test[:, :, None], 4, axis=2)
    assert ridge_each_x(same_x, Y, same_x_test) == pytest.approx(ridge_all_alphas(X, Y, X_test), abs=1e-10)


def test_fold_predictions_equal_combine(monkeypatch):
    """Column 0 (real target), unseen participants: same opinions and same 'all' as stacked_predictions."""
    monkeypatch.setattr(crowd, "MIN_RATERS", 3)
    monkeypatch.setattr(evaluate, "N_SHUFFLES", 3)
    df = toy()
    folds = participant_folds(df["participant_id"].unique(), 5, seed=0)
    columns = {"A": ["x0"], "B": ["x1", "x2"]}
    targets = {k: crowd.fold_targets(df, means_of(df), folds.index[folds != k]) for k in range(5)}
    ours = crowd.fold_predictions(df, columns, targets, folds, False, "own")
    expected = stacked_predictions(df, columns, "arousal_z", folds)
    assert ours["y"][:, 0] == pytest.approx(expected["y"].to_numpy())
    for name in ["A", "B"]:
        assert ours[name][:, 0] == pytest.approx(expected[f"{name} opinion"].to_numpy(), abs=1e-8)
    assert ours["A+B"][:, 0] == pytest.approx(expected["A+B"].to_numpy(), abs=1e-8)
    assert ours["y"].shape == ours["A+B"].shape == (len(df), 4)


def test_controls_next_trial_and_single_signal(monkeypatch):
    """(c) takes the next trial of the same recording (NaN for the last); one signal gives one prediction per trial."""
    monkeypatch.setattr(crowd, "MIN_RATERS", 3)
    monkeypatch.setattr(evaluate, "N_SHUFFLES", 2)
    df = toy().assign(recording_day=1, pre_x0=0.0)
    df["onset_s"] = df.groupby("participant_id").cumcount()[::-1].to_numpy() * 30.0  # reversed order in time
    trials, controls = crowd.with_controls(df, {"A": ["x0"]}, {"pre": {"A": "pre_x0"}})
    later = df.sort_values(["participant_id", "onset_s"])
    expected = later.groupby("participant_id")["x0"].shift(-1).reindex(df.index)
    assert trials["next|x0"].to_numpy() == pytest.approx(expected.to_numpy(), nan_ok=True)
    folds = participant_folds(df["participant_id"].unique(), 5, seed=0)
    targets = {k: crowd.fold_targets(df, means_of(df), folds.index[folds != k]) for k in range(5)}
    out = crowd.fold_predictions(trials, controls["control (d) position only"], targets, folds, False, "own")
    assert out["position"].shape == out["y"].shape == (len(df), 3)


def test_residualised_uses_training_rows_only():
    """Covariates removed with the training fit: a feature made of them becomes 0; test rows never change the fit."""
    rng = np.random.default_rng(0)
    rows = pd.DataFrame(rng.normal(size=(60, 2)), columns=["position", "previous_rating"])
    rows["x"] = 2 * rows["position"] - rows["previous_rating"] + 1
    y = rows["position"].to_numpy() + rng.normal(size=60)
    train = np.arange(60) < 40
    out, y_res = crowd.residualised(rows, y, train, ["x"], ["position", "previous_rating"])
    assert out["x"].to_numpy() == pytest.approx(0, abs=1e-10)
    changed = rows.copy()
    changed.loc[~train, "position"] = 100.0
    _, y_changed = crowd.residualised(changed, y, train, ["x"], ["position", "previous_rating"])
    assert y_changed[train] == pytest.approx(y_res[train])
