"""section10: the batched ridge equals baselines.py and evaluate.py; no opinion has seen its participant.

Toy data with real discovery IDs (the folds need their cohorts). Run: pytest tests/test_section10.py
"""

import numpy as np
import pandas as pd
import pytest

import evaluate
from baselines import ridge_predict
from section10.combine import stacked_predictions
from section10.ridge import ridge_chance, ridge_on
from splits import participant_folds, participants

COLUMNS = ["x0", "x1", "x2"]


def toy(n_people=15, n_trials=12, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.repeat(participants()[:n_people], n_trials)
    df = pd.DataFrame(rng.normal(size=(len(ids), 3)), columns=COLUMNS).assign(participant_id=ids)
    df["y"] = df["x0"] - 0.5 * df["x1"] + rng.normal(size=len(df))
    return df


def test_ridge_on_equals_sklearn():
    df = toy()
    train, test = df.iloc[:120], df.iloc[120:]
    ours = ridge_on(COLUMNS)(train, test, "y")
    assert ours == pytest.approx(ridge_predict(train, test, "y", COLUMNS), abs=1e-8)


def test_ridge_chance_equals_evaluate_chance(monkeypatch):
    monkeypatch.setattr(evaluate, "N_SHUFFLES", 4)
    df = toy()
    folds = participant_folds(df["participant_id"].unique(), 5, seed=0)
    sklearn_ridge = lambda train, test, target: ridge_predict(train, test, target, COLUMNS)  # noqa: E731
    expected = evaluate.chance(df, sklearn_ridge, "y", folds)
    assert ridge_chance(df, COLUMNS, "y", folds).to_numpy() == pytest.approx(expected.to_numpy(), abs=1e-8)


def test_no_opinion_sees_its_participant():
    """Changing one participant's ratings changes none of their own opinions or subset predictions."""
    df = toy().assign(video="v")
    folds = participant_folds(df["participant_id"].unique(), 5, seed=0)
    signals = {"A": ["x0"], "B": ["x1", "x2"]}
    before = stacked_predictions(df, signals, "y", folds)
    person = df["participant_id"].iloc[0]
    changed = df.copy()
    changed.loc[changed["participant_id"] == person, "y"] = 100.0
    after = stacked_predictions(changed, signals, "y", folds)
    own = before["participant_id"] == person
    columns = ["A", "B", "A+B"]
    assert after.loc[own, columns].to_numpy() == pytest.approx(before.loc[own, columns].to_numpy())
    assert not np.allclose(after.loc[~own, columns], before.loc[~own, columns])  # others did change
