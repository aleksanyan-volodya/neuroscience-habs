"""Task T6 (d6r_models.py): video_mean never uses a rating of the person himself (anti-leak tests)."""

import numpy as np
import pandas as pd
import pytest

import d6r_models as m
from d6_02_models import TARGET


def table(n_people=12, n_videos=6, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_people):
        for v in rng.choice(n_videos, size=4, replace=False):  # every person sees 4 of the videos
            rows.append({"participant_id": f"P{p:03d}", "video": f"v{v}", TARGET: rng.normal()})
    return pd.DataFrame(rows)


def test_lopo_by_hand():
    # video a: P1 -> 1 and 3, P2 -> 5, P3 -> 7 ; video b: P1 only -> 10
    t = pd.DataFrame({"participant_id": ["P1", "P1", "P2", "P3", "P1"], "video": ["a", "a", "a", "a", "b"],
                      TARGET: [1.0, 3.0, 5.0, 7.0, 10.0]})
    got = m.video_mean_lopo(t["participant_id"], t["video"], t[TARGET])
    # P1 on a: (5 + 7) / 2 ; P2 on a: (1 + 3 + 7) / 3 ; P3 on a: (1 + 3 + 5) / 3
    # P1 on b: nobody else saw b -> mean of the other participants' rows: (5 + 7) / 2
    np.testing.assert_allclose(got, [6.0, 6.0, 11 / 3, 3.0, 6.0])


def test_lopo_never_uses_own_ratings():
    t = table()
    before = m.video_mean_lopo(t["participant_id"], t["video"], t[TARGET])
    for person in t["participant_id"].unique():
        changed = t.copy()
        own = changed["participant_id"] == person
        changed.loc[own, TARGET] = 1e6  # a huge rating: it would show if it were used
        after = m.video_mean_lopo(changed["participant_id"], changed["video"], changed[TARGET])
        np.testing.assert_allclose(after[own], before[own])


def test_test_residual_uses_training_rows_only():
    t = table()
    train, test = t[t["participant_id"] < "P008"], t[t["participant_id"] >= "P008"]
    _, r_test, vm_test = m.residual_targets(train, test)
    changed = test.copy()
    changed[TARGET] = 1e6
    _, r_changed, vm_changed = m.residual_targets(train, changed)
    np.testing.assert_allclose(vm_changed, vm_test)  # the test ratings never enter video_mean
    np.testing.assert_allclose(r_changed, 1e6 - vm_test)


def test_training_residual_ignores_the_test_rows():
    t = table()
    train, test = t[t["participant_id"] < "P008"], t[t["participant_id"] >= "P008"]
    r_train, _, _ = m.residual_targets(train, test)
    changed = test.copy()
    changed[TARGET] = -1e6
    r_train_changed, _, _ = m.residual_targets(train, changed)
    np.testing.assert_allclose(r_train_changed, r_train)


def test_pure_noise_gives_no_signal():
    """Signals that are pure noise: R2 on the residual must stay near 0 (no leak through the target)."""
    rng = np.random.default_rng(1)
    t = table(n_people=40, n_videos=8, seed=1)
    for c in m.PHYSIO + m.EEG:
        t[c] = rng.normal(size=len(t))
    blocks = {"a": t[m.EEG].to_numpy(), "l": rng.normal(size=(len(t), 20))}
    pred, _ = m.cross_validate(t, blocks, n_folds=5)
    for name in ["physio", "a_eeg", "a_both_2", "l_eeg", "l_both_2"]:
        assert m.r2(pred["y"].to_numpy(), pred[name].to_numpy()) < 0.02, name


def test_signal_on_the_residual_is_found():
    """A physiology column that carries the personal part of the rating must give R2 clearly above 0."""
    rng = np.random.default_rng(2)
    t = table(n_people=40, n_videos=8, seed=2)
    video_effect = t["video"].map({f"v{i}": rng.normal() * 2 for i in range(8)})
    personal = rng.normal(size=len(t))
    t[TARGET] = video_effect + personal
    for c in m.PHYSIO + m.EEG:
        t[c] = rng.normal(size=len(t))
    t[m.PHYSIO[0]] = personal + rng.normal(size=len(t)) * 0.5
    blocks = {"a": t[m.EEG].to_numpy()}
    pred, _ = m.cross_validate(t, blocks, n_folds=5)
    assert m.r2(pred["y"].to_numpy(), pred["physio"].to_numpy()) > 0.5


@pytest.mark.parametrize("low, expected", [(0.001, "own reaction"), (0.0, "no clear sign"), (-0.01, "no clear sign")])
def test_reading_rule(low, expected):
    assert expected in m.reading(low)
