"""Tests for d6c_holm.py: Holm, bootstrap p-value, and a pure-noise check (no signal -> large p)."""

import numpy as np
import pandas as pd

from d6c_holm import bootstrap, bootstrap_p, holm


def test_holm_two_tests_formula():
    adj = holm(np.array([0.04, 0.01]))  # p1 = 0.01, p2 = 0.04
    assert np.allclose(adj, [0.04, 0.02])  # p2_adj = max(p1_adj, p2) = 0.04 ; p1_adj = 2 * 0.01


def test_holm_keeps_order_and_caps_at_one():
    adj = holm(np.array([0.6, 0.7]))
    assert np.allclose(adj, [1.0, 1.0])
    adj = holm(np.array([0.01, 0.03]))
    assert np.allclose(adj, [0.02, 0.03])  # p2_adj = max(0.02, 0.03)


def test_p_value_is_never_zero_and_smallest_is_2_over_b_plus_1():
    draws = np.full(2000, 0.5)  # every draw above 0
    assert np.isclose(bootstrap_p(draws), 2 / 2001)


def test_p_value_symmetric_and_capped():
    rng = np.random.default_rng(1)
    draws = rng.normal(0, 1, 2000)  # centred on 0
    assert bootstrap_p(draws) > 0.5
    assert bootstrap_p(-draws) == bootstrap_p(draws)
    assert bootstrap_p(np.zeros(10)) == 1.0


def test_pure_noise_gives_large_p():
    rng = np.random.default_rng(0)
    n_people, n_trials = 60, 20
    ids = np.repeat([f"P{i:03d}" for i in range(n_people)], n_trials)
    y = rng.normal(size=len(ids))
    pred = pd.DataFrame({"participant_id": ids, "y": y})
    for name in ["a_eeg", "physio", "a_both_1", "a_both_2", "b_eeg", "b_both_1", "b_both_2", "video_mean"]:
        pred[name] = rng.normal(0, 0.05, len(ids))  # predictions with no link to y
    draws = bootstrap(pred, 500, 0)
    assert bootstrap_p((draws["a_both_2"] - draws["physio"]).to_numpy()) > 0.05
