"""Tests for d6c_variance.py: the three parts add up, and known cases give known parts."""

import numpy as np
import pandas as pd

from d6c_holm import bootstrap
from d6c_variance import PARTS, partition, partition_table


def test_parts_add_up_to_fusion_r2():
    p = partition(0.003, 0.018, 0.021)
    assert np.isclose(sum(p.values()), 0.021)


def test_parts_known_values():
    p = partition(0.10, 0.20, 0.25)
    assert np.isclose(p["unique_EEG"], 0.05)
    assert np.isclose(p["unique_physio"], 0.15)
    assert np.isclose(p["shared"], 0.05)


def test_two_identical_models_are_fully_shared():
    p = partition(0.2, 0.2, 0.2)  # the fusion adds nothing to either model
    assert p["unique_EEG"] == 0 and p["unique_physio"] == 0 and np.isclose(p["shared"], 0.2)


def test_parts_add_up_in_every_bootstrap_draw_and_table():
    rng = np.random.default_rng(0)
    ids = np.repeat([f"P{i:03d}" for i in range(40)], 15)
    y = rng.normal(size=len(ids))
    pred = pd.DataFrame({"participant_id": ids, "y": y})
    for name in ["a_eeg", "physio", "a_both_1", "a_both_2", "b_eeg", "b_both_1", "b_both_2", "video_mean"]:
        pred[name] = 0.3 * y + rng.normal(0, 1, len(ids))
    draws = bootstrap(pred, 200, 0)
    boot = partition(draws["a_eeg"], draws["physio"], draws["a_both_2"])
    assert np.allclose(sum(boot[p] for p in PARTS), draws["a_both_2"])
    table = partition_table(pred, draws)
    for experiment, group in table.groupby("experiment"):
        parts = group.set_index("part")["R2_part"]
        assert np.isclose(parts[PARTS].sum(), parts["total (R2 of fusion)"])


def test_pure_noise_parts_close_to_zero():
    rng = np.random.default_rng(1)
    ids = np.repeat([f"P{i:03d}" for i in range(60)], 20)
    pred = pd.DataFrame({"participant_id": ids, "y": rng.normal(size=len(ids))})
    for name in ["a_eeg", "physio", "a_both_1", "a_both_2", "b_eeg", "b_both_1", "b_both_2", "video_mean"]:
        pred[name] = rng.normal(0, 0.05, len(ids))
    table = partition_table(pred, bootstrap(pred, 300, 0))
    assert (table["R2_part"].abs() < 0.01).all()
