"""Tests of the parts of d6_labram_embeddings.py that need neither torch nor the data."""

import numpy as np
import pandas as pd
import pytest

from d6_labram_embeddings import KEY, choose_participants, join_embeddings


def make_trials():
    return pd.DataFrame({
        "participant_id": ["P002", "P002", "P001", "P003", "P004", "P005"],
        "has_recording": [True, True, True, True, False, True],
        "in_file": [True, True, True, False, True, True],
    })


def test_choose_participants_sorted_and_filtered():
    # P003: window outside the file. P004: no recording. P005: folder not present.
    assert choose_participants(make_trials(), ["P001", "P002", "P003", "P004"]) == ["P001", "P002"]


def test_choose_participants_first_and_limit():
    present = ["P001", "P002", "P005"]
    assert choose_participants(make_trials(), present, first=1) == ["P002", "P005"]
    assert choose_participants(make_trials(), present, first=1, limit=1) == ["P002"]
    assert choose_participants(make_trials(), present, first=0, limit=2) == ["P001", "P002"]
    assert choose_participants(make_trials(), present, first=5) == []


def write_participant(directory, pid, n, offset):
    array = (np.arange(n * 4, dtype=np.float32).reshape(n, 4) + offset)
    np.save(directory / f"{pid}.npy", array)
    pd.DataFrame({"participant_id": pid, "start_marker": range(n), "video": "v"}).to_csv(directory / f"{pid}_trials.csv", index=False)
    return array


def test_join_embeddings_keeps_order_and_keys(tmp_path):
    a = write_participant(tmp_path, "P002", 3, 100)
    b = write_participant(tmp_path, "P001", 2, 0)
    array, keys = join_embeddings(tmp_path)
    assert array.dtype == np.float32
    assert list(keys["participant_id"]) == ["P001"] * 2 + ["P002"] * 3  # sorted by file name
    assert np.array_equal(array, np.concatenate([b, a]))
    assert list(keys.columns) == KEY


def test_join_embeddings_empty_folder(tmp_path):
    array, keys = join_embeddings(tmp_path)
    assert len(array) == 0 and len(keys) == 0


def test_join_embeddings_refuses_a_length_mismatch(tmp_path):
    write_participant(tmp_path, "P001", 3, 0)
    pd.DataFrame({"participant_id": "P001", "start_marker": [0, 1], "video": "v"}).to_csv(tmp_path / "P001_trials.csv", index=False)
    with pytest.raises(ValueError, match="trial keys"):
        join_embeddings(tmp_path)
