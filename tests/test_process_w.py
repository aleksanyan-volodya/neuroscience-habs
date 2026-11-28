"""process.py, JOB = "windows_models": the window numbers per participant, their join, and part 1 in the same job (fake data, no BDF)."""

import numpy as np
import pandas as pd
import pytest

import d6w_features
import process
from test_process_e1 import N_PEOPLE, fake_table


@pytest.fixture
def job(monkeypatch, tmp_path):
    """process.process with fake participants. The window numbers: the rating itself in column 0 of the window 1_10 (+ noise)."""
    table = fake_table()
    ids = sorted(table["participant_id"].unique())
    data_dir = tmp_path / "data"
    for pid in ids:
        (data_dir / "PREPROCESSED" / pid).mkdir(parents=True)
    state = {"fail_for": set(), "build_windows_calls": 0}

    def fake_build_table(data_dir, participant_ids, trials=None, skipped=None):
        return table[table["participant_id"].isin(participant_ids)].reset_index(drop=True)

    def fake_build_windows(data_dir, part, trials):
        state["build_windows_calls"] += 1
        pid = part["participant_id"].iloc[0]
        if pid in state["fail_for"]:
            raise ValueError("a channel is missing")
        rng = np.random.default_rng(int(pid[1:]))
        brain = rng.normal(size=(len(part), 5, 310))
        brain[:, 1, 0] = part["rating_arousal"].to_numpy() - 5 + 0.2 * rng.normal(size=len(part))
        halves = rng.normal(size=(len(part), 8))
        return brain, halves, np.array([f"PREPROCESSED/{pid}/s{k % 2}.bdf" for k in range(len(part))], dtype=object)

    monkeypatch.setattr(process, "JOB", "windows_models")
    monkeypatch.setattr(process, "ALL_PARTICIPANTS", True)
    monkeypatch.setattr(process, "participant_table", lambda: pd.DataFrame(index=pd.Index(ids, name="participant_id")))
    monkeypatch.setattr(process, "match_trials", lambda d: pd.DataFrame())
    monkeypatch.setattr(process, "build_table", fake_build_table)
    monkeypatch.setattr(d6w_features, "build_windows", fake_build_windows)
    monkeypatch.setattr(d6w_features, "channel_names_read", lambda: [f"ch{i}" for i in range(62)])
    monkeypatch.setattr(process, "save_covariances", lambda *a, **k: pytest.fail("part 1 must not compute covariances"))
    return data_dir, tmp_path / "out", table, state


def test_part_1_job_end_to_end(job, capsys):
    data_dir, out_dir, table, state = job
    process.process(data_dir, out_dir)
    log = capsys.readouterr().out
    assert state["build_windows_calls"] == N_PEOPLE  # once per participant
    assert "Window numbers: 180 of 180 trials have the 310 EEG numbers" in log and "=== Part 1: windows and normalisation ===" in log
    assert "Checks against E1 on discovery" in log
    for name in ("d6w_results.csv", "d6w_comparisons.csv", "d6w_norm_comparisons.csv", "d6w_folds.csv", "d6w_nan_share.csv",
                 "d6w_predictions.csv", "d6_features.csv", "d6w_index.csv", "d6w_columns.csv", "d6w_halves.npy"):
        assert (out_dir / name).is_file(), name
    assert not (out_dir / "d6w_brain.npy").exists() and not (out_dir / "features").exists()  # `habs get` refuses over 25 MB
    # the rows of the window numbers are those of the table: window 1_10 holds the rating, the other windows do not
    results = pd.read_csv(out_dir / "d6w_results.csv").set_index(["norm", "target", "model"])["R2"]
    # (the z-score of the numbers removes the style of each person, which t2 still holds: R2 is lower than in the E1 test)
    # (a session holds only 7 or 8 trials here, so its z-score is noisier still)
    assert results["person", "t2", "brain_1_10"] > 0.08 and results["session", "t2", "brain_1_10"] > 0.02
    for norm in ("person", "session"):
        assert abs(results[norm, "t2", "brain_0_10"]) < 0.05 and abs(results[norm, "t2", "body_10"]) < 0.05
    assert {"F0", "F1", "F2", "F3", "body_halves", "video_mean"} <= set(results.loc["person", "t2"].index)
    index = pd.read_csv(out_dir / "d6w_index.csv")
    assert len(index) == len(table) and index["file"].str.endswith(("s0.bdf", "s1.bdf")).all()
    assert len(pd.read_csv(out_dir / "d6w_predictions.csv")) == len(table)


def test_part_1_job_keeps_going_when_one_participant_fails(job, capsys):
    data_dir, out_dir, table, state = job
    state["fail_for"].add("P003")
    process.process(data_dir, out_dir)
    log = capsys.readouterr().out
    assert "WARNING: no window numbers for this participant, 15 trials stay NaN." in log
    assert "Window numbers: 165 of 180 trials have the 310 EEG numbers" in log
    predictions = pd.read_csv(out_dir / "d6w_predictions.csv")
    assert len(predictions) == 165 and "P003" not in set(predictions["participant_id"])  # trials without numbers are dropped
    assert len(pd.read_csv(out_dir / "d6_features.csv")) == 180  # the features of P003 are kept


def test_other_jobs_do_not_compute_the_window_numbers(job, monkeypatch):
    data_dir, out_dir, _, state = job
    monkeypatch.setattr(process, "JOB", "d6")
    monkeypatch.setattr(process, "COVARIANCES", False)
    monkeypatch.setattr(process, "RUN_MODELS", False)
    process.process(data_dir, out_dir)
    assert state["build_windows_calls"] == 0
    assert not list(out_dir.glob("d6w_*"))


def test_the_job_runs_on_discovery_only():
    """The decision of 28 Nov: every job of the week runs on the discovery participants. Do not change this constant."""
    assert process.ALL_PARTICIPANTS is False
