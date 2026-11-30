"""process.py, JOB = "hrv_models": the HRV numbers per participant, their join, and part 5 in the same job (fake data, no BDF)."""

import numpy as np
import pandas as pd
import pytest

import process
from test_process_e1 import fake_table


@pytest.fixture
def job(monkeypatch, tmp_path):
    """process.process with fake participants. The HRV number of a trial (column 0) holds the rating (+ noise)."""
    table = fake_table()
    ids = sorted(table["participant_id"].unique())
    data_dir = tmp_path / "data"
    for pid in ids:
        (data_dir / "PREPROCESSED" / pid).mkdir(parents=True)
    state = {"calls": [], "no_file_for": set(), "incomplete_for": set()}

    def fake_build_table(data_dir, participant_ids, trials=None, skipped=None):
        return table[table["participant_id"].isin(participant_ids)].reset_index(drop=True)

    def fake_save_hrv(data_dir, part, trials, path):
        pid = part["participant_id"].iloc[0]
        state["calls"].append(pid)
        if pid in state["no_file_for"]:
            return
        rng = np.random.default_rng(int(pid[1:]))
        values = np.column_stack([part["rating_arousal"].to_numpy() - 5 + 0.2 * rng.normal(size=len(part)),
                                  rng.normal(size=len(part)), np.ones(len(part)), part["ecg_hr"].to_numpy()])
        if pid in state["incomplete_for"]:
            values[:, 2], values[:, [0, 1, 3]] = 0.0, np.nan
        np.save(path, values)

    monkeypatch.setattr(process, "JOB", "hrv_models")
    monkeypatch.setattr(process, "ALL_PARTICIPANTS", True)
    monkeypatch.setattr(process, "participant_table", lambda: pd.DataFrame(index=pd.Index(ids, name="participant_id")))
    monkeypatch.setattr(process, "match_trials", lambda d: pd.DataFrame())
    monkeypatch.setattr(process, "build_table", fake_build_table)
    monkeypatch.setattr(process, "save_hrv", fake_save_hrv)
    monkeypatch.setattr(process, "save_covariances", lambda *a, **k: pytest.fail("part 5 must not compute covariances"))
    return data_dir, tmp_path / "out", table, state


def test_part_5_job_end_to_end(job, capsys):
    data_dir, out_dir, table, state = job
    process.process(data_dir, out_dir)
    log = capsys.readouterr().out
    assert state["calls"] == sorted(table["participant_id"].unique())  # once per participant
    assert "HRV numbers: 180 of 180 trials have a RMSSD" in log and "=== Part 5: body channels and heart rate variability" in log
    assert "Checks against E1 on discovery" in log
    assert "trials with both, largest difference" in log and "NaN in only one of them: 0: OK" in log  # same beats as the heart rate
    for name in ("d6h_results.csv", "d6h_comparisons.csv", "d6h_folds.csv", "d6h_nan_share.csv", "d6h_predictions.csv",
                 "d6_features.csv", "d6h_index.csv"):
        assert (out_dir / name).is_file(), name
    # the big files are gone (`habs get` refuses over 25 MB), the table of all participants stays
    assert not (out_dir / "d6h_hrv.npy").exists() and not (out_dir / "features").exists()
    assert not (out_dir / "d6b_covariances.npy").exists()
    assert "Big files removed" in log
    # the rows of the HRV numbers are those of the table: column 0 holds the rating, so hrv_only finds it on t2
    results = pd.read_csv(out_dir / "d6h_results.csv").set_index(["target", "model"])["R2"]
    assert results["t2", "hrv_only"] > 0.2 and results["t2", "ecg_hrv"] > 0.2
    assert abs(results["t2", "body_5"]) < 0.1 and abs(results["t2", "gsr"]) < 0.1
    assert len(pd.read_csv(out_dir / "d6h_predictions.csv")) == len(table)


def test_a_participant_with_an_incomplete_ecg_window_is_dropped_and_the_job_goes_on(job, capsys):
    data_dir, out_dir, table, state = job
    state["incomplete_for"].add("P003")
    process.process(data_dir, out_dir)
    log = capsys.readouterr().out
    assert "15 of them without a complete ECG window (dropped)" in log
    predictions = pd.read_csv(out_dir / "d6h_predictions.csv")
    assert len(predictions) == 165 and "P003" not in set(predictions["participant_id"])  # his trials are dropped
    assert len(pd.read_csv(out_dir / "d6_features.csv")) == 180  # the features of P003 are kept


def test_a_participant_without_a_file_of_hrv_numbers_runs_no_model_and_keeps_the_files(job, capsys):
    data_dir, out_dir, table, state = job
    state["no_file_for"].add("P005")
    process.process(data_dir, out_dir)
    log = capsys.readouterr().out
    assert "Part 5 not run: 1 participant(s) without a file of HRV numbers" in log
    assert not (out_dir / "d6h_results.csv").exists() and (out_dir / "d6_features.csv").is_file()


def test_other_jobs_are_not_changed(job, monkeypatch):
    """JOB = "d6" does not compute or join the HRV numbers and does not run part 5."""
    data_dir, out_dir, _, state = job
    monkeypatch.setattr(process, "JOB", "d6")
    monkeypatch.setattr(process, "RUN_MODELS", False)
    monkeypatch.setattr(process, "COVARIANCES", False)
    process.process(data_dir, out_dir)
    assert state["calls"] == []
    assert not (out_dir / "d6h_results.csv").exists() and not (out_dir / "d6h_index.csv").exists()


def test_all_participants_stays_false():
    """The job of part 5 is on discovery: ALL_PARTICIPANTS is not changed by this job."""
    assert process.ALL_PARTICIPANTS is False
    assert process.JOB == "hrv_models"
