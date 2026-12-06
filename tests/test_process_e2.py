"""process.py, JOB = "e2_models": the 310 numbers per participant, their join, and E2 in the same job (fake data, no BDF)."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")  # torch is in the GPU image, not in requirements.txt

import d6_01_features
import d6e_features
import process

N_PEOPLE, PER = 12, 15


def fake_table(seed=0):
    """What d6_01_features.build_table returns, for N_PEOPLE participants (rating depends on the person and the video)."""
    rng = np.random.default_rng(seed)
    people = np.repeat([f"P{i:03d}" for i in range(N_PEOPLE)], PER)
    offset = np.repeat(rng.normal(size=N_PEOPLE), PER)
    video = np.tile([f"v{k % 5}.mp4" for k in range(PER)], N_PEOPLE)
    rating = np.clip(np.round(5 + offset + rng.normal(size=len(people))), 1, 9)
    table = pd.DataFrame({"participant_id": people, "start_marker": np.tile(np.arange(PER), N_PEOPLE), "video": video,
                          "recording_day": 1, "cohort": 1, "onset_s": 10.0, "flagged_outliers": 0,
                          "rating_arousal": rating, "in_file": True})
    table["arousal_z"] = table.groupby("participant_id")["rating_arousal"].transform(lambda r: (r - r.mean()) / r.std())
    for name in d6_01_features.FEATURES:
        table[name] = rng.normal(size=len(table))
        table[f"{name}_z"] = rng.normal(size=len(table))
    return table


@pytest.fixture
def job(monkeypatch, tmp_path):
    """process.process with fake participants. build_features returns the rating itself in column 0 (+ noise)."""
    table = fake_table()
    ids = sorted(table["participant_id"].unique())
    data_dir = tmp_path / "data"
    for pid in ids:
        (data_dir / "PREPROCESSED" / pid).mkdir(parents=True)
    state = {"build_features_calls": 0}

    def fake_build_table(data_dir, participant_ids, trials=None, skipped=None):
        return table[table["participant_id"].isin(participant_ids)].reset_index(drop=True)

    def fake_build_features(data_dir, part, trials):
        state["build_features_calls"] += 1
        pid = part["participant_id"].iloc[0]
        rng = np.random.default_rng(int(pid[1:]))
        x = rng.normal(size=(len(part), 310))
        x[:, 0] = part["rating_arousal"].to_numpy() - 5 + 0.2 * rng.normal(size=len(part))
        return x

    d6e_features._first_channels[:] = [[f"ch{i}" for i in range(62)]]
    monkeypatch.setattr(process, "JOB", "e2_models")
    monkeypatch.setattr(process, "ALL_PARTICIPANTS", True)
    monkeypatch.setattr(process, "participant_table", lambda: pd.DataFrame(index=pd.Index(ids, name="participant_id")))
    monkeypatch.setattr(process, "match_trials", lambda d: pd.DataFrame())
    monkeypatch.setattr(process, "build_table", fake_build_table)
    monkeypatch.setattr(d6e_features, "build_features", fake_build_features)
    monkeypatch.setattr(process, "save_covariances", lambda *a, **k: pytest.fail("E2 must not compute covariances"))
    return data_dir, tmp_path / "out", table, state


def test_e2_job_end_to_end(job, capsys):
    data_dir, out_dir, table, state = job
    process.process(data_dir, out_dir)
    log = capsys.readouterr().out
    assert state["build_features_calls"] == N_PEOPLE  # once per participant
    assert "EEG band powers: 180 of 180 trials have the 310 numbers" in log and "=== Experiment E2 ===" in log
    for name in ("d6e2_results.csv", "d6e2_comparisons.csv", "d6e2_folds.csv", "d6e2_predictions.csv",
                 "d6_features.csv", "d6e_eeg310_index.csv", "d6e_eeg310_columns.csv"):
        assert (out_dir / name).is_file(), name
    assert not (out_dir / "d6e1_results.csv").exists()  # E1 is not run in this job
    assert not (out_dir / "d6e_eeg310.npy").exists() and not (out_dir / "features").exists()  # big files removed
    # column 0 of the 310 numbers holds the rating: the ridge model finds it only if every participant's numbers
    # sit next to his own trials (the rows are those of the table)
    results = pd.read_csv(out_dir / "d6e2_results.csv").set_index(["target", "model"])["R2"]
    assert results["t2", "ridge_eeg"] > 0.2
    assert {"ridge_physio", "ridge_both", "rbf_eeg", "rbf_physio", "rbf_both"} <= set(results.loc["t2"].index)
    assert len(pd.read_csv(out_dir / "d6e2_predictions.csv")) == len(table)


def test_e2_job_stops_itself_when_it_is_too_slow(job, monkeypatch, capsys):
    data_dir, out_dir, table, _ = job
    monkeypatch.setattr(process, "E2_JOB_LIMIT_S", 0)  # no time left for the models
    process.process(data_dir, out_dir)
    log = capsys.readouterr().out
    assert "E2 needs about" in log and "E2 stopped. The features and the 310 numbers are kept." in log
    assert (out_dir / "d6_features.csv").is_file() and (out_dir / "d6e_eeg310.npy").is_file()  # nothing lost
    assert not (out_dir / "d6e2_results.csv").exists()


def test_e1_job_is_not_changed(job, monkeypatch, capsys):
    """JOB = "e1_models" still computes the 310 numbers and runs E1, not E2."""
    data_dir, out_dir, _, state = job
    monkeypatch.setattr(process, "JOB", "e1_models")
    process.process(data_dir, out_dir)
    assert state["build_features_calls"] == N_PEOPLE
    assert (out_dir / "d6e1_results.csv").is_file() and not (out_dir / "d6e2_results.csv").exists()
