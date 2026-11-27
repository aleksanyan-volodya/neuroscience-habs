"""process.py, JOB = "e3a_models" or "e3b_models": the 310 numbers per participant, their join, and E3 in the same job
(fake data, no BDF)."""

import numpy as np
import pandas as pd
import pytest

import d6_01_features
import d6e3_models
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
    monkeypatch.setattr(process, "ALL_PARTICIPANTS", True)
    monkeypatch.setattr(process, "participant_table", lambda: pd.DataFrame(index=pd.Index(ids, name="participant_id")))
    monkeypatch.setattr(process, "match_trials", lambda d: pd.DataFrame())
    monkeypatch.setattr(process, "build_table", fake_build_table)
    monkeypatch.setattr(d6e_features, "build_features", fake_build_features)
    monkeypatch.setattr(process, "save_covariances", lambda *a, **k: pytest.fail("E3 must not compute covariances"))
    # a small XGBoost search, so that the test takes seconds
    monkeypatch.setattr(d6e3_models, "COMBOS", [dict(max_depth=3, learning_rate=0.3, subsample=1.0, colsample_bytree=1.0,
                                                      min_child_weight=1, reg_lambda=1)])
    monkeypatch.setattr(d6e3_models, "N_ESTIMATORS_MAX", 40)
    monkeypatch.setattr(d6e3_models, "EARLY_STOPPING_ROUNDS", 5)
    return data_dir, tmp_path / "out", table, state


@pytest.mark.parametrize("name,prefix,models", [
    ("e3_models", "d6e3", {"ridge_eeg", "ridge_physio", "ridge_both", "xgb_eeg", "xgb_physio", "xgb_both", "video_mean"}),
    ("e3a_models", "d6e3a", {"ridge_eeg", "ridge_physio", "xgb_eeg", "xgb_physio", "video_mean"}),
    ("e3b_models", "d6e3b", {"ridge_both", "xgb_both", "video_mean"}),
])
def test_e3_job_end_to_end(job, monkeypatch, capsys, name, prefix, models):
    data_dir, out_dir, table, state = job
    monkeypatch.setattr(process, "JOB", name)
    process.process(data_dir, out_dir)
    log = capsys.readouterr().out
    assert state["build_features_calls"] == N_PEOPLE  # once per participant
    assert "EEG band powers: 180 of 180 trials have the 310 numbers" in log and f"=== Experiment E3, job {name.split('_')[0]} ===" in log
    for file in (f"{prefix}_results.csv", f"{prefix}_comparisons.csv", f"{prefix}_folds.csv", f"{prefix}_predictions.csv",
                 "d6_features.csv", "d6e_eeg310_index.csv", "d6e_eeg310_columns.csv"):
        assert (out_dir / file).is_file(), file
    assert not list(out_dir.glob("d6e1_*")) and not list(out_dir.glob("d6e2_*"))  # E1 and E2 are not run in this job
    for other in {"d6e3", "d6e3a", "d6e3b"} - {prefix}:
        assert not list(out_dir.glob(f"{other}_*"))  # the other E3 jobs are not run either
    assert not (out_dir / "d6e_eeg310.npy").exists() and not (out_dir / "features").exists()  # big files removed
    # column 0 of the 310 numbers holds the rating: ridge finds it only if every participant's numbers sit next to
    # his own trials (the rows are those of the table)
    results = pd.read_csv(out_dir / f"{prefix}_results.csv").set_index(["target", "model"])["R2"]
    assert set(results.loc["t2"].index) == models
    ridge = "ridge_both" if prefix == "d6e3b" else "ridge_eeg"
    assert results["t2", ridge] > 0.2
    assert len(pd.read_csv(out_dir / f"{prefix}_predictions.csv")) == len(table)


def test_e3_job_saves_the_finished_folds_when_it_is_too_slow(job, monkeypatch, capsys):
    data_dir, out_dir, table, _ = job
    monkeypatch.setattr(process, "JOB", "e3b_models")
    monkeypatch.setattr(process, "E3_JOB_LIMIT_S", 0)  # no time left: the job stops after its first fold
    process.process(data_dir, out_dir)
    log = capsys.readouterr().out
    assert "Time guard" in log and "PARTIAL: 1 of 5 folds finished" in log
    assert (out_dir / "d6e3b_results.csv").is_file() and (out_dir / "d6_features.csv").is_file()  # saved, nothing lost
    assert (pd.read_csv(out_dir / "d6e3b_results.csv")["folds_done"] == 1).all()


def test_e3_jobs_are_known_to_process():
    """The two JOB names, the time limit and the dispatch to d6e3_models exist; the other jobs are not changed."""
    assert process.E3_JOB_LIMIT_S == 55 * 60
    assert {"e3", "e3a", "e3b"} == set(d6e3_models.JOBS)
    for name in ("e3_models", "e3a_models", "e3b_models"):
        assert name.split("_")[0] in d6e3_models.JOBS  # the key process.py gives to run_in_job


@pytest.mark.parametrize("name", ["e1_models"])
def test_the_other_jobs_are_not_changed(job, monkeypatch, name):
    """JOB = "e1_models" still computes the 310 numbers and runs E1, not E3."""
    data_dir, out_dir, _, state = job
    monkeypatch.setattr(process, "JOB", name)
    process.process(data_dir, out_dir)
    assert state["build_features_calls"] == N_PEOPLE
    assert (out_dir / "d6e1_results.csv").is_file() and not list(out_dir.glob("d6e3*"))
