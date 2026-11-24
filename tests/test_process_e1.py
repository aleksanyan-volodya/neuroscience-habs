"""process.py, JOB = "e1_models": the 310 numbers per participant, their join, and E1 in the same job (fake data, no BDF)."""

import numpy as np
import pandas as pd
import pytest

import d6_01_features
import d6e_features
import process
from trials import KEY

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
    state = {"fail_for": set(), "build_features_calls": 0}

    def fake_build_table(data_dir, participant_ids, trials=None, skipped=None):
        return table[table["participant_id"].isin(participant_ids)].reset_index(drop=True)

    def fake_build_features(data_dir, part, trials):
        state["build_features_calls"] += 1
        pid = part["participant_id"].iloc[0]
        if pid in state["fail_for"]:
            raise ValueError("a channel is missing")
        rng = np.random.default_rng(int(pid[1:]))
        x = rng.normal(size=(len(part), 310))
        x[:, 0] = part["rating_arousal"].to_numpy() - 5 + 0.2 * rng.normal(size=len(part))
        return x

    d6e_features._first_channels[:] = [[f"ch{i}" for i in range(62)]]
    monkeypatch.setattr(process, "JOB", "e1_models")
    monkeypatch.setattr(process, "ALL_PARTICIPANTS", True)
    monkeypatch.setattr(process, "participant_table", lambda: pd.DataFrame(index=pd.Index(ids, name="participant_id")))
    monkeypatch.setattr(process, "match_trials", lambda d: pd.DataFrame())
    monkeypatch.setattr(process, "build_table", fake_build_table)
    monkeypatch.setattr(d6e_features, "build_features", fake_build_features)
    monkeypatch.setattr(process, "save_covariances", lambda *a, **k: pytest.fail("E1 must not compute covariances"))
    return data_dir, tmp_path / "out", table, state


def test_e1_job_end_to_end(job, capsys):
    data_dir, out_dir, table, state = job
    process.process(data_dir, out_dir)
    log = capsys.readouterr().out
    assert state["build_features_calls"] == N_PEOPLE  # once per participant
    assert "EEG band powers: 180 of 180 trials have the 310 numbers" in log and "=== Experiment E1 ===" in log
    # E1 files are there; the big files are gone, the table of all participants stays
    for name in ("d6e1_results.csv", "d6e1_comparisons.csv", "d6e1_folds.csv", "d6e1_predictions.csv",
                 "d6_features.csv", "d6e_eeg310_index.csv", "d6e_eeg310_columns.csv"):
        assert (out_dir / name).is_file(), name
    assert not (out_dir / "d6e_eeg310.npy").exists() and not (out_dir / "features").exists()
    assert pd.read_csv(out_dir / "d6e_eeg310_columns.csv")["column"].iloc[0] == "eeg_ch0_delta_log"
    # the rows of the 310 numbers are those of the table: column 0 holds the rating, so e1 finds it on t2
    # only if every participant's numbers sit next to his own trials (R2 about 0.4 here: 180 trials only,
    # 309 columns of noise; with the rows shuffled it is about -0.02)
    results = pd.read_csv(out_dir / "d6e1_results.csv").set_index(["target", "model"])["R2"]
    assert results["t2", "e1"] > 0.2
    assert abs(results["t2", "ref_eeg"]) < 0.05
    assert {"physio", "ref_both_2", "e1_both_1", "e1_both_2"} <= set(results.loc["t2"].index)  # the fusions are in the job
    assert len(pd.read_csv(out_dir / "d6e1_predictions.csv")) == len(table)


def test_e1_job_keeps_going_when_one_participant_fails(job, capsys):
    data_dir, out_dir, table, state = job
    state["fail_for"].add("P003")
    process.process(data_dir, out_dir)
    log = capsys.readouterr().out
    assert "WARNING: no EEG band powers for this participant, 15 trials stay NaN." in log
    assert "EEG band powers: 165 of 180 trials have the 310 numbers" in log
    predictions = pd.read_csv(out_dir / "d6e1_predictions.csv")
    assert len(predictions) == 165 and "P003" not in set(predictions["participant_id"])  # trials without numbers are dropped
    assert len(pd.read_csv(out_dir / "d6_features.csv")) == 180  # the features of P003 are kept


def test_other_jobs_are_not_changed(job, monkeypatch, capsys):
    """JOB = "d6" does not compute or join the 310 numbers."""
    data_dir, out_dir, _, state = job
    monkeypatch.setattr(process, "JOB", "d6")
    monkeypatch.setattr(process, "COVARIANCES", False)
    monkeypatch.setattr(process, "RUN_MODELS", False)
    process.process(data_dir, out_dir)
    assert state["build_features_calls"] == 0
    assert not (out_dir / "d6e_eeg310.npy").exists()


def test_join_without_a_participant_file(tmp_path, capsys):
    tables = [fake_table().iloc[:5], fake_table().iloc[15:20]]
    per = tmp_path / "features"
    per.mkdir()
    np.save(per / "P000_eeg310.npy", np.zeros((5, 310)))  # P001's file is missing
    assert process.join_eeg310(per, ["P000", "P001"], tables, tmp_path) is None
    assert "E1 not run: 1 participant(s)" in capsys.readouterr().out
    assert (per / "P000_eeg310.npy").exists()  # nothing deleted when the join is not done


def test_join_with_a_wrong_shape(tmp_path, capsys):
    tables = [fake_table().iloc[:5]]
    per = tmp_path / "features"
    per.mkdir()
    np.save(per / "P000_eeg310.npy", np.zeros((4, 310)))  # one row short
    assert process.join_eeg310(per, ["P000"], tables, tmp_path) is None
    assert "has shape (4, 310) for 5 trials" in capsys.readouterr().out


def test_join_order_and_index(tmp_path):
    t = fake_table()
    tables = [t[t["participant_id"] == p].reset_index(drop=True) for p in ("P000", "P001")]
    per = tmp_path / "features"
    per.mkdir()
    for p, table in zip(("P000", "P001"), tables):
        np.save(per / f"{p}_eeg310.npy", np.full((len(table), 310), float(p[1:]) + 1))
    target = process.join_eeg310(per, ["P000", "P001"], tables, tmp_path)
    values = np.load(target)
    assert values.shape == (30, 310) and (values[:15] == 1).all() and (values[15:] == 2).all()
    keys = pd.read_csv(d6e_features.index_path(target))
    assert keys.equals(pd.concat([t[KEY] for t in tables], ignore_index=True))
    assert not list(per.glob("*_eeg310.npy"))  # per-participant files deleted
