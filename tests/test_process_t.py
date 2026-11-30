"""process.py, JOB = "t_models": features, covariances, embeddings and part 3 in the same job (fake data, no BDF)."""

import numpy as np
import pandas as pd
import pytest

import d6t_models
import process
from test_process_e1 import N_PEOPLE, fake_table

N_CH, N_EMB = 5, 8


@pytest.fixture
def job(monkeypatch, tmp_path):
    """process.process with fake participants. Covariances of 5 channels; the embedding of a trial holds the rating in column 0."""
    table = fake_table()
    ids = sorted(table["participant_id"].unique())
    data_dir = tmp_path / "data"
    for pid in ids:
        (data_dir / "PREPROCESSED" / pid).mkdir(parents=True)
    state = {"fail_cov_for": set(), "embedding_calls": [], "embedding_fail": False}

    def fake_build_table(data_dir, participant_ids, trials=None, skipped=None):
        return table[table["participant_id"].isin(participant_ids)].reset_index(drop=True)

    def fake_save_covariances(data_dir, part, trials, path):
        rng = np.random.default_rng(int(part["participant_id"].iloc[0][1:]))
        a = rng.normal(size=(len(part), N_CH, N_CH))
        covs = np.einsum("nij,nkj->nik", a, a) / N_CH + np.eye(N_CH)
        if part["participant_id"].iloc[0] in state["fail_cov_for"]:
            covs[:] = np.nan
        np.save(path, covs)

    def fake_embeddings_for(data_dir, embedding_dir, participants, budget):
        state["embedding_calls"].append(sorted(participants))
        embedding_dir.mkdir(parents=True, exist_ok=True)
        keep = table[table["participant_id"].isin(participants)]
        status = "ERROR: no GPU" if state["embedding_fail"] else "ok"
        pd.DataFrame({"participant_id": sorted(participants), "status": status}).to_csv(embedding_dir / "progress.csv", index=False)
        rng = np.random.default_rng(0)
        emb = rng.normal(size=(len(keep), N_EMB))
        emb[:, 0] = keep["rating_arousal"].to_numpy() - 5 + 0.2 * rng.normal(size=len(keep))
        np.save(embedding_dir / "labram_embeddings.npy", emb)
        keep[["participant_id", "start_marker", "video"]].to_csv(embedding_dir / "labram_trials.csv", index=False)
        (embedding_dir / "embeddings").mkdir()
        (embedding_dir / "embeddings" / "P000.npy").write_bytes(b"x")

    monkeypatch.setattr(process, "JOB", "t_models")
    monkeypatch.setattr(process, "ALL_PARTICIPANTS", True)
    monkeypatch.setattr(process, "N_CHANNELS", N_CH)
    monkeypatch.setattr(process, "participant_table", lambda: pd.DataFrame(index=pd.Index(ids, name="participant_id")))
    monkeypatch.setattr(process, "match_trials", lambda d: pd.DataFrame())
    monkeypatch.setattr(process, "build_table", fake_build_table)
    monkeypatch.setattr(process, "save_covariances", fake_save_covariances)
    monkeypatch.setattr(d6t_models, "embeddings_for", fake_embeddings_for)
    return data_dir, tmp_path / "out", table, state


def test_part_3_job_end_to_end(job, capsys):
    data_dir, out_dir, table, state = job
    process.process(data_dir, out_dir)
    log = capsys.readouterr().out
    assert "Covariance matrices: 180 of 180 trials have one" in log and "=== Part 3: B, T8 and T6 on discovery" in log
    assert "Status: COMPLETE" in log and "Checks against E1 on discovery" in log
    assert state["embedding_calls"] == [sorted(table["participant_id"].unique())]  # the participants of the table, once
    for name in ("d6t_results.csv", "d6t_comparisons.csv", "d6t_folds.csv", "d6t_predictions.csv", "d6_features.csv"):
        assert (out_dir / name).is_file(), name
    # the big files are gone (`habs get` refuses over 25 MB)
    assert not (out_dir / "d6b_covariances.npy").exists() and not (out_dir / "features").exists()
    assert not (out_dir / "labram" / "labram_embeddings.npy").exists() and not (out_dir / "labram" / "embeddings").exists()
    assert "Big files removed" in log
    # the rows of the embeddings are those of the table: column 0 holds the rating, so l_eeg finds it on t2 and on the residual
    results = pd.read_csv(out_dir / "d6t_results.csv").set_index(["analysis", "model"])["R2"]
    assert results["t2", "l_eeg"] > 0.2
    assert results["t6", "l_eeg"] > 0.05
    assert abs(results["t2", "a_eeg"]) < 0.1
    assert len(pd.read_csv(out_dir / "d6t_predictions.csv")) == len(table)


def test_a_participant_without_covariances_is_dropped_and_the_job_goes_on(job, capsys):
    data_dir, out_dir, table, state = job
    state["fail_cov_for"].add("P003")
    process.process(data_dir, out_dir)
    log = capsys.readouterr().out
    assert "Covariance matrices: 165 of 180 trials have one" in log
    predictions = pd.read_csv(out_dir / "d6t_predictions.csv")
    assert len(predictions) == 165 and "P003" not in set(predictions["participant_id"])  # his trials have no matrix: dropped
    assert len(pd.read_csv(out_dir / "d6_features.csv")) == 180  # the features of P003 are kept


def test_embedding_error_keeps_the_files_and_runs_no_model(job, capsys):
    data_dir, out_dir, table, state = job
    state["embedding_fail"] = True
    process.process(data_dir, out_dir)
    log = capsys.readouterr().out
    assert "Models not run: 12 participant(s) without embeddings" in log
    assert not (out_dir / "d6t_results.csv").exists()
    assert (out_dir / "d6_features.csv").is_file() and (out_dir / "d6b_covariances.npy").is_file()  # nothing is lost


def test_other_jobs_are_not_changed(job, monkeypatch):
    """JOB = "d6" does not run part 3."""
    data_dir, out_dir, _, state = job
    monkeypatch.setattr(process, "JOB", "d6")
    monkeypatch.setattr(process, "RUN_MODELS", False)
    process.process(data_dir, out_dir)
    assert state["embedding_calls"] == []
    assert not (out_dir / "d6t_results.csv").exists()


def test_all_participants_stays_false():
    """The job of part 3 is on discovery: ALL_PARTICIPANTS is not changed by this job."""
    assert process.ALL_PARTICIPANTS is False
    assert process.T_JOB_LIMIT_S == 55 * 60  # the value of JOB changes from one job to the next: it is not tested here
