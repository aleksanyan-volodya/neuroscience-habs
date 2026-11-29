"""d6t_models.py (part 3): same numbers as the earlier files, no leak, partial jobs, the files (fake data)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

import d6_labram_embeddings
import d6c_models
import d6t_models as m
from d6_02_models import EEG, PHYSIO
from d6b_01_covariances import index_path
from trials import KEY

N_PEOPLE, PER, N_CH, N_EMB = 24, 20, 5, 12


def synthetic(emb_signal=0.0, video_effect=1.0, seed=0):
    """Features, covariances (N_CH channels), embeddings and their keys, for N_PEOPLE x PER trials.

    The rating = a style per person + an effect of the video + emb_signal * (column 0 of the embedding) + noise.
    The embedding signal is the part of the rating that a model of the signals can find beyond the video.
    """
    rng = np.random.default_rng(seed)
    n = N_PEOPLE * PER
    people = np.repeat([f"P{i:03d}" for i in range(N_PEOPLE)], PER)
    video = np.tile([f"v{k % 5}.mp4" for k in range(PER)], N_PEOPLE)
    effect = {f"v{k}.mp4": video_effect * (k - 2) for k in range(5)}
    style = np.repeat(rng.normal(size=N_PEOPLE), PER)
    emb = rng.normal(size=(n, N_EMB))
    rating = np.clip(np.round(5 + style + np.array([effect[v] for v in video]) + emb_signal * emb[:, 0]
                              + rng.normal(size=n)), 1, 9)
    table = pd.DataFrame({"participant_id": people, "start_marker": np.tile(np.arange(PER), N_PEOPLE), "video": video,
                          "rating_arousal": rating, "in_file": True})
    table["arousal_z"] = table.groupby("participant_id")["rating_arousal"].transform(lambda r: (r - r.mean()) / r.std())
    for name in EEG + PHYSIO:
        table[name] = rng.normal(size=n)
    a = rng.normal(size=(n, N_CH, N_CH))
    covs = np.einsum("nij,nkj->nik", a, a) / N_CH + np.eye(N_CH)  # positive definite
    return table, covs, emb


def write_inputs(tmp_path, table, covs, emb):
    features, cov_path = tmp_path / "d6_features.csv", tmp_path / "d6b_covariances.npy"
    table.to_csv(features, index=False)
    np.save(cov_path, covs)
    table[KEY].to_csv(index_path(cov_path), index=False)
    emb_path, trials_path = tmp_path / "labram_embeddings.npy", tmp_path / "labram_trials.csv"
    np.save(emb_path, emb)
    table[KEY].to_csv(trials_path, index=False)
    return features, cov_path, emb_path, trials_path


def run_job(tmp_path, table, covs, emb, **kwargs):
    features, cov_path, emb_path, trials_path = write_inputs(tmp_path, table, covs, emb)
    out = tmp_path / "out"
    m.run(features, cov_path, emb_path, trials_path, out, n_boot=50, **kwargs)
    return out


# ---------------------------------------------------------------- ridge shared between targets

def test_shared_ridge_gives_the_numbers_of_two_block_ridge():
    rng = np.random.default_rng(1)
    xe, xp = rng.normal(size=(80, 15)), rng.normal(size=(80, 5))
    xe[3, 2] = np.nan  # a NaN is replaced by the training median, as in d6c_models
    xe_val, xp_val = rng.normal(size=(30, 15)), rng.normal(size=(30, 5))
    shared = m.SharedRidge(xe, xp)
    for seed in (2, 3):  # two different targets on the same training rows
        y, y_val = np.random.default_rng(seed).normal(size=80) + 2, np.random.default_rng(seed + 9).normal(size=30)
        own, ref = shared.target(y), d6c_models.TwoBlockRidge(xe, xp, y)
        for model, lam_e, lam_p in [("eeg", 10.0, None), ("physio", None, 3.0), ("both", 10.0, 3.0)]:
            np.testing.assert_allclose(own.predict(xe_val, xp_val, model, lam_e, lam_p), ref.predict(xe_val, xp_val, model, lam_e, lam_p),
                                       rtol=1e-9, atol=1e-9)
        got, want = own.sse_grids(xe_val, xp_val, y_val), ref.sse_grids(xe_val, xp_val, y_val)
        for key in want:
            np.testing.assert_allclose(got[key], want[key], rtol=1e-9)


def test_shared_ridge_target_does_not_change_the_base():
    rng = np.random.default_rng(1)
    xe, xp = rng.normal(size=(40, 6)), rng.normal(size=(40, 5))
    shared = m.SharedRidge(xe, xp)
    first = shared.target(rng.normal(size=40) + 100)
    u_first = first.u.copy()
    shared.target(rng.normal(size=40) - 100)  # another target must not change the first one
    np.testing.assert_array_equal(first.u, u_first)


# ---------------------------------------------------------------- the residual target (T6): no leak

def test_residual_pair_validation_rows_use_the_fit_rows_only():
    rng = np.random.default_rng(0)
    g_fit, v_fit, y_fit = np.repeat(["A", "B", "C"], 4), np.tile(["v1", "v2"], 6), rng.normal(size=12)
    v_val = np.array(["v1", "v2", "v3"])
    y_val = np.array([1.0, 2.0, 3.0])
    _, r_val, vm_val = m.residual_pair(y_fit, y_val, g_fit, v_fit, v_val)
    np.testing.assert_allclose(r_val, y_val - vm_val)
    assert vm_val[2] == pytest.approx(y_fit.mean())  # a video never seen: the mean of the fit rows
    _, r_val_2, vm_val_2 = m.residual_pair(y_fit, y_val + 1000, g_fit, v_fit, v_val)  # a huge validation rating
    np.testing.assert_allclose(vm_val_2, vm_val)  # video_mean does not use it


def test_residual_pair_fit_rows_do_not_use_their_own_person():
    rng = np.random.default_rng(0)
    g_fit, v_fit = np.repeat(["A", "B", "C", "D"], 5), np.tile(["v1", "v2", "v3", "v4", "v5"], 4)
    y_fit = rng.normal(size=20)
    r_fit, _, _ = m.residual_pair(y_fit, np.zeros(1), g_fit, v_fit, np.array(["v1"]))
    changed = y_fit.copy()
    own = g_fit == "A"
    changed[own] += 50  # the ratings of A change by 50
    r_changed, _, _ = m.residual_pair(changed, np.zeros(1), g_fit, v_fit, np.array(["v1"]))
    vm = y_fit - r_fit
    vm_changed = changed - r_changed
    np.testing.assert_allclose(vm_changed[own], vm[own])  # the video_mean of A's rows does not move
    assert not np.allclose(vm_changed[~own], vm[~own])  # the ones of the others do: they use A's ratings


def test_a_test_rating_never_enters_a_training_target():
    """Changing the ratings of the test participants changes none of the training targets of the fold."""
    table, covs, emb = synthetic()
    groups = table["participant_id"].to_numpy()
    train_idx, test_idx = next(GroupKFold(n_splits=5).split(table, groups=groups))
    before, _ = m.fold_targets(table, train_idx, test_idx)
    changed = table.copy()
    changed.loc[test_idx, "rating_arousal"] += 3.0
    after, _ = m.fold_targets(changed, train_idx, test_idx)
    np.testing.assert_allclose(after["t2"][0], before["t2"][0])  # t2 of the training rows: training statistics only
    r_before = m.residual_pair(before["t2"][0], before["t2"][1], groups[train_idx], table["video"].to_numpy()[train_idx],
                               table["video"].to_numpy()[test_idx])
    r_after = m.residual_pair(after["t2"][0], after["t2"][1], groups[train_idx], table["video"].to_numpy()[train_idx],
                              table["video"].to_numpy()[test_idx])
    np.testing.assert_allclose(r_after[0], r_before[0])  # residual of the training rows
    np.testing.assert_allclose(r_after[2], r_before[2])  # video_mean of the test rows


# ---------------------------------------------------------------- the run

def test_run_files_and_signal(tmp_path):
    """The rating depends on the video and on column 0 of the embedding: l_eeg finds it on t1, t2 and on the residual."""
    table, covs, emb = synthetic(emb_signal=1.5)
    out = run_job(tmp_path, table, covs, emb)
    for name in ("d6t_results.csv", "d6t_comparisons.csv", "d6t_folds.csv", "d6t_predictions.csv"):
        assert (out / name).is_file(), name
    results = pd.read_csv(out / "d6t_results.csv").set_index(["analysis", "model"])
    assert set(results.index.get_level_values("analysis")) == {"t1", "t2", "t6"}
    assert set(results.loc["t2"].index) == set(m.MODELS) | {"video_mean"} and set(results.loc["t6"].index) == set(m.MODELS)
    assert (results["job_status"] == "COMPLETE").all()
    assert results.loc[("t2", "l_eeg"), "R2"] > 0.15 and results.loc[("t1", "l_eeg"), "R2"] > 0.15
    assert results.loc[("t6", "l_eeg"), "R2"] > 0.1 and results.loc[("t6", "l_eeg"), "R2_low"] > 0  # beyond the video
    assert abs(results.loc[("t2", "a_eeg"), "R2"]) < 0.1 and abs(results.loc[("t6", "b_eeg"), "R2"]) < 0.1  # noise
    assert results.loc[("t6", "l_eeg"), "reading"].startswith("interval above 0")
    assert results.loc[("t2", "video_mean"), "R2"] > 0.2  # the video has an effect
    predictions = pd.read_csv(out / "d6t_predictions.csv")
    assert len(predictions) == len(table) and predictions[[f"l_both_2_{a}" for a in m.ANALYSES]].notna().all().all()
    assert (predictions["fold"] >= 0).all()
    folds = pd.read_csv(out / "d6t_folds.csv")
    assert len(folds) == 5 * 3 and set(folds["analysis"]) == {"t1", "t2", "t6"}
    assert (folds[folds["analysis"] == "t1"]["t2_train_mean"].isna()).all()
    comparisons = pd.read_csv(out / "d6t_comparisons.csv")
    assert {"t1", "t2", "t6"} == set(comparisons["analysis"]) and len(comparisons) == 2 * len(m.COMPARISONS) + len(m.COMPARISONS_T6)


def test_run_gives_the_same_numbers_as_d6c_models_for_a_and_b_on_t1(tmp_path):
    """d6c_models (experiment C) and d6t_models fit a_*, physio and b_* in the same way: same trials, same folds, same R2."""
    table, covs, emb = synthetic(emb_signal=1.0, seed=4)
    out = run_job(tmp_path, table, covs, emb)
    d6c_dir = tmp_path / "c"
    features, cov_path, _, _ = write_inputs(tmp_path, table, covs, emb)
    d6c_models.run(features, cov_path, d6c_dir, n_boot=50)
    ours = pd.read_csv(out / "d6t_results.csv").set_index(["analysis", "model"])["R2"]
    theirs = pd.read_csv(d6c_dir / "d6c_results.csv").set_index("model")["R2"]
    for model in ("a_eeg", "physio", "a_both_1", "a_both_2", "b_eeg", "b_both_1", "b_both_2", "video_mean"):
        assert ours["t1", model] == pytest.approx(theirs[model], abs=1e-9), model


def test_partial_job_keeps_the_finished_folds(tmp_path, capsys):
    table, covs, emb = synthetic(emb_signal=1.5)
    import time

    out = run_job(tmp_path, table, covs, emb, deadline=time.time() + 1)  # no time for a second fold
    log = capsys.readouterr().out
    assert "PARTIAL: fold 2/5 not started" in log and "Status: PARTIAL (1 of 5 folds)" in log
    results = pd.read_csv(out / "d6t_results.csv")
    assert results["job_status"].str.startswith("PARTIAL (1 of 5").all()
    predictions = pd.read_csv(out / "d6t_predictions.csv")
    assert len(predictions) == len(table) and predictions["l_both_2_t2"].notna().sum() == (predictions["fold"] == 0).sum()
    assert (predictions["fold"] == -1).sum() > 0 and predictions.loc[predictions["fold"] == -1, "l_both_2_t2"].isna().all()
    assert len(pd.read_csv(out / "d6t_folds.csv")) == 3


def test_a_trial_without_covariance_or_embedding_is_dropped(tmp_path, capsys):
    table, covs, emb = synthetic()
    covs[4] = np.nan  # no covariance matrix for trial 4
    features, cov_path, emb_path, trials_path = write_inputs(tmp_path, table, covs, emb)
    keys = pd.read_csv(trials_path).drop(index=[7, 8])  # no embedding for trials 7 and 8
    np.save(emb_path, emb[keys.index.to_numpy()])
    keys.to_csv(trials_path, index=False)
    loaded, a_block, covs_kept, embeddings = m.load_all(features, cov_path, emb_path, trials_path)
    assert len(loaded) == len(table) - 3 and len(a_block) == len(covs_kept) == len(embeddings) == len(loaded)
    assert not loaded.set_index(KEY).index.isin(table.loc[[4, 7, 8], KEY].set_index(KEY).index).any()
    # the z-score of the embedding is within each participant (mean 0)
    means = pd.DataFrame(embeddings).groupby(loaded["participant_id"].to_numpy()).mean().abs().max().max()
    assert means < 1e-9


def test_too_few_participants_stops(tmp_path):
    table, covs, emb = synthetic()
    keep = table["participant_id"].isin([f"P{i:03d}" for i in range(4)]).to_numpy()
    with pytest.raises(ValueError, match="too few"):
        run_job(tmp_path, table[keep].reset_index(drop=True), covs[keep], emb[keep])


# ---------------------------------------------------------------- the embeddings of discovery only

def test_embeddings_for_keeps_only_the_wanted_participants(tmp_path, monkeypatch):
    seen = {}

    def fake_run(data_dir, out_dir, first, limit, budget):
        trials = pd.DataFrame({"participant_id": ["P001", "P002", "P003"], "has_recording": True, "in_file": True})
        seen["chosen"] = d6_labram_embeddings.choose_participants(trials, ["P001", "P002", "P003"], first, limit)
        seen["budget"] = budget

    monkeypatch.setattr(d6_labram_embeddings, "run", fake_run)
    original = d6_labram_embeddings.choose_participants
    m.embeddings_for(tmp_path, tmp_path / "labram", ["P001", "P003"], 600)
    assert seen["chosen"] == ["P001", "P003"] and seen["budget"] == 600
    assert d6_labram_embeddings.choose_participants is original  # put back
    # also put back after an error
    monkeypatch.setattr(d6_labram_embeddings, "run", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        m.embeddings_for(tmp_path, tmp_path / "labram", ["P001"], 600)
    assert d6_labram_embeddings.choose_participants is original
