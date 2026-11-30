"""d6h_models.py: the body blocks, the numbers of E1, no leak, the heart rate check, the files (fake data)."""

import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

import d6_01_features
import d6_02_models
import d6e1_models
import d6h_features as feats
import d6h_models as m
from trials import KEY

N_PEOPLE, PER = 30, 20


def synthetic(hrv_weight=0.0, gsr_weight=0.0, seed=0):
    """A feature table and the HRV array. All noise except:

    hrv_weight: the rating depends on ln RMSSD (column 0 of the HRV array);
    gsr_weight: the rating depends on the mean skin level (gsr_scl_mean).
    The rating also has a style per person. ecg_hr of the table is the heart rate that d6h_features would find (hr_again).
    """
    rng = np.random.default_rng(seed)
    n = N_PEOPLE * PER
    people = np.repeat([f"P{i:03d}" for i in range(N_PEOPLE)], PER)
    table = pd.DataFrame({"participant_id": people, "start_marker": np.tile(np.arange(PER), N_PEOPLE),
                          "video": np.tile([f"v{k % 6}.mp4" for k in range(PER)], N_PEOPLE), "in_file": True})
    for name in m.PHYSIO_RAW:  # the 5 body numbers over 10 s, with their z-score per person
        table[name] = 10 + rng.normal(size=n)
    table = table.join(d6_01_features.zscore_within(table, m.PHYSIO_RAW))
    for name in d6_02_models.EEG:  # the 5 EEG numbers of E1: only used to run E1 itself in a test
        table[name] = rng.normal(size=n)
    hrv = np.column_stack([3.5 + 0.4 * rng.normal(size=n), 3.7 + 0.3 * rng.normal(size=n), np.ones(n), table["ecg_hr"]])
    hrv_z = pd.Series(hrv[:, 0]).groupby(people).transform(lambda v: (v - v.mean()) / v.std()).to_numpy()
    style = np.repeat(rng.normal(size=N_PEOPLE), PER)
    mean = 5 + style + hrv_weight * hrv_z + gsr_weight * table["gsr_scl_mean_z"].to_numpy()
    table["rating_arousal"] = np.clip(np.round(mean + rng.normal(size=n)), 1, 9)
    table["arousal_z"] = table.groupby("participant_id")["rating_arousal"].transform(lambda r: (r - r.mean()) / r.std())
    return table, hrv


def write_inputs(tmp_path, table, hrv):
    features = tmp_path / "d6_features.csv"
    table.to_csv(features, index=False)
    hrv_path = tmp_path / "d6h_hrv.npy"
    np.save(hrv_path, hrv)
    table[KEY].to_csv(feats.index_path(hrv_path), index=False)
    return features, hrv_path


def r2_of(pred, target, model):
    return d6_02_models.r2(pred[target]["y"].to_numpy(), pred[target][model].to_numpy())


def test_the_blocks_have_the_columns_that_their_names_say():
    table, hrv = synthetic()
    blocks = m.numbers(table, hrv)
    assert {k: v.shape[1] for k, v in blocks.items()} == {"body_5": 5, "body_5_hrv": 7, "ecg_hr": 1, "ecg_hrv": 3, "hrv_only": 2,
                                                         "gsr": 2, "resp": 2}
    np.testing.assert_array_equal(blocks["body_5"], table[d6_02_models.PHYSIO].to_numpy())
    np.testing.assert_array_equal(blocks["ecg_hr"][:, 0], table["ecg_hr_z"])
    np.testing.assert_array_equal(blocks["gsr"], table[["gsr_scl_mean_z", "gsr_scl_slope_z"]].to_numpy())
    np.testing.assert_array_equal(blocks["resp"], table[["resp_rate_z", "resp_amp_z"]].to_numpy())
    np.testing.assert_array_equal(blocks["body_5_hrv"][:, 5:], blocks["hrv_only"])
    np.testing.assert_array_equal(blocks["ecg_hrv"][:, 1:], blocks["hrv_only"])
    assert set(m.BLOCKS) == set(blocks) and set(m.MODELS) == set(m.BLOCKS) | {"video_mean"}
    assert all(model in m.MODELS and reference in m.MODELS for model, reference in m.COMPARISONS)


def test_the_hrv_numbers_are_z_scored_within_each_person_and_nan_is_ignored():
    table, hrv = synthetic()
    hrv = hrv.copy()
    hrv[::7, 0] = np.nan
    hrv[:, 0] += np.repeat(np.arange(N_PEOPLE), PER)  # a different baseline per person
    z = m.numbers(table, hrv)["hrv_only"][:, 0]
    for _, rows in table.groupby("participant_id").groups.items():
        assert np.nanmean(z[rows]) == pytest.approx(0, abs=1e-9) and np.nanstd(z[rows], ddof=1) == pytest.approx(1)
    assert np.isnan(z[::7]).all() and np.isfinite(np.delete(z, np.arange(0, len(z), 7))).all()


def test_body_5_is_the_physio_model_of_e1_trial_by_trial():
    """The same predictions as d6e1_models on the same rows: body_5 = physio, video_mean, and the targets."""
    table, hrv = synthetic(hrv_weight=1.0, gsr_weight=0.5, seed=1)
    mine, _ = m.cross_validate(table, m.numbers(table, hrv), 5)
    eeg310 = np.random.default_rng(0).normal(size=(len(table), 310))
    e1, _ = d6e1_models.cross_validate(table, eeg310, 5)
    for t in m.TARGET_KEYS:
        for mine_name, e1_name in [("body_5", "physio"), ("video_mean", "video_mean"), ("y", "y")]:
            np.testing.assert_allclose(mine[t][mine_name], e1[t][e1_name], rtol=1e-9, atol=1e-12, err_msg=f"{t} {mine_name}")


def test_pure_noise_gives_r2_near_zero_for_every_model():
    table, hrv = synthetic(seed=2)
    pred, _ = m.cross_validate(table, m.numbers(table, hrv), 5)
    for t in m.TARGET_KEYS:
        for name in m.BLOCKS:
            assert abs(r2_of(pred, t, name)) < 0.03, (t, name, r2_of(pred, t, name))


def test_a_signal_in_the_hrv_is_found_only_by_the_blocks_that_hold_it():
    table, hrv = synthetic(hrv_weight=1.5, seed=3)
    pred, _ = m.cross_validate(table, m.numbers(table, hrv), 5)
    r2 = {name: r2_of(pred, "t2", name) for name in m.BLOCKS}
    for name in ("hrv_only", "ecg_hrv", "body_5_hrv"):
        assert r2[name] > 0.1, (name, r2[name])
    for name in ("body_5", "ecg_hr", "gsr", "resp"):
        assert abs(r2[name]) < 0.03, (name, r2[name])


def test_a_signal_in_the_skin_level_is_found_by_the_blocks_that_hold_it_and_not_by_the_other_channels():
    table, hrv = synthetic(gsr_weight=1.5, seed=4)
    pred, _ = m.cross_validate(table, m.numbers(table, hrv), 5)
    r2 = {name: r2_of(pred, "t2", name) for name in m.BLOCKS}
    for name in ("gsr", "body_5", "body_5_hrv"):
        assert r2[name] > 0.1, (name, r2[name])
    for name in ("ecg_hr", "ecg_hrv", "hrv_only", "resp"):
        assert abs(r2[name]) < 0.03, (name, r2[name])
    assert r2["gsr"] > r2["body_5"] - 0.02  # the other four numbers are noise: they do not help


def test_no_rating_of_a_test_participant_reaches_the_prediction_of_that_participant():
    """Scramble the ratings of the test participants of fold 0: nothing they hold changes their predictions (both targets)."""
    table, hrv = synthetic(hrv_weight=1.0, seed=6)
    blocks = m.numbers(table, hrv)
    pred, _ = m.cross_validate(table, blocks, 5)
    test_idx = next(GroupKFold(5).split(table, groups=table["participant_id"]))[1]
    changed = table.copy()
    rng = np.random.default_rng(0)
    changed.loc[test_idx, "rating_arousal"] = rng.integers(1, 10, len(test_idx))
    changed.loc[test_idx, "arousal_z"] = rng.normal(size=len(test_idx))
    blocks_changed = m.numbers(changed, hrv)
    for name in blocks:  # the normalisation of the numbers uses no rating
        np.testing.assert_array_equal(blocks_changed[name], blocks[name])
    pred_changed, _ = m.cross_validate(changed, blocks_changed, 5)
    for t in m.TARGET_KEYS:
        assert not np.allclose(pred[t].loc[test_idx, "y"], pred_changed[t].loc[test_idx, "y"])  # the targets did change
        for name in m.MODELS:
            np.testing.assert_allclose(pred[t].loc[test_idx, name], pred_changed[t].loc[test_idx, name], err_msg=f"{t} {name}")


def test_load_keeps_the_trials_of_e1_and_refuses_files_that_do_not_go_together(tmp_path, capsys):
    table, hrv = synthetic()
    hrv[5, 2] = 0.0  # a trial whose window is cut by the end of the file
    table.loc[7, "in_file"] = False
    table.loc[9, "rating_arousal"] = np.nan
    features, hrv_path = write_inputs(tmp_path, table, hrv)
    _, _, keep = m.load(features, hrv_path)
    assert (~keep).nonzero()[0].tolist() == [5, 7, 9]
    assert "1 of them without a complete ECG window (dropped)" in capsys.readouterr().out
    np.save(hrv_path, hrv[:-1])  # one row short
    with pytest.raises(SystemExit, match="do not go together"):
        m.load(features, hrv_path)
    np.save(hrv_path, hrv)
    table[KEY].iloc[::-1].to_csv(feats.index_path(hrv_path), index=False)  # the rows are not in the same order
    with pytest.raises(SystemExit, match="do not go together"):
        m.load(features, hrv_path)
    table.drop(columns="gsr_scl_slope").to_csv(features, index=False)
    table[KEY].to_csv(feats.index_path(hrv_path), index=False)
    with pytest.raises(SystemExit, match="Columns not found"):
        m.load(features, hrv_path)


def test_the_heart_rate_check_finds_a_difference_and_a_nan_that_is_in_one_file_only(capsys):
    table, hrv = synthetic()
    keep = np.ones(len(table), dtype=bool)
    assert m.heart_rate_check(table, hrv, keep) == 0 and "OK" in capsys.readouterr().out
    other = hrv.copy()
    other[3, 3] += 0.5  # one heart rate differs
    other[4, 3] = np.nan  # one heart rate is NaN in only one file
    assert m.heart_rate_check(table, other, keep) == 2
    assert "DIFFERENT" in capsys.readouterr().out
    keep[3] = keep[4] = False  # the trials that are not kept do not count
    assert m.heart_rate_check(table, other, keep) == 0


def test_the_full_run_writes_every_file_with_every_model_and_target(tmp_path, capsys):
    table, hrv = synthetic(hrv_weight=1.5, seed=8)
    features, hrv_path = write_inputs(tmp_path, table, hrv)
    out = tmp_path / "out"
    m.run(features, hrv_path, out, n_boot=30)
    log = capsys.readouterr().out
    results = pd.read_csv(out / "d6h_results.csv")
    assert len(results) == len(m.MODELS) * 2 and set(results["model"]) == set(m.MODELS) and set(results["target"]) == {"t1", "t2"}
    assert {"R2", "R2_low", "R2_high", "MAE", "RMSE"} <= set(results.columns)
    assert len(pd.read_csv(out / "d6h_comparisons.csv")) == len(m.COMPARISONS) * 2
    assert {"fold", "target", "lam_physio_body_5", "lam_physio_resp"} <= set(pd.read_csv(out / "d6h_folds.csv").columns)
    predictions = pd.read_csv(out / "d6h_predictions.csv")
    assert len(predictions) == len(table) and {"y_t1", "y_t2", "body_5_t1", "hrv_only_t2", "video_mean_t2"} <= set(predictions.columns)
    assert set(pd.read_csv(out / "d6h_nan_share.csv")["number"]) == set(m.PHYSIO_RAW) | {"ecg_lnrmssd", "ecg_lnsdnn"}
    assert "=== Checks against E1 on discovery" in log and "Blocks whose R2 interval is above 0:" in log
    assert "=== Check: heart rate of d6_01_features and of d6h_features" in log
    assert "The number of trials is not the one of E1" in log  # a local test is not discovery
    by_t2 = results[results["target"] == "t2"].set_index("model")
    assert by_t2.loc["hrv_only", "R2_low"] > 0 >= by_t2.loc["body_5", "R2_low"]


def test_too_few_participants_stop_the_run(tmp_path):
    table, hrv = synthetic()
    keep_people = sorted(table["participant_id"].unique())[:4]
    rows = table["participant_id"].isin(keep_people).to_numpy()
    features, hrv_path = write_inputs(tmp_path, table[rows].reset_index(drop=True), hrv[rows])
    with pytest.raises(ValueError, match="too few"):
        m.run(features, hrv_path, tmp_path / "out", n_boot=10)


def test_run_in_job_never_raises_and_removes_the_big_files(tmp_path, monkeypatch, capsys):
    hrv_path = tmp_path / "d6h_hrv.npy"
    np.save(hrv_path, np.zeros((2, 4)))
    (tmp_path / "features").mkdir()
    (tmp_path / "features" / "P000.csv").write_text("x")
    m.run_in_job(tmp_path, None)
    assert "Part 5 not run: no file of HRV numbers" in capsys.readouterr().out

    calls = []
    monkeypatch.setattr(m, "run", lambda *args: calls.append(args))
    m.run_in_job(tmp_path, hrv_path)
    log = capsys.readouterr().out
    assert calls == [(tmp_path / "d6_features.csv", hrv_path, tmp_path)] and "Big files removed" in log
    assert not hrv_path.exists() and not (tmp_path / "features").exists()

    np.save(hrv_path, np.zeros((2, 4)))
    monkeypatch.setattr(m, "run", lambda *args: sys.exit("The HRV file and the feature table do not go together."))
    m.run_in_job(tmp_path, hrv_path)  # SystemExit and exceptions are logged, never raised
    assert "Part 5 failed" in capsys.readouterr().out and hrv_path.exists()  # the array is kept after a failure
    monkeypatch.setattr(m, "run", lambda *args: 1 / 0)
    m.run_in_job(tmp_path, hrv_path)
    assert "Part 5 failed" in capsys.readouterr().out
