"""d6w_models.py: the same numbers as E1, the windows, the two normalisations, no leak, the files (fake data)."""

import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

import d6_01_features
import d6_02_models
import d6e1_models
import d6e_features
import d6w_features as feats
import d6w_models as m
from trials import KEY

N_PEOPLE, PER, SESSIONS = 30, 20, 2


def synthetic(brain_signal=None, halves_weight=0.0, seed=0, sessions=SESSIONS):
    """A feature table, the numbers of the five windows and of the two halves. All noise except:

    brain_signal = (window index, weight): the rating depends on column 0 of that window;
    halves_weight: the rating depends on the first number of body_halves.
    Each participant has `sessions` sessions (files). The rating also has a style per person.
    """
    rng = np.random.default_rng(seed)
    n = N_PEOPLE * PER
    people = np.repeat([f"P{i:03d}" for i in range(N_PEOPLE)], PER)
    day = np.tile(np.repeat(np.arange(sessions), PER // sessions), N_PEOPLE)
    brain = rng.normal(size=(n, 5, 310))
    halves = rng.normal(size=(n, 8))
    style = np.repeat(rng.normal(size=N_PEOPLE), PER)
    mean = 5 + style + halves_weight * halves[:, 0]
    if brain_signal is not None:
        mean = mean + brain_signal[1] * brain[:, brain_signal[0], 0]
    rating = np.clip(np.round(mean + rng.normal(size=n)), 1, 9)
    table = pd.DataFrame({"participant_id": people, "start_marker": np.tile(np.arange(PER), N_PEOPLE),
                          "video": np.tile([f"v{k % 6}.mp4" for k in range(PER)], N_PEOPLE), "rating_arousal": rating,
                          "in_file": True, "day": day, "file": [f"PREPROCESSED/{p}/day{d}.bdf" for p, d in zip(people, day)]})
    table["arousal_z"] = table.groupby("participant_id")["rating_arousal"].transform(lambda r: (r - r.mean()) / r.std())
    for name in d6_02_models.EEG:  # the 5 EEG numbers of E1: only used to run E1 itself in a test
        table[name] = rng.normal(size=n)
    for name in m.PHYSIO_RAW:  # the 5 body numbers over 10 s: noise, with their z-score per person
        table[name] = 10 + rng.normal(size=n)
    table = table.join(d6_01_features.zscore_within(table, m.PHYSIO_RAW))
    return table, brain, halves


def write_inputs(tmp_path, table, brain, halves):
    """The three files that d6w_features leaves and d6_features.csv; returns (features path, brain path)."""
    features = tmp_path / "d6_features.csv"
    table.drop(columns=["file", "day"]).to_csv(features, index=False)
    brain_path = tmp_path / "d6w_brain.npy"
    np.save(brain_path, brain)
    np.save(feats.halves_path(brain_path), halves)
    table[KEY].assign(file=table["file"]).to_csv(feats.index_path(brain_path), index=False)
    return features, brain_path


def r2_of(pred, target, model):
    y = pred[target]["y"].to_numpy()
    return d6_02_models.r2(y, pred[target][model].to_numpy())


def test_zscore_by_group_is_the_zscore_of_e1():
    rng = np.random.default_rng(0)
    values = rng.normal(size=(60, 7)) * rng.uniform(1, 9, 7) + 4
    values[rng.random(values.shape) < 0.1] = np.nan
    people = np.repeat(["a", "b", "c"], 20)
    np.testing.assert_array_equal(m.zscore_by_group(values, people), d6e_features.zscore_by_participant(values, people))


def test_the_normalisation_per_session_removes_the_baseline_of_each_session_and_never_mixes_people():
    table, brain, halves = synthetic(sessions=2)
    brain[:, 0, 0] += 4.0 * (2 * table["day"].to_numpy() - 1)  # a different baseline in each session
    per_session = m.normalised_blocks(table, brain, halves, "session")["brain_0_10"][:, 0]
    per_person = m.normalised_blocks(table, brain, halves, "person")["brain_0_10"][:, 0]
    for _, rows in table.groupby("file").groups.items():
        assert abs(per_session[rows].mean()) < 1e-9 and per_session[rows].std(ddof=1) == pytest.approx(1)
    day_gap = abs(per_person[table["day"] == 0].mean() - per_person[table["day"] == 1].mean())
    assert day_gap > 1.0  # per person, the gap between the two sessions stays
    for _, rows in table.groupby("participant_id").groups.items():
        assert abs(per_person[rows].mean()) < 1e-9  # per person: mean 0 over the person, not over the session


def test_a_session_with_one_trial_gives_nan_not_a_fake_value():
    table, brain, halves = synthetic(sessions=1)
    table.loc[0, "file"] = "PREPROCESSED/P000/alone.bdf"  # one trial alone in its session
    blocks = m.normalised_blocks(table, brain, halves, "session")
    assert np.isnan(blocks["brain_1_10"][0]).all() and np.isnan(blocks["body_halves"][0]).all()
    assert np.isfinite(blocks["brain_1_10"][1:]).all()


def test_with_the_normalisation_per_person_the_numbers_of_e1_come_back():
    """brain_0_10 = e1, body_10 = physio, F0 = e1_both_2, video_mean: the same predictions as d6e1_models on the same rows."""
    table, brain, halves = synthetic(brain_signal=(0, 1.0), seed=1)
    blocks = m.normalised_blocks(table, brain, halves, "person")
    mine, _ = m.cross_validate(table, blocks, 5)
    e1, _ = d6e1_models.cross_validate(table, blocks["brain_0_10"], 5)
    for t in m.TARGET_KEYS:
        for mine_name, e1_name in [("brain_0_10", "e1"), ("body_10", "physio"), ("F0", "e1_both_2"), ("video_mean", "video_mean"), ("y", "y")]:
            np.testing.assert_allclose(mine[t][mine_name], e1[t][e1_name], rtol=1e-9, atol=1e-12, err_msg=f"{t} {mine_name}")


def test_pure_noise_gives_r2_near_zero_for_every_model_and_both_normalisations():
    table, brain, halves = synthetic(seed=2)
    for norm in m.NORMS:
        pred, _ = m.cross_validate(table, m.normalised_blocks(table, brain, halves, norm), 5)
        for t in m.TARGET_KEYS:
            for name in m.MODELS[:-1]:
                assert abs(r2_of(pred, t, name)) < 0.03, (norm, t, name, r2_of(pred, t, name))


def test_a_signal_in_one_window_and_one_in_the_halves_are_found_by_the_models_that_hold_them_only():
    """The rating depends on column 0 of the window 4_7 and on the first body half number; everything else is noise."""
    table, brain, halves = synthetic(brain_signal=(3, 1.5), halves_weight=1.5, seed=3)
    pred, _ = m.cross_validate(table, m.normalised_blocks(table, brain, halves, "person"), 5)
    r2 = {name: r2_of(pred, "t2", name) for name in m.MODELS}
    for name in ("brain_4_7", "body_halves", "F2", "F3"):  # F2 holds the halves, F3 the halves and the three windows
        assert r2[name] > 0.1, (name, r2[name])
    for name in ("brain_0_10", "brain_1_10", "brain_1_4", "brain_7_10", "body_10", "F0", "F1"):  # not the window 4_7, not the halves
        assert abs(r2[name]) < 0.03, (name, r2[name])
    # F3 holds 930 numbers for one useful column, so the ridge dilutes the signal (the risk of F3 written in the plan)
    assert r2["F3"] < r2["body_halves"] + r2["brain_4_7"]


def test_the_session_normalisation_finds_a_signal_that_the_session_baselines_hide():
    table, brain, halves = synthetic(brain_signal=(0, 1.5), seed=5)
    brain[:, 0, 0] += 4.0 * (2 * table["day"].to_numpy() - 1)  # added after the rating: the baseline carries no rating
    r2 = {}
    for norm in m.NORMS:
        pred, _ = m.cross_validate(table, m.normalised_blocks(table, brain, halves, norm), 5)
        r2[norm] = r2_of(pred, "t2", "brain_0_10")
    assert r2["session"] > 0.2 and r2["session"] > r2["person"] + 0.1


def test_no_rating_of_a_test_participant_reaches_the_prediction_of_that_participant():
    """Scramble the ratings of the test participants of fold 0: nothing they hold changes their predictions (both targets)."""
    table, brain, halves = synthetic(brain_signal=(1, 1.0), seed=6)
    blocks = m.normalised_blocks(table, brain, halves, "session")
    pred, _ = m.cross_validate(table, blocks, 5)
    test_idx = next(GroupKFold(5).split(table, groups=table["participant_id"]))[1]
    changed = table.copy()
    rng = np.random.default_rng(0)
    changed.loc[test_idx, "rating_arousal"] = rng.integers(1, 10, len(test_idx))
    changed.loc[test_idx, "arousal_z"] = rng.normal(size=len(test_idx))
    blocks_changed = m.normalised_blocks(changed, brain, halves, "session")
    for name in blocks:  # the normalisation of the numbers uses no rating
        np.testing.assert_array_equal(blocks_changed[name], blocks[name])
    pred_changed, _ = m.cross_validate(changed, blocks_changed, 5)
    for t in m.TARGET_KEYS:
        assert not np.allclose(pred[t].loc[test_idx, "y"], pred_changed[t].loc[test_idx, "y"])  # the targets did change
        for name in m.MODELS:
            np.testing.assert_allclose(pred[t].loc[test_idx, name], pred_changed[t].loc[test_idx, name], err_msg=f"{t} {name}")


def test_the_two_normalisations_use_paired_draws_so_the_same_model_has_a_zero_difference():
    """One session per participant: the two normalisations are the same numbers, so every difference is exactly 0."""
    table, brain, halves = synthetic(brain_signal=(1, 1.0), seed=7, sessions=1)
    results, draws = {}, {}
    for norm in m.NORMS:
        pred, _ = m.cross_validate(table, m.normalised_blocks(table, brain, halves, norm), 5)
        results[norm], draws[norm] = m.score(pred["t2"], m.MODELS, 50, 0)
    for name in m.MODELS[:-1]:
        d = m.norm_difference(results, draws, name)
        assert d["delta_R2"] == pytest.approx(0, abs=1e-9) and d["low"] == pytest.approx(0, abs=1e-9) and d["high"] == pytest.approx(0, abs=1e-9)


def test_load_refuses_files_that_do_not_go_together_and_a_session_shared_by_two_people(tmp_path):
    table, brain, halves = synthetic()
    features, brain_path = write_inputs(tmp_path, table, brain, halves)
    np.save(brain_path, brain[:-1])  # one row short
    with pytest.raises(SystemExit, match="do not go together"):
        m.load(features, brain_path)
    np.save(brain_path, brain)
    shared = table.copy()
    shared.loc[shared["participant_id"] == "P001", "file"] = shared.loc[0, "file"]  # P001 and P000 in the same file
    shared[KEY].assign(file=shared["file"]).to_csv(feats.index_path(brain_path), index=False)
    with pytest.raises(SystemExit, match="belongs to several participants"):
        m.load(features, brain_path)


def test_the_trials_are_those_of_e1_a_trial_without_the_310_numbers_is_dropped_for_every_model(tmp_path):
    table, brain, halves = synthetic()
    brain[5] = np.nan  # a trial cut by the end of the file: no EEG number in any window
    table.loc[7, "in_file"] = False
    features, brain_path = write_inputs(tmp_path, table, brain, halves)
    _, _, _, keep = m.load(features, brain_path)
    assert (~keep).nonzero()[0].tolist() == [5, 7]


def test_the_full_run_writes_every_file_with_every_model_normalisation_and_target(tmp_path, capsys):
    table, brain, halves = synthetic(brain_signal=(1, 1.5), seed=8)
    features, brain_path = write_inputs(tmp_path, table, brain, halves)
    out = tmp_path / "out"
    m.run(features, brain_path, out, n_boot=30)
    log = capsys.readouterr().out
    results = pd.read_csv(out / "d6w_results.csv")
    assert len(results) == len(m.MODELS) * 2 * 2 and set(results["norm"]) == {"person", "session"}
    assert set(results["model"]) == set(m.MODELS) and {"R2_low", "R2_high", "MAE", "RMSE"} <= set(results.columns)
    assert len(pd.read_csv(out / "d6w_comparisons.csv")) == len(m.COMPARISONS) * 4
    assert len(pd.read_csv(out / "d6w_norm_comparisons.csv")) == (len(m.MODELS) - 1) * 2
    assert {"fold", "target", "norm", "lam_eeg_F3", "lam_physio_F3"} <= set(pd.read_csv(out / "d6w_folds.csv").columns)
    assert len(pd.read_csv(out / "d6w_predictions.csv")) == len(table)
    nan_share = pd.read_csv(out / "d6w_nan_share.csv")
    assert set(nan_share["block"]) == {f"brain_{k}" for k in feats.BRAIN_WINDOWS} | {"body_halves", "body_10"}
    assert "=== Checks against E1 on discovery" in log and "H3, target t2" in log
    assert "sessions, trials per session" in log
    assert "The number of trials is not the one of E1" in log  # a local test is not discovery


def test_run_in_job_never_raises_and_removes_the_big_files(tmp_path, monkeypatch, capsys):
    brain_path = tmp_path / "d6w_brain.npy"
    np.save(brain_path, np.zeros((2, 5, 310)))
    np.save(feats.halves_path(brain_path), np.zeros((2, 8)))
    (tmp_path / "features").mkdir()
    (tmp_path / "features" / "P000.csv").write_text("x")
    m.run_in_job(tmp_path, None)
    assert "Part 1 not run: no file of window numbers" in capsys.readouterr().out

    calls = []
    monkeypatch.setattr(m, "run", lambda *args: calls.append(args))
    m.run_in_job(tmp_path, brain_path)
    log = capsys.readouterr().out
    assert calls == [(tmp_path / "d6_features.csv", brain_path, tmp_path)] and "Big files removed" in log
    assert not brain_path.exists() and not (tmp_path / "features").exists() and feats.halves_path(brain_path).exists()

    np.save(brain_path, np.zeros((2, 5, 310)))
    monkeypatch.setattr(m, "run", lambda *args: sys.exit("The window files and the feature table do not go together."))
    m.run_in_job(tmp_path, brain_path)  # SystemExit and exceptions are logged, never raised
    assert "Part 1 failed" in capsys.readouterr().out and brain_path.exists()  # the arrays are kept after a failure
    monkeypatch.setattr(m, "run", lambda *args: 1 / 0)
    m.run_in_job(tmp_path, brain_path)
    assert "Part 1 failed" in capsys.readouterr().out


def test_clean_keeps_the_arrays_when_asked(tmp_path):
    brain_path = tmp_path / "d6w_brain.npy"
    np.save(brain_path, np.zeros((2, 5, 310)))
    m.clean(tmp_path, brain_path, keep_windows=True)
    assert brain_path.exists()
