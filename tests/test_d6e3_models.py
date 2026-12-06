"""d6e3_models.py: the 20 combinations, the early-stopping split, the inner choice, the final model, wiring of the two jobs,
no leak, pure noise, linear and non-linear signals, the time guard (finished folds are saved), the full run."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

import d6_02_models
import d6c_models
import d6e1_models
import d6e3_models as m
from d6e_features import index_path
from trials import KEY

REAL_COMBOS = list(m.COMBOS)  # the 20 combinations of the experiment, before the fast search of the fixture below
FAST_COMBOS = [
    dict(max_depth=3, learning_rate=0.3, subsample=1.0, colsample_bytree=1.0, min_child_weight=1, reg_lambda=1),
    dict(max_depth=5, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, min_child_weight=5, reg_lambda=10),
]
JOBS = sorted(m.JOBS)


@pytest.fixture(autouse=True)
def fast_search(monkeypatch):
    """2 combinations and at most 60 trees, so that a test takes seconds (the logic is the same)."""
    monkeypatch.setattr(m, "COMBOS", FAST_COMBOS)
    monkeypatch.setattr(m, "N_ESTIMATORS_MAX", 60)
    monkeypatch.setattr(m, "EARLY_STOPPING_ROUNDS", 5)


def predictors(job):
    return [name for name in m.models_of(job) if name != "video_mean"]


def synthetic(n_people=40, per=25, k=30, signal=0.0, physio_signal=0.0, nonlinear=0.0, seed=0):
    """A feature table and k EEG numbers; the rating depends on x[:, 0] (weight `signal`), on x[:, 0] * x[:, 1]
    (weight `nonlinear`), on the first physiology column (weight `physio_signal`) and on a person offset."""
    rng = np.random.default_rng(seed)
    rng_physio = np.random.default_rng(seed + 1000)
    people = np.repeat([f"P{i:03d}" for i in range(n_people)], per)
    x = rng.normal(size=(len(people), k))
    phys = rng_physio.normal(size=(len(people), len(d6_02_models.PHYSIO)))
    offset = np.repeat(rng.normal(scale=1.0, size=n_people), per)  # the "style" of each person
    video = np.tile([f"v{j % 6}.mp4" for j in range(per)], n_people)
    rating = np.clip(np.round(5 + offset + signal * x[:, 0] + nonlinear * x[:, 0] * x[:, 1]
                              + physio_signal * phys[:, 0] + rng.normal(size=len(people))), 1, 9)
    table = pd.DataFrame({"participant_id": people, "start_marker": np.tile(np.arange(per), n_people), "video": video,
                          "rating_arousal": rating, "in_file": True})
    table["arousal_z"] = table.groupby("participant_id")["rating_arousal"].transform(lambda r: (r - r.mean()) / r.std())
    for name in d6_02_models.EEG:
        table[name] = rng.normal(size=len(table))
    for j, name in enumerate(d6_02_models.PHYSIO):
        table[name] = phys[:, j]
    return table, x


def write_inputs(tmp_path, table, x):
    csv, npy = tmp_path / "d6_features.csv", tmp_path / "d6e_eeg310.npy"
    table.to_csv(csv, index=False)
    np.save(npy, x)
    table[KEY].to_csv(index_path(npy), index=False)
    return csv, npy


# ---- the combinations ----

def test_the_20_combinations_come_from_the_96_of_the_grid():
    assert len(m.COMBOS_ALL) == 96 == 3 * 2 * 2 * 2 * 2 * 2
    assert len(REAL_COMBOS) == m.N_COMBOS == 96
    assert len({json.dumps(c, sort_keys=True) for c in REAL_COMBOS}) == 96  # all different
    assert all(c in m.COMBOS_ALL for c in REAL_COMBOS)
    assert all(set(c) == set(m.GRID) and all(c[key] in values for key, values in m.GRID.items()) for c in REAL_COMBOS)
    # drawn once with COMBO_SEED: the same list on every import, so the same in the jobs E3a and E3b
    chosen = np.random.default_rng(m.COMBO_SEED).choice(96, m.N_COMBOS, replace=False)
    assert REAL_COMBOS == [m.COMBOS_ALL[i] for i in sorted(chosen)]


def test_the_jobs_and_their_models():
    assert m.JOBS["e3a"]["modes"] == ("eeg", "physio") and m.JOBS["e3b"]["modes"] == ("both",)
    assert m.models_of("e3a") == ["ridge_eeg", "ridge_physio", "xgb_eeg", "xgb_physio", "video_mean"]
    assert m.models_of("e3b") == ["ridge_both", "xgb_both", "video_mean"]
    assert m.JOBS["e3a"]["comparisons"] == [("xgb_eeg", "ridge_eeg"), ("xgb_physio", "ridge_physio")]
    assert m.JOBS["e3b"]["comparisons"] == [("xgb_both", "ridge_both")]
    assert m.JOBS["e3"]["modes"] == ("eeg", "physio", "both")  # the three blocks of e3a and e3b in one job
    assert m.models_of("e3") == ["ridge_eeg", "ridge_physio", "ridge_both", "xgb_eeg", "xgb_physio", "xgb_both", "video_mean"]
    assert m.JOBS["e3"]["comparisons"] == m.JOBS["e3a"]["comparisons"] + m.JOBS["e3b"]["comparisons"]


def test_the_blocks_have_the_right_columns():
    x, xp = np.zeros((7, 310)), np.ones((7, 5))
    assert m.block_matrix("eeg", x, xp).shape == (7, 310) and m.block_matrix("physio", x, xp).shape == (7, 5)
    both = m.block_matrix("both", x, xp)
    assert both.shape == (7, 315) and (both[:, :310] == 0).all() and (both[:, 310:] == 1).all()


# ---- early stopping and the inner choice ----

@pytest.mark.parametrize("n_people,seed", [(2, 0), (3, 1), (10, 2), (50, 3), (207, 4)])
def test_early_stopping_set_is_made_of_whole_participants(n_people, seed):
    rng = np.random.default_rng(seed)
    groups = rng.choice([f"P{i}" for i in range(n_people)], size=n_people * 6)
    groups[:n_people] = [f"P{i}" for i in range(n_people)]  # every participant is present
    fit, stop = m.participant_split(groups)
    assert set(groups[fit]).isdisjoint(groups[stop])  # no participant in both
    assert len(fit) + len(stop) == len(groups) and len(fit) > 0 and len(stop) > 0
    assert len(set(groups[stop])) == min(max(1, round(m.ES_SHARE * n_people)), n_people - 1)
    f2, s2 = m.participant_split(groups)
    assert (f2 == fit).all() and (s2 == stop).all()  # the same split every time (ES_SEED)


def test_early_stopping_needs_two_participants():
    with pytest.raises(ValueError, match="2 participants"):
        m.participant_split(np.array(["P1", "P1", "P1"]))


def test_the_early_stopping_trials_are_never_validation_or_training_trials(monkeypatch):
    """In the inner search, column 0 holds the participant number: check every fit, early-stopping and validation set."""
    n_people, per = 18, 8
    groups = np.repeat([f"P{i:02d}" for i in range(n_people)], per)
    number = np.repeat(np.arange(n_people), per).astype(float)
    x = np.column_stack([number, np.random.default_rng(0).normal(size=(len(groups), 4))])
    y = np.random.default_rng(1).normal(size=(len(groups), 2))
    calls = []
    real = m.fit_early_stop

    def spy(x_fit, y_fit, x_stop, y_stop, params, device):
        calls.append((set(x_fit[:, 0]), set(x_stop[:, 0])))
        return real(x_fit, y_fit, x_stop, y_stop, params, device)

    monkeypatch.setattr(m, "fit_early_stop", spy)
    m.xgb_inner_search(x, y, groups, "cpu")
    per_fold = len(m.COMBOS) * y.shape[1]
    assert len(calls) == m.XGB_INNER_FOLDS * per_fold
    for k, (_, val_idx) in enumerate(GroupKFold(n_splits=m.XGB_INNER_FOLDS).split(x, groups=groups)):
        val_people = set(x[val_idx, 0])
        for fit_people, stop_people in calls[k * per_fold:(k + 1) * per_fold]:
            assert fit_people.isdisjoint(stop_people)  # early stopping: not in the training trials of that fit
            assert val_people.isdisjoint(fit_people) and val_people.isdisjoint(stop_people)  # nor in the validation fold


def test_inner_search_shapes_and_values():
    rng = np.random.default_rng(0)
    groups = np.repeat([f"P{i:02d}" for i in range(15)], 10)
    x = rng.normal(size=(150, 6))
    y = np.column_stack([x[:, 0] + rng.normal(size=150), rng.normal(size=150)])
    sse, trees = m.xgb_inner_search(x, y, groups, "cpu")
    assert sse.shape == (len(m.COMBOS), 2) and trees.shape == (len(m.COMBOS), m.XGB_INNER_FOLDS, 2)
    assert (sse > 0).all() and (trees >= 1).all() and (trees <= m.N_ESTIMATORS_MAX).all()


def test_the_inner_error_is_the_sum_over_all_validation_trials():
    """sse of a combination = squared errors of ALL validation trials added (a trial weighs the same in every fold)."""
    rng = np.random.default_rng(3)
    groups = np.repeat([f"P{i:02d}" for i in range(12)], 6)
    x = rng.normal(size=(72, 4))
    y = np.column_stack([x[:, 0] + rng.normal(size=72), rng.normal(size=72)])
    sse, trees = m.xgb_inner_search(x, y, groups, "cpu")
    for t in range(2):
        total = 0.0
        for fit_idx, val_idx in GroupKFold(n_splits=m.XGB_INNER_FOLDS).split(x, groups=groups):
            sub_fit, sub_stop = m.participant_split(groups[fit_idx])
            model, n = m.fit_early_stop(x[fit_idx][sub_fit], y[fit_idx][sub_fit, t], x[fit_idx][sub_stop],
                                        y[fit_idx][sub_stop, t], m.COMBOS[0], "cpu")
            total += ((y[val_idx, t] - model.predict(x[val_idx], iteration_range=(0, n))) ** 2).sum()
        assert sse[0, t] == pytest.approx(total, rel=1e-9)


def test_choose_takes_the_smallest_error_and_the_median_number_of_trees():
    sse = np.array([5.0, 2.0, 9.0])
    trees = np.array([[10, 10, 10], [40, 12, 30], [1, 1, 1]])  # (combinations, inner folds)
    assert m.xgb_choose(sse, trees) == (1, 30)  # median of 40, 12, 30
    trees_even = np.array([[10, 10, 10], [40, 12, 31], [1, 1, 1]])
    assert m.xgb_choose(sse, trees_even) == (1, 31)


# ---- cross-validation ----

@pytest.mark.parametrize("job", JOBS)
def test_every_trial_is_predicted_once_by_participants_never_seen(job):
    table, x = synthetic(n_people=20, per=10)
    pred, folds, done = m.cross_validate(table, x, 5, job)
    assert done == 5
    for t in m.TARGET_KEYS:
        assert pred[t][m.models_of(job) + ["y"]].notna().all().all()
    assert len(folds) == 10  # 5 folds x 2 targets
    seen = {}
    for _, row in folds.iterrows():
        seen.setdefault(row["target"], []).extend(row["test_participants"].split(","))
    for t in m.TARGET_KEYS:
        assert sorted(seen[t]) == sorted(table["participant_id"].unique())  # each participant in one test fold only


def test_the_two_jobs_use_the_same_folds_and_targets():
    """Needed to compare xgb_both (job e3b) with xgb_eeg and xgb_physio (job e3a) by hand."""
    table, x = synthetic(n_people=20, per=10, seed=11)
    pa, fa, _ = m.cross_validate(table, x, 5, "e3a")
    pb, fb, _ = m.cross_validate(table, x, 5, "e3b")
    cols = ["fold", "target", "test_participants", "n_train", "n_test", "t2_train_mean", "t2_train_std"]
    pd.testing.assert_frame_equal(fa[cols], fb[cols])
    for t in m.TARGET_KEYS:
        np.testing.assert_allclose(pa[t]["y"], pb[t]["y"])
        np.testing.assert_allclose(pa[t]["video_mean"], pb[t]["video_mean"])


def test_the_single_job_gives_the_same_predictions_as_the_two_jobs():
    """Running E3 in one job must not change a number: e3 = e3a + e3b (same folds, same search, same seeds)."""
    table, x = synthetic(n_people=20, per=10, seed=13)
    p3, f3, _ = m.cross_validate(table, x, 5, "e3")
    pa, _, _ = m.cross_validate(table, x, 5, "e3a")
    pb, _, _ = m.cross_validate(table, x, 5, "e3b")
    for t in m.TARGET_KEYS:
        for name in ("ridge_eeg", "ridge_physio", "xgb_eeg", "xgb_physio"):
            np.testing.assert_allclose(p3[t][name], pa[t][name], rtol=1e-9, atol=1e-10, err_msg=(t, name))
        for name in ("ridge_both", "xgb_both"):
            np.testing.assert_allclose(p3[t][name], pb[t][name], rtol=1e-9, atol=1e-10, err_msg=(t, name))
    assert {"n_trees_xgb_eeg", "n_trees_xgb_physio", "n_trees_xgb_both"} <= set(f3.columns)


def test_the_folds_are_those_of_e1_and_e2():
    table, x = synthetic(n_people=20, per=10, seed=12)
    _, f1 = d6e1_models.cross_validate(table, x, 5)
    _, f3, _ = m.cross_validate(table, x, 5, "e3b")
    assert list(f1[f1["target"] == "t1"]["test_participants"]) == list(f3[f3["target"] == "t1"]["test_participants"])


@pytest.mark.parametrize("job,pairs", [
    ("e3", (("ridge_eeg", "e1"), ("ridge_physio", "physio"), ("ridge_both", "e1_both_2"))),
    ("e3a", (("ridge_eeg", "e1"), ("ridge_physio", "physio"))),
    ("e3b", (("ridge_both", "e1_both_2"),)),
])
def test_the_ridge_controls_are_those_of_e1(job, pairs):
    table, x = synthetic(n_people=30, per=12, k=40, signal=1.0, physio_signal=1.0, seed=4)
    one, _ = d6e1_models.cross_validate(table, x, 5)
    three, _, _ = m.cross_validate(table, x, 5, job)
    for t in m.TARGET_KEYS:
        for new, old in pairs:
            np.testing.assert_allclose(three[t][new], one[t][old], rtol=1e-9, atol=1e-10, err_msg=(t, new))
        np.testing.assert_allclose(three[t]["y"], one[t]["y"])
        np.testing.assert_allclose(three[t]["video_mean"], one[t]["video_mean"])


def test_t2_target_of_each_fold_uses_the_training_statistics():
    table, x = synthetic(n_people=20, per=10, seed=3)
    pred, folds, _ = m.cross_validate(table, x, 5, "e3b")
    groups = table["participant_id"].to_numpy()
    raw = table["rating_arousal"].to_numpy()
    for fold, (train_idx, test_idx) in enumerate(GroupKFold(n_splits=5).split(table, groups=groups)):
        mean, std = raw[train_idx].mean(), raw[train_idx].std(ddof=1)
        np.testing.assert_allclose(pred["t2"].loc[test_idx, "y"], (raw[test_idx] - mean) / std)
        row = folds[(folds["fold"] == fold) & (folds["target"] == "t2")].iloc[0]
        assert row["t2_train_mean"] == pytest.approx(mean) and row["t2_train_std"] == pytest.approx(std)
        np.testing.assert_allclose(pred["t1"].loc[test_idx, "y"], table["arousal_z"].to_numpy()[test_idx])


def test_fold_table_columns():
    table, x = synthetic(n_people=20, per=10, seed=7)
    _, folds, _ = m.cross_validate(table, x, 5, "e3a")
    for name in ("lam_eeg_ridge_eeg", "lam_physio_ridge_physio"):
        assert np.isclose(folds[name].to_numpy(dtype=float)[:, None], d6c_models.PENALTIES).any(axis=1).all()  # a value of the grid
    for name in ("xgb_eeg", "xgb_physio"):
        assert folds[f"combo_{name}"].isin(range(len(m.COMBOS))).all()
        assert ((folds[f"n_trees_{name}"] >= 1) & (folds[f"n_trees_{name}"] <= m.N_ESTIMATORS_MAX)).all()
        for _, row in folds.iterrows():
            assert json.loads(row[f"params_{name}"]) == m.COMBOS[row[f"combo_{name}"]]
    assert "n_trees_xgb_both" not in folds.columns  # job e3a has no fusion
    assert (folds["fold_seconds"] > 0).all() and (folds["device"] == m.default_device()).all()


def test_the_final_model_has_the_median_number_of_trees_and_no_early_stopping_set(monkeypatch):
    table, x = synthetic(n_people=20, per=10, seed=8)
    calls = []
    real = m.make_model

    def spy(params, device, n_estimators, early_stopping_rounds=None):
        calls.append((n_estimators, early_stopping_rounds))
        return real(params, device, n_estimators, early_stopping_rounds)

    monkeypatch.setattr(m, "make_model", spy)
    _, folds, _ = m.cross_validate(table, x, 5, "e3a")
    final = [c for c in calls if c[1] is None]  # the final fits: no early stopping
    inner = [c for c in calls if c[1] is not None]
    assert len(inner) == 5 * 2 * m.XGB_INNER_FOLDS * len(m.COMBOS) * 2  # folds x blocks x inner folds x combinations x targets
    assert all(n == m.N_ESTIMATORS_MAX and r == m.EARLY_STOPPING_ROUNDS for n, r in inner)
    expected = []  # order of cross_validate: fold, block, target
    for fold in range(5):
        for name in ("xgb_eeg", "xgb_physio"):
            for t in m.TARGET_KEYS:
                expected.append(int(folds[(folds["fold"] == fold) & (folds["target"] == t)][f"n_trees_{name}"].iloc[0]))
    assert [n for n, _ in final] == expected


def test_test_ratings_never_reach_the_predictions():
    """No leak: changing the RATINGS of the test participants of fold 0 leaves their predictions unchanged."""
    table, x = synthetic(n_people=20, per=10, seed=5)
    groups = table["participant_id"].to_numpy()
    _, test_idx = next(iter(GroupKFold(n_splits=5).split(table, groups=groups)))
    for job in JOBS:
        first, _, _ = m.cross_validate(table, x, 5, job)
        table2 = table.copy()
        table2.loc[test_idx, "rating_arousal"] = 9.0
        second, _, _ = m.cross_validate(table2, x, 5, job)
        for name in m.models_of(job):
            np.testing.assert_allclose(first["t2"].loc[test_idx, name], second["t2"].loc[test_idx, name], rtol=1e-6, atol=1e-9)
        assert not np.allclose(first["t2"].loc[test_idx, "y"], second["t2"].loc[test_idx, "y"])  # only the target changed


def test_pure_noise_gives_r2_near_zero():
    table, x = synthetic(k=30, seed=10)
    for job in JOBS:
        pred, _, _ = m.cross_validate(table, x, 5, job)
        for t in m.TARGET_KEYS:
            result, _ = m.score(pred[t], m.models_of(job), 50, 0)
            for name in predictors(job):
                assert abs(result.loc[name, "R2"]) < 0.06, (job, t, name, result.loc[name, "R2"])


def test_a_linear_signal_is_found_by_the_eeg_models_only():
    table, x = synthetic(k=30, signal=1.5, seed=1)
    pa, _, _ = m.cross_validate(table, x, 5, "e3a")
    pb, _, _ = m.cross_validate(table, x, 5, "e3b")
    ra, _ = m.score(pa["t2"], m.models_of("e3a"), 50, 0)
    rb, _ = m.score(pb["t2"], m.models_of("e3b"), 50, 0)
    assert ra.loc["xgb_eeg", "R2"] > 0.2 and rb.loc["xgb_both", "R2"] > 0.2
    assert abs(ra.loc["xgb_physio", "R2"]) < 0.06


def test_a_physiology_signal_is_found_by_physio_and_the_fusion():
    table, x = synthetic(k=30, physio_signal=1.5, seed=2)
    pa, _, _ = m.cross_validate(table, x, 5, "e3a")
    pb, _, _ = m.cross_validate(table, x, 5, "e3b")
    ra, _ = m.score(pa["t2"], m.models_of("e3a"), 50, 0)
    rb, _ = m.score(pb["t2"], m.models_of("e3b"), 50, 0)
    assert ra.loc["xgb_physio", "R2"] > 0.2 and rb.loc["xgb_both", "R2"] > 0.2  # the 5 physiology columns are in the 315
    assert abs(ra.loc["xgb_eeg", "R2"]) < 0.06


def test_a_non_linear_signal_is_found_by_xgboost_not_by_ridge():
    """The purpose of E3: the rating depends on x0 * x1 (no linear part); ridge cannot see it, trees can."""
    table, x = synthetic(n_people=60, per=25, k=6, nonlinear=1.5, seed=3)
    pred, _, _ = m.cross_validate(table, x, 5, "e3a")
    result, draws = m.score(pred["t2"], m.models_of("e3a"), 100, 0)
    assert abs(result.loc["ridge_eeg", "R2"]) < 0.03
    assert result.loc["xgb_eeg", "R2"] > 0.1
    assert m.difference(result, draws, "xgb_eeg", "ridge_eeg")["low"] > 0


# ---- the time guard, the full run ----

def test_the_time_guard_stops_after_a_finished_fold_and_keeps_it():
    table, x = synthetic(n_people=20, per=10)
    pred, folds, done = m.cross_validate(table, x, 5, "e3b", budget_s=1e-6)
    assert done == 1 and len(folds) == 2  # one fold, both targets
    test_idx = pred["t1"]["y"].notna()
    assert 0 < test_idx.sum() < len(table)  # only the test trials of the finished fold
    assert pred["t1"].loc[test_idx, m.models_of("e3b")].notna().all().all()  # and they are all predicted
    _, _, done_all = m.cross_validate(table, x, 5, "e3b", budget_s=1e6)  # a large budget changes nothing
    assert done_all == 5


@pytest.mark.parametrize("job", JOBS)
def test_run_end_to_end(job, tmp_path, capsys):
    table, x = synthetic(n_people=30, per=12, signal=1.0, physio_signal=1.0, seed=6)
    csv, npy = write_inputs(tmp_path, table, x)
    m.run(job, csv, npy, tmp_path / "out", folds=5, n_boot=30)
    prefix = f"d6{job}"
    results = pd.read_csv(tmp_path / "out" / f"{prefix}_results.csv")
    assert len(results) == 2 * len(m.models_of(job)) and set(results["target"]) == {"t1", "t2"}
    assert set(results["model"]) == set(m.models_of(job)) and (results["folds_done"] == 5).all()
    assert {"R2", "MAE", "RMSE", "R2_low", "R2_high"} <= set(results.columns)
    comparisons = pd.read_csv(tmp_path / "out" / f"{prefix}_comparisons.csv")
    names = [f"{a} - {b}" for a, b in m.JOBS[job]["comparisons"]]
    assert list(comparisons["comparison"]) == names * 2  # the same comparisons on t1 and on t2
    predictions = pd.read_csv(tmp_path / "out" / f"{prefix}_predictions.csv")
    assert len(predictions) == len(table) and predictions[[f"y_{t}" for t in m.TARGET_KEYS]].notna().all().all()
    assert {f"{name}_{t}" for name in m.models_of(job) for t in m.TARGET_KEYS} <= set(predictions.columns)
    assert len(pd.read_csv(tmp_path / "out" / f"{prefix}_folds.csv")) == 10
    for other in {"d6e3", "d6e3a", "d6e3b"} - {prefix}:
        assert not list((tmp_path / "out").glob(f"{other}_*"))  # the other jobs' files are not written
    out = capsys.readouterr().out
    assert f"Job {job}" in out and "=== Target t2" in out and "projected total" in out and "PARTIAL" not in out


def test_run_saves_the_finished_folds_when_the_guard_stops_it(tmp_path, capsys):
    table, x = synthetic(n_people=30, per=12, seed=6)
    csv, npy = write_inputs(tmp_path, table, x)
    m.run("e3b", csv, npy, tmp_path / "out", folds=5, n_boot=30, budget_s=1e-6)
    out = capsys.readouterr().out
    assert "Time guard" in out and "PARTIAL: 1 of 5 folds finished" in out
    results = pd.read_csv(tmp_path / "out" / "d6e3b_results.csv")
    assert (results["folds_done"] == 1).all() and len(results) == 2 * len(m.models_of("e3b"))
    predictions = pd.read_csv(tmp_path / "out" / "d6e3b_predictions.csv")
    assert len(predictions) == len(table) and 0 < predictions["y_t1"].notna().sum() < len(table)  # the rest stays empty
    assert len(pd.read_csv(tmp_path / "out" / "d6e3b_folds.csv")) == 2


def test_too_few_participants(tmp_path):
    table, x = synthetic(n_people=4, per=10)
    csv, npy = write_inputs(tmp_path, table, x)
    with pytest.raises(ValueError, match="too few"):
        m.run("e3a", csv, npy, tmp_path / "out")


def test_run_in_job_never_raises(tmp_path, capsys):
    m.run_in_job("e3a", tmp_path, None)  # no 310 file: a message, no error
    assert "E3 (e3a) not run" in capsys.readouterr().out
    m.run_in_job("e3b", tmp_path, tmp_path / "missing.npy")  # files that do not exist: the error is printed, not raised
    assert "E3 (e3b) failed" in capsys.readouterr().out


@pytest.mark.parametrize("job", JOBS)
def test_run_in_job_cleans_the_big_files(job, tmp_path):
    table, x = synthetic(n_people=30, per=12, seed=6)
    table.to_csv(tmp_path / "d6_features.csv", index=False)
    npy = tmp_path / "d6e_eeg310.npy"
    np.save(npy, x)
    table[KEY].to_csv(index_path(npy), index=False)
    (tmp_path / "features").mkdir()
    m.run_in_job(job, tmp_path, npy)
    assert (tmp_path / f"d6{job}_results.csv").is_file()
    assert not npy.exists() and not (tmp_path / "features").exists()
    assert (tmp_path / "d6_features.csv").is_file()
