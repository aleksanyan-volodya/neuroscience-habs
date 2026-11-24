"""d6e1_models.py: the ridge against sklearn and d6c_models, no leak, pure noise, a real signal, the full run."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

import d6_02_models
import d6c_models
import d6e1_models as m
from d6e_features import index_path
from trials import KEY


def data(n=300, k=40, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, k)) * rng.uniform(0.1, 10, k) + rng.uniform(-3, 3, k)  # columns of different scales
    y = x[:, 0] * 0.1 + x[:, 1] * 0.3 + rng.normal(size=n)
    x[rng.random(x.shape) < 0.05] = np.nan  # some missing values
    return x, y


@pytest.mark.parametrize("lam", [0.01, 10.0, 1e3, 1e5])
def test_ridge_matches_sklearn(lam):
    x, y = data()
    x_new, _ = data(seed=1)
    prep = d6c_models.Prep(x)
    ref = Ridge(alpha=lam).fit(prep(x), y).predict(prep(x_new))
    np.testing.assert_allclose(m.OneBlockRidge(x, y).predict(x_new, lam), ref, rtol=1e-6, atol=1e-8)


def test_more_columns_than_rows():
    """310 numbers can exceed the rows of a small inner fold: the ridge must stay finite and exact."""
    x, y = data(n=60, k=200)
    x_new, _ = data(n=10, k=200, seed=2)
    prep = d6c_models.Prep(x)
    ref = Ridge(alpha=5.0).fit(prep(x), y).predict(prep(x_new))
    np.testing.assert_allclose(m.OneBlockRidge(x, y).predict(x_new, 5.0), ref, rtol=1e-6, atol=1e-8)


def test_same_as_the_eeg_model_of_d6c():
    """Predictions and squared-error grid are those of TwoBlockRidge in its "eeg" mode (the physiology block is not used)."""
    x, y = data()
    x_val, y_val = data(n=120, seed=3)
    dummy = np.random.default_rng(5).normal(size=(len(y), 3))
    dummy_val = np.random.default_rng(6).normal(size=(len(y_val), 3))
    old = d6c_models.TwoBlockRidge(x, dummy, y)
    mine = m.OneBlockRidge(x, y)
    np.testing.assert_allclose(mine.predict(x_val, 25.0), old.predict(x_val, dummy_val, "eeg", lam_e=25.0), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(mine.sse_grid(x_val, y_val), old.sse_grids(x_val, dummy_val, y_val)["eeg"], rtol=1e-8)


def test_grid_matches_predict():
    x, y = data()
    x_val, y_val = data(n=120, seed=4)
    ridge = m.OneBlockRidge(x, y)
    grid = ridge.sse_grid(x_val, y_val)
    for i in [0, 12, 25, 36]:
        assert grid[i] == pytest.approx(np.sum((y_val - ridge.predict(x_val, m.PENALTIES[i])) ** 2), rel=1e-8)


def test_penalty_choice_is_the_one_of_d6c():
    """Same inner folds and same rule as d6c_models.inner_search + choose, on the 5 features."""
    rng = np.random.default_rng(7)
    groups = np.repeat([f"P{i:02d}" for i in range(30)], 12)
    x = rng.normal(size=(len(groups), 5))
    y = x[:, 0] * 0.4 + rng.normal(size=len(groups))
    dummy = rng.normal(size=(len(groups), 2))
    old = d6c_models.choose(d6c_models.inner_search(x, dummy, y, groups))["eeg"][0]
    assert m.choose_penalty(x, y, groups) == old


def synthetic(n_people=40, per=25, signal=0.0, seed=0):
    """A feature table and 310 numbers; the rating depends on x310[:, 0] with weight `signal`, and on a person offset."""
    rng = np.random.default_rng(seed)
    people = np.repeat([f"P{i:03d}" for i in range(n_people)], per)
    x310 = rng.normal(size=(len(people), 310))
    offset = np.repeat(rng.normal(scale=1.0, size=n_people), per)  # the "style" of each person
    video = np.tile([f"v{k % 6}.mp4" for k in range(per)], n_people)
    rating = np.clip(np.round(5 + offset + signal * x310[:, 0] + rng.normal(size=len(people))), 1, 9)
    table = pd.DataFrame({"participant_id": people, "start_marker": np.tile(np.arange(per), n_people), "video": video,
                          "rating_arousal": rating, "in_file": True})
    table["arousal_z"] = table.groupby("participant_id")["rating_arousal"].transform(lambda r: (r - r.mean()) / r.std())
    for name in d6_02_models.EEG:
        table[name] = rng.normal(size=len(table))  # the 5 features carry nothing
    for name in d6_02_models.PHYSIO:
        table[name] = rng.normal(size=len(table))
    return table, x310


def test_pure_noise_gives_r2_near_zero():
    table, x310 = synthetic(signal=0.0)
    pred, folds = m.cross_validate(table, x310, 5)
    for t in m.TARGET_KEYS:
        result, _ = m.score(pred[t], m.MODELS, 50, 0)
        assert abs(result.loc["e1", "R2"]) < 0.02 and abs(result.loc["ref_eeg", "R2"]) < 0.02


def test_a_real_signal_is_found_by_e1_only():
    table, x310 = synthetic(signal=1.5, seed=1)
    pred, _ = m.cross_validate(table, x310, 5)
    result, draws = m.score(pred["t2"], m.MODELS, 100, 0)
    assert result.loc["e1", "R2"] > 0.2  # x310[:, 0] explains much of the rating
    assert abs(result.loc["ref_eeg", "R2"]) < 0.02  # the 5 features carry nothing
    d = m.difference(result, draws, "e1", "ref_eeg")
    assert d["low"] > 0


def test_every_trial_is_predicted_once_by_participants_never_seen():
    table, x310 = synthetic(n_people=20, per=10)
    pred, folds = m.cross_validate(table, x310, 5)
    for t in m.TARGET_KEYS:
        assert pred[t][m.MODELS + ["y"]].notna().all().all()
    assert len(folds) == 10  # 5 folds x 2 targets
    seen = {}
    for _, row in folds.iterrows():
        seen.setdefault(row["target"], []).extend(row["test_participants"].split(","))
    for t in m.TARGET_KEYS:
        assert sorted(seen[t]) == sorted(table["participant_id"].unique())  # each participant in one test fold only


def test_t2_target_of_each_fold_uses_the_training_statistics():
    table, x310 = synthetic(n_people=20, per=10, seed=3)
    pred, folds = m.cross_validate(table, x310, 5)
    groups = table["participant_id"].to_numpy()
    raw = table["rating_arousal"].to_numpy()
    for fold, (train_idx, test_idx) in enumerate(GroupKFold(n_splits=5).split(table, groups=groups)):
        mean, std = raw[train_idx].mean(), raw[train_idx].std(ddof=1)
        np.testing.assert_allclose(pred["t2"].loc[test_idx, "y"], (raw[test_idx] - mean) / std)
        row = folds[(folds["fold"] == fold) & (folds["target"] == "t2")].iloc[0]
        assert row["t2_train_mean"] == pytest.approx(mean) and row["t2_train_std"] == pytest.approx(std)
        np.testing.assert_allclose(pred["t1"].loc[test_idx, "y"], table["arousal_z"].to_numpy()[test_idx])


def test_reference_on_t1_is_the_a_eeg_model_of_d6c():
    """One outer fold: the predictions of ref_eeg are those of d6c's pipeline (inner search, choose, TwoBlockRidge "eeg")."""
    table, x310 = synthetic(n_people=30, per=12, seed=4)
    pred, _ = m.cross_validate(table, x310, 5)
    groups = table["participant_id"].to_numpy()
    y = table["arousal_z"].to_numpy()
    xa = table[d6_02_models.EEG].to_numpy()
    xp = table[d6_02_models.PHYSIO].to_numpy()
    train_idx, test_idx = next(iter(GroupKFold(n_splits=5).split(table, groups=groups)))
    lam = d6c_models.choose(d6c_models.inner_search(xa[train_idx], xp[train_idx], y[train_idx], groups[train_idx]))["eeg"][0]
    expected = d6c_models.TwoBlockRidge(xa[train_idx], xp[train_idx], y[train_idx]).predict(
        xa[test_idx], xp[test_idx], "eeg", lam_e=lam)
    np.testing.assert_allclose(pred["t1"].loc[test_idx, "ref_eeg"], expected, rtol=1e-9, atol=1e-10)


def test_test_ratings_never_reach_the_predictions():
    """No leak of t2: changing the RATINGS of the test participants of fold 0 leaves their predictions unchanged
    (the model, the penalty, the statistics of t2 and video_mean come from the training participants only)."""
    table, x310 = synthetic(n_people=20, per=10, seed=5)
    groups = table["participant_id"].to_numpy()
    _, test_idx = next(iter(GroupKFold(n_splits=5).split(table, groups=groups)))
    first, _ = m.cross_validate(table, x310, 5)
    table2 = table.copy()
    table2.loc[test_idx, "rating_arousal"] = 9.0
    second, _ = m.cross_validate(table2, x310, 5)
    for name in ("e1", "ref_eeg", "video_mean"):
        np.testing.assert_allclose(first["t2"].loc[test_idx, name], second["t2"].loc[test_idx, name], rtol=1e-12)
    assert not np.allclose(first["t2"].loc[test_idx, "y"], second["t2"].loc[test_idx, "y"])  # only the target changed


def test_run_end_to_end(tmp_path, capsys):
    table, x310 = synthetic(n_people=30, per=12, signal=1.0, seed=6)
    csv, npy = tmp_path / "d6_features.csv", tmp_path / "d6e_eeg310.npy"
    table.to_csv(csv, index=False)
    np.save(npy, x310)
    table[KEY].to_csv(index_path(npy), index=False)
    m.run(csv, npy, tmp_path / "out", folds=5, n_boot=30)
    results = pd.read_csv(tmp_path / "out" / "d6e1_results.csv")
    assert len(results) == 6 and set(results["target"]) == {"t1", "t2"} and set(results["model"]) == set(m.MODELS)
    assert {"R2", "MAE", "RMSE", "R2_low", "R2_high"} <= set(results.columns)
    comparisons = pd.read_csv(tmp_path / "out" / "d6e1_comparisons.csv")
    assert list(comparisons["comparison"]) == ["e1 - ref_eeg"] * 2
    predictions = pd.read_csv(tmp_path / "out" / "d6e1_predictions.csv")
    assert len(predictions) == len(table) and {"e1_t1", "e1_t2", "ref_eeg_t2", "video_mean_t1", "y_t2"} <= set(predictions.columns)
    assert len(pd.read_csv(tmp_path / "out" / "d6e1_folds.csv")) == 10
    assert "=== Target t2" in capsys.readouterr().out


def test_too_few_participants(tmp_path):
    table, x310 = synthetic(n_people=4, per=10)
    csv, npy = tmp_path / "d6_features.csv", tmp_path / "d6e_eeg310.npy"
    table.to_csv(csv, index=False)
    np.save(npy, x310)
    table[KEY].to_csv(index_path(npy), index=False)
    with pytest.raises(ValueError, match="too few"):
        m.run(csv, npy, tmp_path / "out")


def test_clean_removes_the_big_files_only(tmp_path):
    out = tmp_path / "out"
    (out / "features").mkdir(parents=True)
    (out / "features" / "P001.csv").write_text("a\n1\n")
    big = out / "d6e_eeg310.npy"
    big.write_bytes(b"0" * 1000)
    (out / "d6_features.csv").write_text("a\n1\n")
    m.clean(out, big)
    assert not big.exists() and not (out / "features").exists()
    assert (out / "d6_features.csv").exists()  # the table of all participants stays
    big.write_bytes(b"0")
    m.clean(out, big, keep_eeg310=True)
    assert big.exists()


def test_run_in_job_never_raises(tmp_path, capsys):
    m.run_in_job(tmp_path, None)  # no 310 file: a message, no error
    assert "E1 not run" in capsys.readouterr().out
    m.run_in_job(tmp_path, tmp_path / "missing.npy")  # files that do not exist: the error is printed, not raised
    out = capsys.readouterr()
    assert "E1 failed" in out.out
