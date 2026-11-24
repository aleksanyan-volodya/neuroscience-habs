"""d6e_common.py: target t2 without leak, loading, video_mean, scores and bootstrap."""

import numpy as np
import pandas as pd
import pytest

import d6_02_models
import d6c_models
import d6e_common as c
from d6e_features import index_path
from trials import KEY


def test_target_t2_uses_training_ratings_only():
    train = np.array([3.0, 5.0, 7.0, 5.0, 4.0, 6.0])
    test = np.array([1.0, 9.0])
    z_train, z_test, mean, std = c.target_t2(train, test)
    assert mean == pytest.approx(5.0) and std == pytest.approx(np.std(train, ddof=1))
    assert z_train.mean() == pytest.approx(0, abs=1e-12) and z_train.std(ddof=1) == pytest.approx(1)
    np.testing.assert_allclose(z_test, (test - mean) / std)  # the same two numbers for the test
    # nothing of the test ratings enters the training targets
    z_train2, _, mean2, std2 = c.target_t2(train, np.array([100.0, -100.0]))
    np.testing.assert_allclose(z_train, z_train2)
    assert (mean, std) == (mean2, std2)


def test_target_t2_refuses_equal_ratings():
    with pytest.raises(ValueError, match="all equal"):
        c.target_t2([5, 5, 5], [1, 2])


def table(n_people=6, per=10, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_people):
        for k in range(per):
            rows.append({"participant_id": f"P{p:03d}", "start_marker": k, "video": f"v{k % 4}.mp4",
                         "rating_arousal": float(rng.integers(1, 10)), "in_file": True})
    t = pd.DataFrame(rows)
    t["arousal_z"] = t.groupby("participant_id")["rating_arousal"].transform(lambda r: (r - r.mean()) / r.std())
    for name in d6_02_models.EEG + d6_02_models.PHYSIO:
        t[name] = rng.normal(size=len(t))
    return t


def test_fold_targets():
    t = table()
    train_idx, test_idx = np.arange(0, 40), np.arange(40, 60)
    targets, (mean, std) = c.fold_targets(t, train_idx, test_idx)
    np.testing.assert_allclose(targets["t1"][0], t["arousal_z"].to_numpy()[train_idx])  # t1 as in the table
    np.testing.assert_allclose(targets["t1"][1], t["arousal_z"].to_numpy()[test_idx])
    raw = t["rating_arousal"].to_numpy()
    assert mean == pytest.approx(raw[train_idx].mean())
    np.testing.assert_allclose(targets["t2"][1], (raw[test_idx] - mean) / std)
    # changing a test rating changes the test target only
    t2 = t.copy()
    t2.loc[45, "rating_arousal"] = 99.0
    targets2, stats2 = c.fold_targets(t2, train_idx, test_idx)
    np.testing.assert_allclose(targets["t2"][0], targets2["t2"][0])
    assert stats2 == (mean, std)
    assert not np.allclose(targets["t2"][1], targets2["t2"][1])


def test_video_mean_matches_the_earlier_files():
    t = table(seed=1)
    train, test = t.iloc[:40], t.iloc[40:].copy()
    test.loc[test.index[:3], "video"] = "new.mp4"
    old, old_share = d6_02_models.video_mean_prediction(train, test)
    new, share = c.video_mean_prediction(train["video"], train["arousal_z"], test["video"])
    np.testing.assert_allclose(new, old)
    assert share == pytest.approx(old_share) and share < 1
    # a new video gets the training mean
    assert new[0] == pytest.approx(train["arousal_z"].mean())


def predictions(n_people=30, per=20, seed=2):
    rng = np.random.default_rng(seed)
    people = np.repeat([f"P{i:03d}" for i in range(n_people)], per)
    y = rng.normal(size=len(people))
    pred = pd.DataFrame({"participant_id": people, "y": y})
    for name in d6c_models.MODELS:
        pred[name] = 0.3 * y + rng.normal(size=len(y)) * rng.uniform(0.5, 1.5)
    return pred


def test_bootstrap_same_as_d6c():
    pred = predictions()
    mine = c.bootstrap(pred, d6c_models.MODELS, 200, 0)
    theirs = d6c_models.bootstrap(pred, 200, 0)
    np.testing.assert_allclose(mine.to_numpy(), theirs.to_numpy(), rtol=1e-12, atol=1e-12)
    # another list of models: same draws for a model present in both lists
    short = c.bootstrap(pred, ["physio", "b_eeg"], 200, 0)
    np.testing.assert_allclose(short["physio"], theirs["physio"], rtol=1e-12)


def test_metrics_and_score():
    pred = predictions()
    pred["mean"] = pred["y"].mean()
    result, draws = c.score(pred, ["mean", "physio"], 100, 0)
    assert result.loc["mean", "R2"] == pytest.approx(0, abs=1e-12)
    assert result.loc["physio", "R2"] == pytest.approx(d6_02_models.r2(pred["y"].to_numpy(), pred["physio"].to_numpy()))
    assert result.loc["physio", "RMSE"] == pytest.approx(np.sqrt(((pred["y"] - pred["physio"]) ** 2).mean()))
    assert result.loc["physio", "R2_low"] < result.loc["physio", "R2"] < result.loc["physio", "R2_high"]
    d = c.difference(result, draws, "physio", "mean")
    assert d["delta_R2"] == pytest.approx(result.loc["physio", "R2"]) and d["low"] < d["delta_R2"] < d["high"]


def test_load_keeps_the_right_trials(tmp_path):
    values = np.random.default_rng(0).normal(size=(20, 310))
    values[3] = np.nan  # no window: dropped
    values[4, :100] = np.nan  # a few NaN: kept
    t = table(n_people=4, per=5)
    t.loc[5, "in_file"] = False
    t.loc[6, "rating_arousal"] = np.nan
    t.loc[7, "arousal_z"] = np.nan
    t.to_csv(tmp_path / "d6_features.csv", index=False)
    np.save(tmp_path / "d6e_eeg310.npy", values)
    t[KEY].to_csv(index_path(tmp_path / "d6e_eeg310.npy"), index=False)
    kept, x = c.load(tmp_path / "d6_features.csv", tmp_path / "d6e_eeg310.npy")
    assert len(kept) == len(x) == 16
    np.testing.assert_allclose(x[0], values[0])
    dropped = {("P000", 3), ("P001", 0), ("P001", 1), ("P001", 2)}  # rows 3, 5, 6, 7
    assert not dropped & set(zip(kept["participant_id"], kept["start_marker"]))
    row4 = kept[(kept["participant_id"] == "P000") & (kept["start_marker"] == 4)].index[0]
    assert np.isnan(x[row4]).sum() == 100  # a few NaN stay: the model replaces them by a median


def test_load_refuses_files_that_do_not_go_together(tmp_path):
    values = np.zeros((20, 310)) + 1.0
    t = table(n_people=4, per=5)
    other = t[KEY].copy()
    other.loc[0, "video"] = "other.mp4"
    t.to_csv(tmp_path / "d6_features.csv", index=False)
    np.save(tmp_path / "d6e_eeg310.npy", values)
    other.to_csv(index_path(tmp_path / "d6e_eeg310.npy"), index=False)
    with pytest.raises(SystemExit, match="do not go together"):
        c.load(tmp_path / "d6_features.csv", tmp_path / "d6e_eeg310.npy")
    np.save(tmp_path / "d6e_eeg310.npy", values[:10])  # not the same number of rows
    t[KEY].to_csv(index_path(tmp_path / "d6e_eeg310.npy"), index=False)
    with pytest.raises(SystemExit, match="do not go together"):
        c.load(tmp_path / "d6_features.csv", tmp_path / "d6e_eeg310.npy")
