"""d6e1_models.py: the fusion against sklearn, wiring of the six models, no leak, pure noise, real signals, the full run."""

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

PREDICTORS = [name for name in m.MODELS if name != "video_mean"]


def data(n=300, k=40, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, k)) * rng.uniform(0.1, 10, k) + rng.uniform(-3, 3, k)  # columns of different scales
    y = x[:, 0] * 0.1 + x[:, 1] * 0.3 + rng.normal(size=n)
    x[rng.random(x.shape) < 0.05] = np.nan  # some missing values
    return x, y


@pytest.mark.parametrize("k", [40, 200])
def test_fusion_with_two_penalties_matches_sklearn(k):
    """Two penalties = one ridge on the columns where the physiology block is rescaled by sqrt(lam_e / lam_p).
    k = 200 columns for 60 rows: more columns than rows, as in a small inner fold with the 310 numbers."""
    n = 300 if k == 40 else 60
    xe, y = data(n=n, k=k)
    xp, _ = data(n=n, k=5, seed=8)
    xe_new, _ = data(n=10, k=k, seed=1)
    xp_new, _ = data(n=10, k=5, seed=9)
    lam_e, lam_p = 30.0, 3.0
    pe, pp = d6c_models.Prep(xe), d6c_models.Prep(xp)
    scale = np.sqrt(lam_e / lam_p)
    ref = Ridge(alpha=lam_e).fit(np.hstack([pe(xe), pp(xp) * scale]), y).predict(np.hstack([pe(xe_new), pp(xp_new) * scale]))
    mine = d6c_models.TwoBlockRidge(xe, xp, y).predict(xe_new, xp_new, "both", lam_e, lam_p)
    np.testing.assert_allclose(mine, ref, rtol=1e-6, atol=1e-8)


def synthetic(n_people=40, per=25, signal=0.0, physio_signal=0.0, seed=0):
    """A feature table and 310 numbers; the rating depends on x310[:, 0] (weight `signal`), on the first
    physiology column (weight `physio_signal`) and on a person offset."""
    rng = np.random.default_rng(seed)
    rng_physio = np.random.default_rng(seed + 1000)
    people = np.repeat([f"P{i:03d}" for i in range(n_people)], per)
    x310 = rng.normal(size=(len(people), 310))
    phys = rng_physio.normal(size=(len(people), len(d6_02_models.PHYSIO)))
    offset = np.repeat(rng.normal(scale=1.0, size=n_people), per)  # the "style" of each person
    video = np.tile([f"v{k % 6}.mp4" for k in range(per)], n_people)
    rating = np.clip(np.round(5 + offset + signal * x310[:, 0] + physio_signal * phys[:, 0] + rng.normal(size=len(people))), 1, 9)
    table = pd.DataFrame({"participant_id": people, "start_marker": np.tile(np.arange(per), n_people), "video": video,
                          "rating_arousal": rating, "in_file": True})
    table["arousal_z"] = table.groupby("participant_id")["rating_arousal"].transform(lambda r: (r - r.mean()) / r.std())
    for name in d6_02_models.EEG:
        table[name] = rng.normal(size=len(table))  # the 5 features carry nothing
    for j, name in enumerate(d6_02_models.PHYSIO):
        table[name] = phys[:, j]
    return table, x310


def test_pure_noise_gives_r2_near_zero():
    table, x310 = synthetic(signal=0.0)
    pred, folds = m.cross_validate(table, x310, 5)
    for t in m.TARGET_KEYS:
        result, _ = m.score(pred[t], m.MODELS, 50, 0)
        for name in PREDICTORS:
            assert abs(result.loc[name, "R2"]) < 0.02, (t, name, result.loc[name, "R2"])


def test_a_signal_in_the_310_numbers_is_found_by_e1_and_its_fusion_only():
    table, x310 = synthetic(signal=1.5, seed=1)
    pred, _ = m.cross_validate(table, x310, 5)
    result, draws = m.score(pred["t2"], m.MODELS, 100, 0)
    assert result.loc["e1", "R2"] > 0.2 and result.loc["e1_both_2", "R2"] > 0.2  # x310[:, 0] explains much of the rating
    for name in ("ref_eeg", "physio", "ref_both_2"):
        assert abs(result.loc[name, "R2"]) < 0.02  # these three have no signal
    assert m.difference(result, draws, "e1", "ref_eeg")["low"] > 0
    assert m.difference(result, draws, "e1_both_2", "physio")["low"] > 0
    assert m.difference(result, draws, "e1_both_2", "ref_both_2")["low"] > 0


def test_a_signal_in_physiology_is_found_by_physio_and_the_fusions():
    table, x310 = synthetic(physio_signal=1.5, seed=2)
    pred, _ = m.cross_validate(table, x310, 5)
    result, draws = m.score(pred["t2"], m.MODELS, 100, 0)
    for name in ("physio", "ref_both_2", "e1_both_2"):
        assert result.loc[name, "R2"] > 0.2, name
    assert abs(result.loc["e1", "R2"]) < 0.02 and abs(result.loc["ref_eeg", "R2"]) < 0.02
    assert m.difference(result, draws, "e1_both_2", "e1")["low"] > 0  # physiology adds to the EEG
    assert abs(result.loc["e1_both_2", "R2"] - result.loc["physio", "R2"]) < 0.05  # the 310 noise columns do not hurt a fusion with 2 penalties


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


def test_the_six_models_are_those_of_d6c_on_t1():
    """One outer fold, target t1: each model is the d6c_models pipeline (inner search, choose, TwoBlockRidge) on its own
    columns: the 5 EEG features for ref_*, the 310 numbers for e1*, the 5 physiology features for physio.
    The names are wired to the right mode and the right penalties."""
    table, x310 = synthetic(n_people=30, per=12, seed=4)
    pred, _ = m.cross_validate(table, x310, 5)
    groups = table["participant_id"].to_numpy()
    y = table["arousal_z"].to_numpy()
    xp = table[d6_02_models.PHYSIO].to_numpy()
    blocks = {"ref": table[d6_02_models.EEG].to_numpy(), "e1": x310}
    train_idx, test_idx = next(iter(GroupKFold(n_splits=5).split(table, groups=groups)))
    expected = {}
    for block, xe in blocks.items():
        chosen = d6c_models.choose(d6c_models.inner_search(xe[train_idx], xp[train_idx], y[train_idx], groups[train_idx]))
        ridge = d6c_models.TwoBlockRidge(xe[train_idx], xp[train_idx], y[train_idx])
        expected[block] = lambda mode, key, ridge=ridge, chosen=chosen, xe=xe: ridge.predict(
            xe[test_idx], xp[test_idx], mode, *chosen[key])
    wanted = {"ref_eeg": ("ref", "eeg", "eeg"), "physio": ("ref", "physio", "physio"), "ref_both_2": ("ref", "both", "both_2"),
              "e1": ("e1", "eeg", "eeg"), "e1_both_1": ("e1", "both", "both_1"), "e1_both_2": ("e1", "both", "both_2")}
    assert set(wanted) == set(PREDICTORS)
    for name, (block, mode, key) in wanted.items():
        np.testing.assert_allclose(pred["t1"].loc[test_idx, name], expected[block](mode, key), rtol=1e-9, atol=1e-10, err_msg=name)


def test_penalty_columns_of_the_fold_table():
    table, x310 = synthetic(n_people=20, per=10, seed=7)
    _, folds = m.cross_validate(table, x310, 5)
    np.testing.assert_array_equal(folds["lam_eeg_e1_both_1"], folds["lam_physio_e1_both_1"])  # one shared penalty
    assert "lam_physio_e1" not in folds.columns and "lam_eeg_physio" not in folds.columns  # a single block has one penalty
    for name in ("lam_eeg_e1_both_2", "lam_physio_e1_both_2", "lam_eeg_ref_both_2", "lam_physio_physio"):
        assert name in folds.columns
        assert np.isclose(folds[name].to_numpy(dtype=float)[:, None], m.PENALTIES).any(axis=1).all()  # a value of the grid


def test_test_ratings_never_reach_the_predictions():
    """No leak of t2: changing the RATINGS of the test participants of fold 0 leaves their predictions unchanged
    (the models, the penalties, the statistics of t2 and video_mean come from the training participants only)."""
    table, x310 = synthetic(n_people=20, per=10, seed=5)
    groups = table["participant_id"].to_numpy()
    _, test_idx = next(iter(GroupKFold(n_splits=5).split(table, groups=groups)))
    first, _ = m.cross_validate(table, x310, 5)
    table2 = table.copy()
    table2.loc[test_idx, "rating_arousal"] = 9.0
    second, _ = m.cross_validate(table2, x310, 5)
    for name in m.MODELS:
        np.testing.assert_allclose(first["t2"].loc[test_idx, name], second["t2"].loc[test_idx, name], rtol=1e-12)
    assert not np.allclose(first["t2"].loc[test_idx, "y"], second["t2"].loc[test_idx, "y"])  # only the target changed


def test_run_end_to_end(tmp_path, capsys):
    table, x310 = synthetic(n_people=30, per=12, signal=1.0, physio_signal=1.0, seed=6)
    csv, npy = tmp_path / "d6_features.csv", tmp_path / "d6e_eeg310.npy"
    table.to_csv(csv, index=False)
    np.save(npy, x310)
    table[KEY].to_csv(index_path(npy), index=False)
    m.run(csv, npy, tmp_path / "out", folds=5, n_boot=30)
    results = pd.read_csv(tmp_path / "out" / "d6e1_results.csv")
    assert len(results) == 2 * len(m.MODELS) and set(results["target"]) == {"t1", "t2"} and set(results["model"]) == set(m.MODELS)
    assert {"R2", "MAE", "RMSE", "R2_low", "R2_high"} <= set(results.columns)
    comparisons = pd.read_csv(tmp_path / "out" / "d6e1_comparisons.csv")
    names = [f"{a} - {b}" for a, b in m.COMPARISONS]
    assert list(comparisons["comparison"]) == names * 2  # the same comparisons on t1 and on t2
    predictions = pd.read_csv(tmp_path / "out" / "d6e1_predictions.csv")
    assert len(predictions) == len(table)
    assert {"e1_t1", "e1_t2", "physio_t1", "e1_both_2_t2", "ref_both_2_t1", "video_mean_t1", "y_t2"} <= set(predictions.columns)
    assert len(pd.read_csv(tmp_path / "out" / "d6e1_folds.csv")) == 10
    out = capsys.readouterr().out
    assert "=== Target t2" in out and "e1_both_2 - physio" in out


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
