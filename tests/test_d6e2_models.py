"""d6e2_models.py: the kernel model against sklearn, the grids, wiring, no leak, pure noise, real and non-linear signals,
the time guard, the full run."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")  # torch is in the GPU image, not in requirements.txt
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import GroupKFold

import d6_02_models
import d6c_models
import d6e1_models
import d6e2_models as m
from d6e_features import index_path
from trials import KEY

PREDICTORS = [name for name in m.MODELS if name != "video_mean"]


def data(n=120, k=12, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, k)) * rng.uniform(0.1, 10, k) + rng.uniform(-3, 3, k)  # columns of different scales
    x[rng.random(x.shape) < 0.05] = np.nan  # some missing values
    return x


def reference_predictions(mode, s_e, s_p, alpha, xe, xp, y, xe_new, xp_new):
    """sklearn: the same model written with a precomputed kernel (columns standardised as d6c_models.Prep does)."""
    pe, pp = d6c_models.Prep(xe), d6c_models.Prep(xp)

    def kernel(a_e, a_p, b_e, b_p):
        k = 0.0
        if mode in ("eeg", "both"):
            k = k + rbf_kernel(pe(a_e), pe(b_e), gamma=s_e / xe.shape[1])
        if mode in ("physio", "both"):
            k = k + rbf_kernel(pp(a_p), pp(b_p), gamma=s_p / xp.shape[1])
        return k

    y = np.asarray(y, dtype=float)
    fit = KernelRidge(alpha=alpha, kernel="precomputed").fit(kernel(xe, xp, xe, xp), y - y.mean(axis=0))
    return y.mean(axis=0) + fit.predict(kernel(xe_new, xp_new, xe, xp))


@pytest.mark.parametrize("mode,s_e,s_p", [("eeg", 0.3, None), ("physio", None, 1.0), ("both", 0.1, 1.0)])
def test_kernel_model_matches_sklearn(mode, s_e, s_p):
    xe, xp = data(k=40), data(k=5, seed=8)
    xe_new, xp_new = data(n=10, k=40, seed=1), data(n=10, k=5, seed=9)
    rng = np.random.default_rng(2)
    y = rng.normal(size=(120, 2))  # two targets
    y[:, 0] += np.nan_to_num(xe[:, 0]) * 0.05
    alpha = 3.0
    mine = m.RbfModel(xe, xp, y).predict(xe_new, xp_new, mode, s_e, s_p, alpha)
    ref = reference_predictions(mode, s_e, s_p, alpha, xe, xp, y, xe_new, xp_new)
    np.testing.assert_allclose(mine, ref, rtol=1e-7, atol=1e-9)


def test_more_columns_than_rows_still_works():
    """A small inner fold with the 310 numbers: 60 rows, 310 columns."""
    xe, xp = data(n=60, k=310), data(n=60, k=5, seed=8)
    y = np.random.default_rng(3).normal(size=60)
    xe_new, xp_new = data(n=7, k=310, seed=1), data(n=7, k=5, seed=9)
    mine = m.RbfModel(xe, xp, y).predict(xe_new, xp_new, "both", 0.3, 0.3, 1.0)[:, 0]
    ref = reference_predictions("both", 0.3, 0.3, 1.0, xe, xp, y, xe_new, xp_new)  # y has one column: 1-D result
    np.testing.assert_allclose(mine, ref, rtol=1e-7, atol=1e-9)


def test_grids_are_the_squared_errors_of_predict():
    """Every cell of sse_grids = squared error of the prediction for that (s, alpha), summed on the validation rows."""
    xe, xp = data(k=20), data(k=5, seed=8)
    xe_v, xp_v = data(n=15, k=20, seed=1), data(n=15, k=5, seed=9)
    rng = np.random.default_rng(4)
    y, y_v = rng.normal(size=(120, 2)), rng.normal(size=(15, 2))
    model = m.RbfModel(xe, xp, y)
    grids = model.sse_grids(xe_v, xp_v, y_v)
    n_s = len(m.GAMMA_SCALES)
    assert grids["eeg"].shape == (n_s, 9, 2) and grids["physio"].shape == (n_s, 9, 2) and grids["both"].shape == (n_s, n_s, 9, 2)
    for i, j, a in [(0, 0, 0), (1, 4, 4), (4, 1, 8)]:
        s_e, s_p, alpha = m.GAMMA_SCALES[i], m.GAMMA_SCALES[j], m.ALPHAS[a]
        for mode, cell in (("eeg", grids["eeg"][i, a]), ("physio", grids["physio"][j, a]), ("both", grids["both"][i, j, a])):
            err = ((y_v - model.predict(xe_v, xp_v, mode, s_e, s_p, alpha)) ** 2).sum(axis=0)
            np.testing.assert_allclose(cell, err, rtol=1e-8)


def test_choose_takes_the_smallest_error_per_target():
    n_s = len(m.GAMMA_SCALES)
    grids = {"eeg": np.ones((n_s, 9, 2)), "physio": np.ones((n_s, 9, 2)), "both": np.ones((n_s, n_s, 9, 2))}
    grids["eeg"][1, 4, 0] = 0.0  # target 0
    grids["eeg"][2, 7, 1] = 0.0  # target 1
    grids["physio"][0, 2, 1] = 0.0
    grids["both"][2, 0, 5, 0] = 0.0
    chosen = m.rbf_choose(grids)
    assert chosen["eeg"][0] == (m.GAMMA_SCALES[1], None, m.ALPHAS[4]) and chosen["eeg"][1] == (m.GAMMA_SCALES[2], None, m.ALPHAS[7])
    assert chosen["physio"][1] == (None, m.GAMMA_SCALES[0], m.ALPHAS[2])
    assert chosen["both"][0] == (m.GAMMA_SCALES[2], m.GAMMA_SCALES[0], m.ALPHAS[5])


def synthetic(n_people=40, per=25, k=310, signal=0.0, physio_signal=0.0, nonlinear=0.0, seed=0):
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


def test_pure_noise_gives_r2_near_zero():
    table, x = synthetic(k=30, seed=10)
    pred, _ = m.cross_validate(table, x, 5)
    for t in m.TARGET_KEYS:
        result, _ = m.score(pred[t], m.MODELS, 50, 0)
        for name in PREDICTORS:
            assert abs(result.loc[name, "R2"]) < 0.03, (t, name, result.loc[name, "R2"])


def test_a_linear_signal_is_found_by_the_eeg_models_only():
    table, x = synthetic(k=30, signal=1.5, seed=1)
    pred, _ = m.cross_validate(table, x, 5)
    result, draws = m.score(pred["t2"], m.MODELS, 100, 0)
    for name in ("ridge_eeg", "rbf_eeg", "ridge_both", "rbf_both"):
        assert result.loc[name, "R2"] > 0.2, name
    for name in ("ridge_physio", "rbf_physio"):
        assert abs(result.loc[name, "R2"]) < 0.03, name
    assert m.difference(result, draws, "rbf_both", "rbf_physio")["low"] > 0  # the EEG adds to physiology


def test_a_physiology_signal_is_found_by_physio_and_the_fusions():
    table, x = synthetic(k=30, physio_signal=1.5, seed=2)
    pred, _ = m.cross_validate(table, x, 5)
    result, draws = m.score(pred["t2"], m.MODELS, 100, 0)
    for name in ("ridge_physio", "rbf_physio", "ridge_both", "rbf_both"):
        assert result.loc[name, "R2"] > 0.2, name
    assert abs(result.loc["rbf_eeg", "R2"]) < 0.03 and abs(result.loc["ridge_eeg", "R2"]) < 0.03
    assert m.difference(result, draws, "rbf_both", "rbf_eeg")["low"] > 0  # physiology adds to the EEG
    assert abs(result.loc["rbf_both", "R2"] - result.loc["rbf_physio", "R2"]) < 0.06  # noise columns do not ruin the sum of kernels


def test_a_non_linear_signal_is_found_by_the_kernel_model_not_by_ridge():
    """The purpose of E2: the rating depends on x0 * x1 (no linear part); ridge cannot see it, the RBF model can."""
    table, x = synthetic(n_people=60, per=25, k=6, nonlinear=1.5, seed=3)
    pred, _ = m.cross_validate(table, x, 5)
    result, draws = m.score(pred["t2"], m.MODELS, 100, 0)
    assert abs(result.loc["ridge_eeg", "R2"]) < 0.03
    assert result.loc["rbf_eeg", "R2"] > 0.1
    assert m.difference(result, draws, "rbf_eeg", "ridge_eeg")["low"] > 0


def test_every_trial_is_predicted_once_by_participants_never_seen():
    table, x = synthetic(n_people=20, per=10, k=30)
    pred, folds = m.cross_validate(table, x, 5)
    for t in m.TARGET_KEYS:
        assert pred[t][m.MODELS + ["y"]].notna().all().all()
    assert len(folds) == 10  # 5 folds x 2 targets
    seen = {}
    for _, row in folds.iterrows():
        seen.setdefault(row["target"], []).extend(row["test_participants"].split(","))
    for t in m.TARGET_KEYS:
        assert sorted(seen[t]) == sorted(table["participant_id"].unique())  # each participant in one test fold only


def test_the_ridge_models_are_those_of_e1():
    """ridge_eeg, ridge_physio and ridge_both of E2 = e1, physio and e1_both_2 of E1 (same data, same folds)."""
    table, x = synthetic(n_people=30, per=12, k=40, signal=1.0, physio_signal=1.0, seed=4)
    one, _ = d6e1_models.cross_validate(table, x, 5)
    two, _ = m.cross_validate(table, x, 5)
    for t in m.TARGET_KEYS:
        for new, old in (("ridge_eeg", "e1"), ("ridge_physio", "physio"), ("ridge_both", "e1_both_2")):
            np.testing.assert_allclose(two[t][new], one[t][old], rtol=1e-9, atol=1e-10, err_msg=(t, new))
        np.testing.assert_allclose(two[t]["y"], one[t]["y"])
        np.testing.assert_allclose(two[t]["video_mean"], one[t]["video_mean"])


def test_t2_target_of_each_fold_uses_the_training_statistics():
    table, x = synthetic(n_people=20, per=10, k=30, seed=3)
    pred, folds = m.cross_validate(table, x, 5)
    groups = table["participant_id"].to_numpy()
    raw = table["rating_arousal"].to_numpy()
    for fold, (train_idx, test_idx) in enumerate(GroupKFold(n_splits=5).split(table, groups=groups)):
        mean, std = raw[train_idx].mean(), raw[train_idx].std(ddof=1)
        np.testing.assert_allclose(pred["t2"].loc[test_idx, "y"], (raw[test_idx] - mean) / std)
        row = folds[(folds["fold"] == fold) & (folds["target"] == "t2")].iloc[0]
        assert row["t2_train_mean"] == pytest.approx(mean) and row["t2_train_std"] == pytest.approx(std)
        np.testing.assert_allclose(pred["t1"].loc[test_idx, "y"], table["arousal_z"].to_numpy()[test_idx])


def test_fold_table_columns():
    table, x = synthetic(n_people=20, per=10, k=30, seed=7)
    _, folds = m.cross_validate(table, x, 5)
    for name in ("lam_eeg_ridge_eeg", "lam_physio_ridge_physio", "lam_eeg_ridge_both", "lam_physio_ridge_both"):
        assert np.isclose(folds[name].to_numpy(dtype=float)[:, None], m.PENALTIES).any(axis=1).all()  # a value of the grid
    for name in ("rbf_eeg", "rbf_physio", "rbf_both"):
        assert np.isin(folds[f"alpha_{name}"], m.ALPHAS).all()
    assert np.isin(folds["s_eeg_rbf_eeg"], m.GAMMA_SCALES).all() and np.isin(folds["s_physio_rbf_physio"], m.GAMMA_SCALES).all()
    assert np.isin(folds["s_eeg_rbf_both"], m.GAMMA_SCALES).all() and np.isin(folds["s_physio_rbf_both"], m.GAMMA_SCALES).all()
    assert "s_physio_rbf_eeg" not in folds.columns and "s_eeg_rbf_physio" not in folds.columns  # a single block has one s
    assert (folds["fold_seconds"] > 0).all()


def test_test_ratings_never_reach_the_predictions():
    """No leak of t2: changing the RATINGS of the test participants of fold 0 leaves their predictions unchanged."""
    table, x = synthetic(n_people=20, per=10, k=30, seed=5)
    groups = table["participant_id"].to_numpy()
    _, test_idx = next(iter(GroupKFold(n_splits=5).split(table, groups=groups)))
    first, _ = m.cross_validate(table, x, 5)
    table2 = table.copy()
    table2.loc[test_idx, "rating_arousal"] = 9.0
    second, _ = m.cross_validate(table2, x, 5)
    for name in m.MODELS:
        np.testing.assert_allclose(first["t2"].loc[test_idx, name], second["t2"].loc[test_idx, name], rtol=1e-10)
    assert not np.allclose(first["t2"].loc[test_idx, "y"], second["t2"].loc[test_idx, "y"])  # only the target changed


def test_the_time_guard_stops_a_job_that_is_too_slow():
    table, x = synthetic(n_people=20, per=10, k=30)
    with pytest.raises(TimeoutError, match="budget"):
        m.cross_validate(table, x, 5, budget_s=1e-6)
    m.cross_validate(table, x, 5, budget_s=1e6)  # a large budget changes nothing


def test_run_end_to_end(tmp_path, capsys):
    table, x = synthetic(n_people=30, per=12, k=30, signal=1.0, physio_signal=1.0, seed=6)
    csv, npy = tmp_path / "d6_features.csv", tmp_path / "d6e_eeg310.npy"
    table.to_csv(csv, index=False)
    np.save(npy, x)
    table[KEY].to_csv(index_path(npy), index=False)
    m.run(csv, npy, tmp_path / "out", folds=5, n_boot=30)
    results = pd.read_csv(tmp_path / "out" / "d6e2_results.csv")
    assert len(results) == 2 * len(m.MODELS) and set(results["target"]) == {"t1", "t2"} and set(results["model"]) == set(m.MODELS)
    assert {"R2", "MAE", "RMSE", "R2_low", "R2_high"} <= set(results.columns)
    comparisons = pd.read_csv(tmp_path / "out" / "d6e2_comparisons.csv")
    names = [f"{a} - {b}" for a, b in m.COMPARISONS]
    assert list(comparisons["comparison"]) == names * 2  # the same comparisons on t1 and on t2
    predictions = pd.read_csv(tmp_path / "out" / "d6e2_predictions.csv")
    assert len(predictions) == len(table)
    assert {"rbf_eeg_t1", "rbf_eeg_t2", "ridge_physio_t1", "rbf_both_t2", "ridge_both_t1", "video_mean_t1", "y_t2"} <= set(predictions.columns)
    assert len(pd.read_csv(tmp_path / "out" / "d6e2_folds.csv")) == 10
    out = capsys.readouterr().out
    assert "=== Target t2" in out and "rbf_both - rbf_physio" in out and "projected total" in out


def test_too_few_participants(tmp_path):
    table, x = synthetic(n_people=4, per=10, k=30)
    csv, npy = tmp_path / "d6_features.csv", tmp_path / "d6e_eeg310.npy"
    table.to_csv(csv, index=False)
    np.save(npy, x)
    table[KEY].to_csv(index_path(npy), index=False)
    with pytest.raises(ValueError, match="too few"):
        m.run(csv, npy, tmp_path / "out")


def test_run_in_job_never_raises(tmp_path, capsys):
    m.run_in_job(tmp_path, None)  # no 310 file: a message, no error
    assert "E2 not run" in capsys.readouterr().out
    m.run_in_job(tmp_path, tmp_path / "missing.npy")  # files that do not exist: the error is printed, not raised
    assert "E2 failed" in capsys.readouterr().out


def test_run_in_job_cleans_the_big_files(tmp_path):
    table, x = synthetic(n_people=30, per=12, k=30, seed=6)
    table.to_csv(tmp_path / "d6_features.csv", index=False)
    npy = tmp_path / "d6e_eeg310.npy"
    np.save(npy, x)
    table[KEY].to_csv(index_path(npy), index=False)
    (tmp_path / "features").mkdir()
    m.run_in_job(tmp_path, npy)
    assert (tmp_path / "d6e2_results.csv").is_file()
    assert not npy.exists() and not (tmp_path / "features").exists()
    assert (tmp_path / "d6_features.csv").is_file()
