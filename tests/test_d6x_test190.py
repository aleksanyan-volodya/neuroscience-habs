"""d6x_test190.py, d6x_score.py, d6x_combine.py, and the jobs test190_* of process.py (fake data, no BDF).

What the tests prove: the models see the discovery participants only; the test participants are predicted once; a test
rating changes no prediction; the ridge of ridge_fold is the ridge of d6t_models.run_fold and of d6e1_models; the
scores are the ones of the 30 Nov script; the jobs read participant_table() and never the locked group.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

import d6_02_models
import d6e_features
import d6h_models
import d6t_models
import d6x_combine
import d6x_score
import d6x_test190 as m
import process
from d6b_01_covariances import index_path as cov_index_path
from d6h_features import index_path as hrv_index_path
from test_d6h_models import synthetic as synthetic_body
from test_d6t_models import synthetic as synthetic_t
from test_process_e1 import fake_table as fake_process_table
from trials import KEY


def groups_of(table, n_train):
    people = sorted(table["participant_id"].unique())
    return set(people[:n_train]), set(people[n_train:])


def with_310(table, k=20, signal=0.0, seed=3):
    """A (n, k) matrix of numbers: noise, and the rating (centred) in column 0 with weight `signal`."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(len(table), k))
    x[:, 0] += signal * (table["rating_arousal"].to_numpy() - 5)
    return x


# ---------------------------------------------------------------- the split

def test_split_rows_and_errors():
    groups = np.array(["A", "B", "C", "D", "A"])
    train, test = m.split_rows(groups, {"A", "B"}, {"C", "D"})
    assert list(train) == [0, 1, 4] and list(test) == [2, 3]
    with pytest.raises(ValueError, match="neither"):
        m.split_rows(groups, {"A"}, {"C", "D"})  # B is nowhere
    with pytest.raises(ValueError, match="No training rows"):
        m.split_rows(np.array(["C", "D"]), {"A"}, {"C", "D"})


def test_one_outer_split_changes_only_the_outer_call_and_puts_the_module_back():
    class Module:
        GroupKFold = GroupKFold

    groups = np.repeat(list("ABCDEFGH"), 3)
    with m.one_outer_split([Module], {"A", "B", "C", "D", "E"}, {"F", "G", "H"}):
        outer = list(Module.GroupKFold(n_splits=1).split(np.zeros((24, 1)), groups=groups))
        inner = list(Module.GroupKFold(n_splits=5).split(np.zeros((15, 1)), groups=groups[:15]))
    assert len(outer) == 1 and set(groups[outer[0][0]]) == set("ABCDE") and set(groups[outer[0][1]]) == set("FGH")
    assert len(inner) == 5  # the inner folds are the real GroupKFold
    assert Module.GroupKFold is GroupKFold  # put back
    with pytest.raises(ValueError):
        GroupKFold(n_splits=1)  # the real one refuses 1: nothing else can be taken for the outer call


def test_one_outer_split_puts_the_module_back_after_an_error():
    class Module:
        GroupKFold = GroupKFold

    with pytest.raises(RuntimeError):
        with m.one_outer_split([Module], {"A"}, {"B"}):
            raise RuntimeError("boom")
    assert Module.GroupKFold is GroupKFold


# ---------------------------------------------------------------- ridge_fold = the ridge of d6t_models and d6e1_models

def test_ridge_fold_gives_the_numbers_of_run_fold_on_the_same_block():
    """The 'l' block of d6t_models.run_fold and the block of ridge_fold are the same ridge: same predictions."""
    table, covs, emb = synthetic_t(emb_signal=0.8)
    xp = table[d6_02_models.PHYSIO].to_numpy(dtype=float)
    a_block = table[d6_02_models.EEG].to_numpy(dtype=float)
    train_ids, test_ids = groups_of(table, 14)
    train_idx, test_idx = m.split_rows(table["participant_id"].to_numpy(), train_ids, test_ids)
    ref, y_ref, vm_ref, _ = d6t_models.run_fold(table, a_block, xp, emb, covs, train_idx, test_idx)
    mine, y_mine, vm_mine, rows = m.ridge_fold(table, emb, xp, train_idx, test_idx)
    for a in ("t2", "t6"):
        np.testing.assert_allclose(y_mine[a], y_ref[a], rtol=1e-12)
        for mine_name, ref_name in (("e_eeg", "l_eeg"), ("e_both_1", "l_both_1"), ("e_both_2", "l_both_2"), ("physio", "physio")):
            np.testing.assert_allclose(mine[a][mine_name], ref[a][ref_name], rtol=1e-8, atol=1e-10, err_msg=f"{a} {mine_name}")
    np.testing.assert_allclose(mine["t2"]["video_mean"], ref["t2"]["video_mean"])
    np.testing.assert_allclose(vm_mine["t6"], vm_ref["t6"])
    assert rows["t2"]["t2_train_mean"] == pytest.approx(table["rating_arousal"].to_numpy()[train_idx].mean())


# ---------------------------------------------------------------- stage ridge: no leak, the right target, the right rows

@pytest.fixture
def body():
    table, hrv = synthetic_body(seed=1)
    x310 = with_310(table, signal=0.6)
    return table, hrv, x310


def test_stage_ridge_trains_on_discovery_and_predicts_the_others_once(body, capsys):
    table, _, x310 = body
    train_ids, test_ids = groups_of(table, 12)
    out, folds = m.stage_ridge(table, x310, train_ids, test_ids)
    log = capsys.readouterr().out
    n_test = int(table["participant_id"].isin(test_ids).sum())
    assert len(out) == n_test and set(out["participant_id"]) == test_ids  # the test rows, each once
    assert not out.duplicated(KEY).any()
    checks = [line for line in log.splitlines() if "check t2" in line]
    assert len(checks) == 4 and all(line.endswith("OK") for line in checks), checks  # ridge_fold = d6e1, to 1e-6
    assert "training set" in log  # (the fake training set is not the 69 / 4 923 of the report: DIFFERENT, no stop)
    # the target is standardised with the TRAINING ratings only
    raw = table["rating_arousal"].to_numpy()
    train = table["participant_id"].isin(train_ids).to_numpy()
    test_raw = table.loc[table["participant_id"].isin(test_ids), "rating_arousal"].to_numpy()
    expected = (test_raw - raw[train].mean()) / raw[train].std(ddof=1)
    np.testing.assert_allclose(out["y_t2"], expected, rtol=1e-12)
    np.testing.assert_allclose(folds.loc[folds["target"] == "t2", "t2_train_mean"].iloc[0], raw[train].mean())
    assert folds["n_train"].iloc[0] == int(train.sum()) and folds["n_test_participants"].iloc[0] == len(test_ids)
    # the columns the report needs
    for name in ("physio_t2", "e1_t2", "e1_both_2_t2", "ref_eeg_t2", "video_mean_t2", "e_eeg_t6", "e_both_2_t6", "physio_t6", "y_t6"):
        assert name in out.columns, name
    assert out.drop(columns=KEY).notna().all().all()


def test_a_test_rating_changes_no_prediction(body):
    """The ratings of the test participants are used for the scores only. Changing them changes y, never a prediction."""
    table, _, x310 = body
    train_ids, test_ids = groups_of(table, 12)
    first, _ = m.stage_ridge(table, x310, train_ids, test_ids)
    changed = table.copy()
    test = changed["participant_id"].isin(test_ids)
    changed.loc[test, "rating_arousal"] = 9 - changed.loc[test, "rating_arousal"]  # a different rating for every test trial
    changed["arousal_z"] = changed.groupby("participant_id")["rating_arousal"].transform(lambda r: (r - r.mean()) / (r.std() + 1e-9))
    second, _ = m.stage_ridge(changed, x310, train_ids, test_ids)
    assert not np.allclose(first["y_t2"], second["y_t2"])  # the truth did change
    predictions = [c for c in first.columns if c not in KEY and not c.startswith("y_") and c != "participant_id"]
    for name in predictions:
        np.testing.assert_allclose(first[name], second[name], rtol=1e-12, err_msg=name)


def test_the_test_numbers_change_the_predictions_and_the_training_numbers_too(body):
    """A control for the test above: the predictions do depend on the numbers of the test trials (and of the training ones)."""
    table, _, x310 = body
    train_ids, test_ids = groups_of(table, 12)
    first, _ = m.stage_ridge(table, x310, train_ids, test_ids)
    other = x310.copy()
    other[table["participant_id"].isin(test_ids).to_numpy(), 0] += 5
    second, _ = m.stage_ridge(table, other, train_ids, test_ids)
    assert not np.allclose(first["e1_t2"], second["e1_t2"])


def test_a_signal_of_the_310_numbers_is_found_on_test_participants(body):
    table, _, x310 = body
    train_ids, test_ids = groups_of(table, 12)
    out, _ = m.stage_ridge(table, x310, train_ids, test_ids)
    r2 = d6_02_models.r2(out["y_t2"].to_numpy(), out["e1_t2"].to_numpy())
    assert r2 > 0.1  # the rating (centred) is in column 0 with weight 0.6
    assert d6_02_models.r2(out["y_t2"].to_numpy(), out["ref_eeg_t2"].to_numpy()) < 0.05  # the 5 EEG numbers are noise


# ---------------------------------------------------------------- other stages

def test_stage_hrv_gives_the_body_channels_on_the_test_participants(tmp_path):
    table, hrv = synthetic_body(gsr_weight=0.8, seed=2)
    features = tmp_path / "d6_features.csv"
    table.to_csv(features, index=False)
    hrv_path = tmp_path / "d6h_hrv.npy"
    np.save(hrv_path, hrv)
    table[KEY].to_csv(hrv_index_path(hrv_path), index=False)
    train_ids, test_ids = groups_of(table, 15)
    out, folds = m.stage_hrv(features, hrv_path, train_ids, test_ids)
    assert set(out["participant_id"]) == test_ids and len(out) == int(table["participant_id"].isin(test_ids).sum())
    for name in ("gsr_t2", "resp_t2", "ecg_hr_t2", "video_mean_t2", "y_t2"):
        assert name in out.columns
    assert d6_02_models.r2(out["y_t2"].to_numpy(), out["gsr_t2"].to_numpy()) > 0.05  # GSR carries the rating here
    assert abs(d6_02_models.r2(out["y_t2"].to_numpy(), out["resp_t2"].to_numpy())) < 0.05


def test_stage_xgb_runs_on_one_split(body, monkeypatch):
    import d6e3_models

    monkeypatch.setattr(d6e3_models, "COMBOS", d6e3_models.COMBOS[:2])
    monkeypatch.setattr(d6e3_models, "N_ESTIMATORS_MAX", 30)
    monkeypatch.setattr(d6e3_models, "EARLY_STOPPING_ROUNDS", 5)
    table, _, x310 = body
    train_ids, test_ids = groups_of(table, 12)
    out, folds = m.stage_xgb(table, x310, train_ids, test_ids)
    assert set(out["participant_id"]) == test_ids and {"xgb_eeg_t2", "xgb_physio_t2", "xgb_both_t2"} <= set(out.columns)
    assert d6e3_models.GroupKFold is GroupKFold  # put back


def test_stage_lab_gives_the_ten_models_for_t2_and_t6(tmp_path):
    table, covs, emb = synthetic_t(emb_signal=0.8)
    features, cov_path, emb_path, trials_path = (tmp_path / "d6_features.csv", tmp_path / "d6b_covariances.npy",
                                                 tmp_path / "labram_embeddings.npy", tmp_path / "labram_trials.csv")
    table.to_csv(features, index=False)
    np.save(cov_path, covs)
    table[KEY].to_csv(cov_index_path(cov_path), index=False)
    np.save(emb_path, emb)
    table[KEY].to_csv(trials_path, index=False)
    train_ids, test_ids = groups_of(table, 14)
    out, folds = m.stage_lab(features, cov_path, emb_path, trials_path, train_ids, test_ids)
    assert set(out["participant_id"]) == test_ids
    for model in d6t_models.SCORED["t2"]:
        assert f"{model}_t2" in out.columns, model
    for model in d6t_models.SCORED["t6"]:
        assert f"{model}_t6" in out.columns, model
    assert set(folds["target"]) == {"t2", "t6"}


def test_stage_rbf_plumbing_with_a_fake_kernel_model(body, monkeypatch):
    """d6e2_models needs torch (not always on the PC). Here the kernel part is replaced by a fake: this checks the one-split wiring
    of stage_rbf (train = discovery, test = the others, the module put back). The real RBF model is tested by test_d6e2_models.py."""
    import sys
    import types

    try:
        import torch  # noqa: F401
    except ImportError:
        stub = types.ModuleType("torch")
        stub.float64 = "float64"
        stub.cuda = types.SimpleNamespace(is_available=lambda: False)
        monkeypatch.setitem(sys.modules, "torch", stub)
    sys.modules.pop("d6e2_models", None)
    import d6e2_models

    seen = {}

    class FakeRbf:
        def __init__(self, xe, xp, y):
            seen["n_train"] = len(xe)
            self.mean = y.mean(axis=0)

        def predict(self, xe, xp, mode, s_e, s_p, alpha):
            return np.tile(self.mean, (len(xe), 1))

    monkeypatch.setattr(d6e2_models, "rbf_inner_search", lambda xe, xp, y, groups: None)
    monkeypatch.setattr(d6e2_models, "rbf_choose", lambda grids: {mode: [(1.0, 1.0, 1.0)] * 2 for mode in d6e2_models.MODES})
    monkeypatch.setattr(d6e2_models, "RbfModel", FakeRbf)
    table, _, x310 = body
    train_ids, test_ids = groups_of(table, 12)
    out, folds = m.stage_rbf(table, x310, train_ids, test_ids)
    assert seen["n_train"] == int(table["participant_id"].isin(train_ids).sum())  # the kernel model saw the discovery rows only
    assert set(out["participant_id"]) == test_ids and {"rbf_eeg_t2", "rbf_physio_t2", "rbf_both_t2", "video_mean_t2"} <= set(out.columns)
    assert d6e2_models.GroupKFold is GroupKFold  # put back


# ---------------------------------------------------------------- the scores

def small_frame(seed=0, n_people=40, per=10):
    rng = np.random.default_rng(seed)
    people = np.repeat([f"T{i:03d}" for i in range(n_people)], per)
    y = rng.normal(size=len(people))
    return pd.DataFrame({"participant_id": people, "y": y, "good": y + rng.normal(size=len(people)) * 0.5,
                         "bad": rng.normal(size=len(people)), "flat": np.zeros(len(people))})


def test_balanced_accuracy_is_the_one_of_the_30_nov_script():
    """Same formula and same draws as script_classification_secondaire.py (class high = value > 0)."""
    data = small_frame()
    point, boot = d6x_score.balanced_accuracy(data, ["good", "bad", "flat"], n_boot=200, seed=0)
    y = data["y"].to_numpy() > 0
    for model in ("good", "bad", "flat"):
        yhat = data[model].to_numpy() > 0
        want = (np.mean(yhat[y]) + np.mean(~yhat[~y])) / 2
        assert point[model] == pytest.approx(want)
    assert point["flat"] == pytest.approx(0.5)  # a constant prediction: chance
    assert point["good"] > 0.7 and abs(point["bad"] - 0.5) < 0.12
    # the same draws as the script: rng.integers(0, P, size=(n_boot, P)) over the sorted participants
    uniq, inverse = np.unique(data["participant_id"].to_numpy(), return_inverse=True)
    draws = np.random.default_rng(0).integers(0, len(uniq), size=(200, len(uniq)))
    yhat = data["good"].to_numpy() > 0
    first = draws[0]
    tp = sum(((yhat & y)[inverse == p]).sum() for p in first)
    fn = sum(((~yhat & y)[inverse == p]).sum() for p in first)
    fp = sum(((yhat & ~y)[inverse == p]).sum() for p in first)
    tn = sum(((~yhat & ~y)[inverse == p]).sum() for p in first)
    assert boot["good"].iloc[0] == pytest.approx((tp / (tp + fn) + tn / (tn + fp)) / 2)


def test_score_target_r2_and_paired_differences():
    data = small_frame()
    predictions = pd.DataFrame({"participant_id": data["participant_id"], "start_marker": range(len(data)), "video": "v",
                                "y_t2": data["y"], "physio_t2": data["bad"], "e1_t2": data["good"] * 0.5,
                                "e1_both_2_t2": data["good"] * 0.6 + data["bad"] * 0.1})
    results, differences = d6x_score.score_target(
        predictions, "t2", ["physio", "e1", "e1_both_2"],
        [("EEG added to body, EEG 310", "e1_both_2", "physio"), ("body added to EEG, EEG 310", "e1_both_2", "e1")], True, 300, 0)
    r2 = results[results["metric"] == "R2"].set_index("model")
    for model in ("physio", "e1", "e1_both_2"):
        assert r2.loc[model, "value"] == pytest.approx(d6_02_models.r2(data["y"].to_numpy(), predictions[f"{model}_t2"].to_numpy()))
        assert r2.loc[model, "low"] <= r2.loc[model, "value"] <= r2.loc[model, "high"] or model == "physio"
    assert (results["n_participants"] == 40).all() and (results["n_trials"] == 400).all()
    diff = differences[(differences["metric"] == "R2")].set_index("comparison")
    delta = diff.loc["EEG added to body, EEG 310", "delta"]
    assert delta == pytest.approx(r2.loc["e1_both_2", "value"] - r2.loc["physio", "value"])
    assert diff.loc["EEG added to body, EEG 310", "low"] > 0  # the fusion is clearly better than a noise model
    assert {"R2", "balanced_accuracy"} == set(differences["metric"])


def test_score_stage_uses_the_registry_and_skips_what_is_missing():
    table, hrv = synthetic_body(seed=0)
    train_ids, test_ids = groups_of(table, 12)
    out, _ = m.stage_ridge(table, with_310(table, signal=0.5), train_ids, test_ids)
    results, differences = d6x_score.score_stage("ridge", out, n_boot=100)
    assert set(results["target"]) == {"t2", "t6"}
    t2 = results[(results["target"] == "t2") & (results["metric"] == "R2")]
    assert {"video_mean", "physio", "ref_eeg", "e1", "e1_both_2"} == set(t2["model"])
    assert set(results[results["target"] == "t6"]["model"]) == {"physio", "e_eeg", "e_both_2"}
    assert set(results[(results["target"] == "t6")]["metric"]) == {"R2"}  # no balanced accuracy for t6
    assert set(differences["comparison"]) == {"EEG added to body, EEG 310", "body added to EEG, EEG 310"}
    nothing = d6x_score.score_stage("xgb", out)
    assert len(nothing[0]) == 0 and len(nothing[1]) == 0  # this file has no xgb models


def test_cell_formats_the_negative_numbers_for_latex():
    assert d6x_score.cell(0.0123456, -0.0004, 0.0201) == "0.0123 [$-$0.0004, 0.0201]"
    assert d6x_score.cell(-0.5, -0.6, -0.4, 3) == "$-$0.500 [$-$0.600, $-$0.400]"


def test_table_one_has_the_13_rows_of_the_report():
    assert len(d6x_score.TABLE_ROWS_T2) == 13
    labels = [label for label, _, _ in d6x_score.TABLE_ROWS_T2]
    assert labels[0].startswith("video_mean") and "EEG 310 + body" in labels and "LaBraM + body" in labels
    assert len(set(labels)) == 13


# ---------------------------------------------------------------- the job (process.py), ALL_PARTICIPANTS stays False

N_PEOPLE_JOB = 12


@pytest.fixture
def job(monkeypatch, tmp_path):
    """process.process with fake participants, JOB = test190_ridge. 6 discovery and 6 other participants.

    splits.participants (the locked function) fails if it is called for a test job.
    """
    table = fake_process_table()
    ids = sorted(table["participant_id"].unique())
    groups = pd.DataFrame({"cohort": 1, "group": ["discovery"] * 6 + ["confirmation"] * 6}, index=pd.Index(ids, name="participant_id"))
    data_dir = tmp_path / "data"
    for pid in ids:
        (data_dir / "PREPROCESSED" / pid).mkdir(parents=True)

    def fake_build_table(data_dir, participant_ids, trials=None, skipped=None):
        return table[table["participant_id"].isin(participant_ids)].reset_index(drop=True)

    def fake_build_features(data_dir, part, trials):
        rng = np.random.default_rng(int(part["participant_id"].iloc[0][1:]))
        x = rng.normal(size=(len(part), 310))
        x[:, 0] = part["rating_arousal"].to_numpy() - 5 + 0.2 * rng.normal(size=len(part))
        return x

    def fake_save_hrv(data_dir, part, trials, path):
        rng = np.random.default_rng(int(part["participant_id"].iloc[0][1:]))
        values = np.column_stack([rng.normal(size=len(part)), rng.normal(size=len(part)), np.ones(len(part)), part["ecg_hr"].to_numpy()])
        np.save(path, values)

    def locked(*args, **kwargs):
        pytest.fail("a test job must not call splits.participants (locked)")

    d6e_features._first_channels[:] = [[f"ch{i}" for i in range(62)]]
    monkeypatch.setattr(process, "JOB", "test190_ridge")
    assert process.ALL_PARTICIPANTS is False  # the switch is not changed
    monkeypatch.setattr(process, "participant_table", lambda: groups)
    monkeypatch.setattr(m, "participant_table", lambda: groups)
    monkeypatch.setattr(process, "participants", locked)
    monkeypatch.setattr(process, "match_trials", lambda d: pd.DataFrame())
    monkeypatch.setattr(process, "build_table", fake_build_table)
    monkeypatch.setattr(d6e_features, "build_features", fake_build_features)
    monkeypatch.setattr(process, "save_hrv", fake_save_hrv)
    monkeypatch.setattr(process, "save_covariances", lambda *a, **k: pytest.fail("this job must not compute covariances"))
    return data_dir, tmp_path / "out", table


def test_job_test190_ridge_end_to_end(job, capsys):
    data_dir, out_dir, table = job
    process.process(data_dir, out_dir)
    log = capsys.readouterr().out
    assert "TEST RUN (part 6)" in log and "=== Test stage ridge" in log and "=== Test stage hrv" in log
    assert "FAILED" not in log
    for stage in ("ridge", "hrv"):
        for kind in ("predictions", "fold", "results", "differences"):
            assert (out_dir / f"d6x_{stage}_{kind}.csv").is_file(), (stage, kind)
    predictions = pd.read_csv(out_dir / "d6x_ridge_predictions.csv")
    assert len(predictions) == 90 and set(predictions["participant_id"]) == set(sorted(table["participant_id"].unique())[6:])
    results = pd.read_csv(out_dir / "d6x_ridge_results.csv")
    r2 = results[(results["target"] == "t2") & (results["metric"] == "R2")].set_index("model")["value"]
    assert r2["e1"] > 0.1  # column 0 of the 310 numbers holds the rating: found on participants never seen
    assert not (out_dir / "d6e_eeg310.npy").exists() and not (out_dir / "features").exists()  # the big files are gone
    assert not (out_dir / "d6h_hrv.npy").exists()


def test_job_test190_does_not_change_the_other_jobs(job, monkeypatch, capsys):
    data_dir, out_dir, table = job
    monkeypatch.setattr(process, "JOB", "d6")
    monkeypatch.setattr(process, "COVARIANCES", False)
    monkeypatch.setattr(process, "RUN_MODELS", False)
    monkeypatch.setattr(process, "participants", lambda group: sorted(table["participant_id"].unique())[:6])
    process.process(data_dir, out_dir)
    log = capsys.readouterr().out
    assert "TEST RUN" not in log and "6 discovery participants found" in log  # a normal job still reads discovery only


# ---------------------------------------------------------------- the combine script

def test_combine_reads_the_stage_files_and_writes_the_results(body, tmp_path, capsys):
    table, _, x310 = body
    train_ids, test_ids = groups_of(table, 12)
    out, folds = m.stage_ridge(table, x310, train_ids, test_ids)
    folder = tmp_path / "out_ridge"
    m.save_stage("ridge", out, folds, folder)
    capsys.readouterr()
    results, differences, table_one = d6x_combine.combine([folder], tmp_path / "res")
    log = capsys.readouterr().out
    assert "Stages not found" in log and "WARNING: stage ridge has" in log  # the fake data have 18 test participants, not 190
    for name in ("results", "differences", "table1", "sizes"):
        assert (tmp_path / "res" / f"d6x_test190_{name}.csv").is_file()
    assert len(table_one) == 13
    filled = table_one[table_one["R2"] != ""]["row"].tolist()
    assert set(filled) == {"video_mean (baseline)", "Body, 5 measures", "EEG, 5 measures", "EEG, 310 numbers", "EEG 310 + body"}
    # the scores of the combine script are the ones that the job printed (same file, same draws)
    saved = pd.read_csv(folder / "d6x_ridge_results.csv")
    got = results[results["stage"] == "ridge"].reset_index(drop=True)
    pd.testing.assert_frame_equal(saved[["target", "model", "metric", "value", "low", "high"]],
                                  got[["target", "model", "metric", "value", "low", "high"]].reset_index(drop=True), check_exact=False)


def test_job_test190_eeg310_runs_the_four_stages_and_goes_on_after_a_failure(job, monkeypatch, capsys):
    """test190_eeg310 = ridge, hrv, rbf, xgb in this order. A stage that fails does not stop the next ones."""
    data_dir, out_dir, table = job
    assert m.STAGES_OF_JOB["test190_eeg310"] == ("ridge", "hrv", "rbf", "xgb")
    assert m.STAGES_OF_JOB["test190_lab"] == ("lab",)
    monkeypatch.setattr(process, "JOB", "test190_eeg310")
    calls = []

    def fake_rbf(*args, **kwargs):
        calls.append("rbf")
        raise RuntimeError("no torch")

    def fake_xgb(table, eeg310, train_ids, test_ids, budget_s=None):
        calls.append("xgb")
        train_idx, test_idx = m.split_rows(table["participant_id"].to_numpy(), train_ids, test_ids)
        out = m.keys_frame(table, test_idx)
        out["y_t2"] = 0.0
        out["xgb_eeg_t2"] = 0.0
        return out, m.fold_table(table, train_idx, test_idx, {"t2": {}})

    monkeypatch.setattr(m, "stage_rbf", fake_rbf)
    monkeypatch.setattr(m, "stage_xgb", fake_xgb)
    process.process(data_dir, out_dir)
    log = capsys.readouterr().out
    assert calls == ["rbf", "xgb"] and "[rbf] FAILED" in log
    for name in ("d6x_ridge_predictions.csv", "d6x_hrv_predictions.csv", "d6x_xgb_predictions.csv"):
        assert (out_dir / name).is_file(), name
    assert not (out_dir / "d6x_rbf_predictions.csv").exists()
