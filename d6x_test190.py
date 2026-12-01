"""D6: test on the participants that are not in the discovery group (190 in the report). Part 6.

Question: do the models of the report, fitted on the discovery participants only, predict the arousal rating of
participants they never saw? Status: EXPLORATORY.

THE RULE IS FIXED HERE, BEFORE THE RUN. NOTHING IS CHANGED AFTER THE SCORES ARE SEEN.
- Training: the discovery participants only (69 in the report, 4 923 trials). Every number that depends on the rating or
  on the other participants (the standardisation of the target, video_mean, the median that replaces a NaN, the mean and
  standard deviation of each column, the ridge penalties, the RBF and XGBoost settings, the tangent space) is computed
  on these participants. The inner folds are over the discovery participants only.
- Test: the other participants, predicted ONCE. Nothing is fitted again, nothing is chosen on the test.
- Same code as the discovery experiments: d6e1 (E1), d6h (body channels), d6e2 (RBF), d6e3 (XGBoost), d6t (Riemannian,
  LaBraM). The files d6e*_models.py, d6h_models.py, d6t_models.py are NOT changed. Their outer GroupKFold is replaced,
  for the duration of the call, by ONE split: train = discovery, test = the others (one_outer_split). Their inner
  folds are not touched.
- The scores (R2, balanced accuracy, 95 % bootstrap over the test participants) are in d6x_score.py.
- The target t6 (rating minus video_mean) is computed for the ridge models (stage "ridge" and "lab"), with the code of
  d6t_models.py (video_mean of a training row without the person himself; video_mean of a test row from the training
  participants only).

THE CONFIRMATION LOCK. splits.participants("confirmation") is NOT used: it raises PermissionError until
reports/frozen_choices.md exists, and this file does not exist. process.py reads participant_table() (as ALL_PARTICIPANTS
does). ALL_PARTICIPANTS stays False. Tell the team before the run.

Two jobs (process.py, JOB), one at a time (1 hour per job). Decided with Ilyass on 1 Dec 2026: "test190_eeg310" (the
stages of test190_ridge and test190_nl together, about 25 to 30 min [estimate]) and "test190_lab". The two smaller jobs
stay available if a job is too long:
    test190_ridge   features + 310 EEG numbers + HRV. Stages: ridge (E1 models and t6 of the 310 numbers), hrv (GSR,
                    respiration, heart rate). About 15 to 20 min [estimate].
    test190_nl      features + 310 EEG numbers. Stages: rbf (needs torch), xgb (needs xgboost and, for speed, a GPU).
                    About 25 min [estimate].
    test190_lab     features + covariances + LaBraM embeddings. Stage: lab (Riemannian, LaBraM, with the t6 target).
                    About 30 min [estimate].
Each stage writes d6x_<stage>_predictions.csv, _fold.csv, _results.csv, _differences.csv in out_dir. Then, on the PC:

    python d6x_combine.py out_ridge out_nl out_lab --out-dir results_test190

The report says "test on 190 participants". It does not say "confirmation".
"""

import contextlib
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import d6x_score
from d6_02_models import PHYSIO
from d6c_models import INNER_FOLDS, choose, penalty_columns
from d6e_common import fold_targets, video_mean_prediction
from splits import participant_table
from trials import KEY

EXPECTED_TRAIN = (69, 4923)  # participants and trials of the discovery runs of the report (E1, T, 1 Dec 2026)
EXPECTED_TEST = 190
STAGES_OF_JOB = {"test190_eeg310": ("ridge", "hrv", "rbf", "xgb"), "test190_lab": ("lab",),
                 "test190_ridge": ("ridge", "hrv"), "test190_nl": ("rbf", "xgb")}  # ridge + nl = eeg310, in one job
MIN_LEFT_S = {"rbf": 5 * 60, "xgb": 15 * 60}  # time left in the job needed to start a stage [estimates]
FLOAT_FORMAT = "%.6g"
FITS_E = [("e_eeg", "eeg", "eeg"), ("e_both_1", "both", "both_1"), ("e_both_2", "both", "both_2"), ("physio", "physio", "physio")]
ANALYSES = ("t2", "t6")


# ---------------------------------------------------------------- the split: discovery against the others

def group_ids():
    """(train ids, test ids): the discovery participants and the others of split_files/participants.csv.

    participant_table() is not locked; splits.participants("confirmation") is, and is not used here.
    """
    groups = participant_table()["group"]
    return set(groups.index[groups == "discovery"]), set(groups.index[groups == "confirmation"])


def split_rows(groups, train_ids, test_ids):
    """(train_idx, test_idx): the rows of the discovery participants and the rows of the test participants."""
    groups = np.asarray(groups)
    train_idx = np.flatnonzero(np.isin(groups, list(train_ids)))
    test_idx = np.flatnonzero(np.isin(groups, list(test_ids)))
    if len(train_idx) + len(test_idx) != len(groups):
        unknown = sorted(set(groups[~np.isin(groups, list(train_ids) + list(test_ids))]))
        raise ValueError(f"{len(groups) - len(train_idx) - len(test_idx)} rows of participants that are neither in the "
                         f"training nor in the test group: {unknown[:5]}.")
    if not len(train_idx) or not len(test_idx):
        raise ValueError(f"No training rows ({len(train_idx)}) or no test rows ({len(test_idx)}).")
    return train_idx, test_idx


class _OneSplit:
    """Stands for GroupKFold(n_splits=1): one split, train = discovery participants, test = the others."""

    def __init__(self, train_ids, test_ids):
        self.train_ids, self.test_ids = train_ids, test_ids

    def get_n_splits(self, *args, **kwargs):
        return 1

    def split(self, X=None, y=None, groups=None):
        if groups is None:
            raise ValueError("The groups (participants) are needed.")
        yield split_rows(groups, self.train_ids, self.test_ids)


@contextlib.contextmanager
def one_outer_split(modules, train_ids, test_ids):
    """In `modules`, GroupKFold(n_splits=1) gives the one split train = discovery, test = the others.

    Any other number of splits (the inner folds, 5) goes to the real GroupKFold. The modules are put back as they were.
    The outer call of each module is GroupKFold(n_splits=n_folds) with n_folds = 1 (cross_validate(..., 1)): the real
    GroupKFold refuses 1, so nothing else can be taken for it.
    """
    real = GroupKFold

    def factory(*args, **kwargs):
        n_splits = kwargs.get("n_splits", args[0] if args else 5)
        if n_splits == 1:
            return _OneSplit(train_ids, test_ids)
        return real(*args, **kwargs)

    saved = [(module, module.GroupKFold) for module in modules]
    for module in modules:
        module.GroupKFold = factory
    try:
        yield
    finally:
        for module, original in saved:
            module.GroupKFold = original


# ---------------------------------------------------------------- ridge on any block, targets t2 and t6

def ridge_fold(table, x, xp, train_idx, test_idx):
    """The ridge models of d6t_models.run_fold, for ONE block `x` (here the 310 EEG numbers), targets t2 and t6.

    Same steps as d6t_models.run_fold (SharedRidge, inner_targets, choose, residual_pair), without the Riemannian
    block. Models: e_eeg, e_both_1, e_both_2 (x alone, x + body with one shared penalty, with one penalty per block),
    physio (the body alone). Returns (predictions {target: {model: array}}, y of the test rows {target: array},
    video_mean of the test rows {target: array}, rows {target: dict}).
    """
    from d6t_models import SharedRidge, inner_targets, residual_pair

    groups = table["participant_id"].to_numpy()
    videos = table["video"].to_numpy()
    targets, (t2_mean, t2_std) = fold_targets(table, train_idx, test_idx)
    t1_train = targets["t1"][0]
    t2_train, t2_test = targets["t2"]
    g_train, v_train, v_test = groups[train_idx], videos[train_idx], videos[test_idx]
    r_train, r_test, vm_t6 = residual_pair(t2_train, t2_test, g_train, v_train, v_test)
    y_train = {"t2": t2_train, "t6": r_train}
    y_test = {"t2": t2_test, "t6": r_test}
    xe_train, xe_test, xp_train, xp_test = x[train_idx], x[test_idx], xp[train_idx], xp[test_idx]
    inner_splits = list(GroupKFold(n_splits=INNER_FOLDS).split(xp_train, groups=g_train))
    for fit_idx, val_idx in inner_splits:
        assert set(g_train[fit_idx]).isdisjoint(g_train[val_idx])  # no participant in both parts of an inner fold
    inner_y = inner_targets(t1_train, t2_train, g_train, v_train, inner_splits)
    total = {a: None for a in ANALYSES}
    for (fit_idx, val_idx), ys in zip(inner_splits, inner_y):
        shared = SharedRidge(xe_train[fit_idx], xp_train[fit_idx])
        for a in ANALYSES:
            y_fit, y_val = ys[a]
            grids = shared.target(y_fit).sse_grids(xe_train[val_idx], xp_train[val_idx], y_val)
            total[a] = grids if total[a] is None else {k: total[a][k] + grids[k] for k in grids}
    shared = SharedRidge(xe_train, xp_train)
    preds = {a: {} for a in ANALYSES}
    rows = {a: {"t2_train_mean": t2_mean, "t2_train_std": t2_std} for a in ANALYSES}
    for a in ANALYSES:
        chosen = choose(total[a])
        ridge = shared.target(y_train[a])
        for name, mode, key in FITS_E:
            lam_e, lam_p = chosen[key]
            preds[a][name] = ridge.predict(xe_test, xp_test, mode, lam_e, lam_p)
            rows[a].update(penalty_columns(name, lam_e, lam_p))
    video_mean = {}
    video_mean["t2"], share = video_mean_prediction(v_train, t2_train, v_test)
    preds["t2"]["video_mean"] = video_mean["t2"]
    video_mean["t6"] = vm_t6  # what the residual removes (not a model of t6)
    for a in ANALYSES:
        rows[a]["video_known_share"] = share
    return preds, y_test, video_mean, rows


# ---------------------------------------------------------------- the prediction files

def test_rows_of(pred, test_idx):
    """Checks that a cross_validate result holds a prediction for the test rows and for nothing else."""
    done = np.flatnonzero(pred["y"].notna().to_numpy())
    if not np.array_equal(done, np.sort(test_idx)):
        raise AssertionError(f"Predictions for {len(done)} rows, {len(test_idx)} test rows expected, or other rows.")


def keys_frame(table, test_idx):
    return table[KEY].iloc[test_idx].reset_index(drop=True)


def from_cv(table, test_idx, pred, models, targets=("t2",)):
    """Prediction frame (keys, y_<t>, <model>_<t>) of the test rows, from the {target: frame} of a cross_validate."""
    out = keys_frame(table, test_idx)
    for t in targets:
        test_rows_of(pred[t], test_idx)
        out[f"y_{t}"] = pred[t].loc[test_idx, "y"].to_numpy()
        for model in models:
            out[f"{model}_{t}"] = pred[t].loc[test_idx, model].to_numpy()
    return out


def from_fold(table, test_idx, preds, y_test, video_mean, models_by_target, extra=None):
    """Prediction frame of the test rows, from the output of ridge_fold or d6t_models.run_fold."""
    out = keys_frame(table, test_idx)
    for t, models in models_by_target.items():
        out[f"y_{t}"] = y_test[t]
        for model in models:
            out[f"{model}_{t}"] = preds[t][model]
    out["video_mean_t6"] = video_mean["t6"]
    for name, values in (extra or {}).items():
        out[name] = values
    return out


def fold_table(table, train_idx, test_idx, rows_by_target):
    """One row per target: what the training standardisation was, and the sizes."""
    groups = table["participant_id"].to_numpy()
    base = {"n_train": len(train_idx), "n_test": len(test_idx), "n_train_participants": len(set(groups[train_idx])),
            "n_test_participants": len(set(groups[test_idx]))}
    return pd.DataFrame([{"target": t, **base, **row} for t, row in rows_by_target.items()])


def check_train(stage, table, train_idx):
    """Prints whether the training set is the one of the report (69 participants, 4 923 trials). Never stops the job."""
    n_people, n_trials = len(set(table["participant_id"].to_numpy()[train_idx])), len(train_idx)
    status = "OK" if (n_people, n_trials) == EXPECTED_TRAIN else "DIFFERENT"
    print(f"[{stage}] training set: {n_people} participants, {n_trials} trials; the report has {EXPECTED_TRAIN[0]} and "
          f"{EXPECTED_TRAIN[1]}: {status}", flush=True)
    return status


def save_stage(stage, predictions, folds, out_dir):
    """Writes the four files of a stage and prints the scores. The scores are computed from the file just written."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"d6x_{stage}_predictions.csv"
    predictions.to_csv(path, index=False, float_format=FLOAT_FORMAT)
    folds.to_csv(out_dir / f"d6x_{stage}_fold.csv", index=False)
    n_people = predictions["participant_id"].nunique()
    print(f"[{stage}] {len(predictions)} test trials, {n_people} test participants "
          f"(the report expects {EXPECTED_TEST}) -> {path.name}", flush=True)
    results, differences = d6x_score.score_stage(stage, d6x_score.load_predictions(path))
    results.to_csv(out_dir / f"d6x_{stage}_results.csv", index=False)
    differences.to_csv(out_dir / f"d6x_{stage}_differences.csv", index=False)
    if len(results):
        shown = results.assign(label=[d6x_score.label_of(t, stage, m) for t, m in zip(results["target"], results["model"])])
        print(shown[["target", "label", "metric", "value", "low", "high"]].round(4).to_string(index=False), flush=True)
    if len(differences):
        print(differences[["target", "comparison", "metric", "delta", "low", "high"]].round(4).to_string(index=False), flush=True)


# ---------------------------------------------------------------- the stages

def stage_ridge(table, eeg310, train_ids, test_ids):
    """E1 (ridge on the 310 numbers, the 5 EEG measures, the body, the fusions) and the t6 target of the 310 numbers."""
    import d6e1_models

    train_idx, test_idx = split_rows(table["participant_id"].to_numpy(), train_ids, test_ids)
    check_train("ridge", table, train_idx)
    with one_outer_split([d6e1_models], train_ids, test_ids):
        pred, _ = d6e1_models.cross_validate(table, eeg310, 1)
    xp = table[PHYSIO].to_numpy(dtype=float)
    preds, y_test, video_mean, rows = ridge_fold(table, eeg310, xp, train_idx, test_idx)
    # check: the same numbers by the two ways (E1 and ridge_fold are the same ridge)
    for mine, e1 in (("e_eeg", "e1"), ("e_both_2", "e1_both_2"), ("e_both_1", "e1_both_1"), ("physio", "physio")):
        gap = float(np.max(np.abs(preds["t2"][mine] - pred["t2"].loc[test_idx, e1].to_numpy())))
        print(f"[ridge] check t2: {mine} (ridge_fold) against {e1} (d6e1): largest gap {gap:.2e}: "
              f"{'OK' if gap < 1e-6 else 'DIFFERENT'}", flush=True)
    e1_models = ["ref_eeg", "physio", "ref_both_2", "e1", "e1_both_1", "e1_both_2", "video_mean"]
    out = from_cv(table, test_idx, pred, e1_models, ("t2",))
    out["y_t6"] = y_test["t6"]
    for model in ("e_eeg", "e_both_1", "e_both_2", "physio"):
        out[f"{model}_t6"] = preds["t6"][model]
    out["video_mean_t6"] = video_mean["t6"]
    return out, fold_table(table, train_idx, test_idx, rows)


def stage_hrv(features_path, hrv_path, train_ids, test_ids):
    """The body channels: GSR, respiration, heart rate (and the HRV blocks of part 5), ridge, target t2."""
    import d6h_models

    full, hrv, keep = d6h_models.load(features_path, hrv_path)
    table = full[keep].reset_index(drop=True)
    blocks = {name: block[keep] for name, block in d6h_models.numbers(full, hrv).items()}
    train_idx, test_idx = split_rows(table["participant_id"].to_numpy(), train_ids, test_ids)
    check_train("hrv", table, train_idx)
    with one_outer_split([d6h_models], train_ids, test_ids):
        pred, folds = d6h_models.cross_validate(table, blocks, 1)
    out = from_cv(table, test_idx, pred, d6h_models.MODELS, ("t2",))
    return out, fold_table(table, train_idx, test_idx, {"t2": folds[folds["target"] == "t2"].iloc[0].to_dict()})


def stage_rbf(table, eeg310, train_ids, test_ids, budget_s=None):
    """RBF kernel ridge (E2) on the 310 numbers, the body and their fusion; target t2."""
    import d6e2_models  # needs torch

    train_idx, test_idx = split_rows(table["participant_id"].to_numpy(), train_ids, test_ids)
    check_train("rbf", table, train_idx)
    with one_outer_split([d6e2_models], train_ids, test_ids):
        pred, folds = d6e2_models.cross_validate(table, eeg310, 1, budget_s)
    out = from_cv(table, test_idx, pred, d6e2_models.MODELS, ("t2",))
    return out, fold_table(table, train_idx, test_idx, {"t2": folds[folds["target"] == "t2"].iloc[0].to_dict()})


def stage_xgb(table, eeg310, train_ids, test_ids, budget_s=None):
    """XGBoost (E3, 96 settings, 5 inner folds) on the 310 numbers, the body and their fusion; target t2."""
    import d6e3_models  # needs xgboost

    train_idx, test_idx = split_rows(table["participant_id"].to_numpy(), train_ids, test_ids)
    check_train("xgb", table, train_idx)
    with one_outer_split([d6e3_models], train_ids, test_ids):
        pred, folds, _ = d6e3_models.cross_validate(table, eeg310, 1, "e3", budget_s)
    out = from_cv(table, test_idx, pred, d6e3_models.models_of("e3"), ("t2",))
    return out, fold_table(table, train_idx, test_idx, {"t2": folds[folds["target"] == "t2"].iloc[0].to_dict()})


def stage_lab(features_path, covariances_path, embeddings_path, trials_path, train_ids, test_ids):
    """The ten ridge models of d6t_models (5 EEG measures, Riemannian, LaBraM, body, fusions), targets t2 and t6."""
    import d6t_models

    table, a_block, covs, embeddings = d6t_models.load_all(features_path, covariances_path, embeddings_path, trials_path)
    xp = table[PHYSIO].to_numpy(dtype=float)
    train_idx, test_idx = split_rows(table["participant_id"].to_numpy(), train_ids, test_ids)
    check_train("lab", table, train_idx)
    preds, y_test, video_mean, rows = d6t_models.run_fold(table, a_block, xp, embeddings, covs, train_idx, test_idx)
    out = from_fold(table, test_idx, preds, y_test, video_mean, {"t2": d6t_models.SCORED["t2"], "t6": d6t_models.SCORED["t6"]})
    return out, fold_table(table, train_idx, test_idx, {a: rows[a] for a in ANALYSES})


# ---------------------------------------------------------------- the job

def clean(out_dir, files):
    """Removes the big files that the next job computes again, so that `habs get` (25 MB limit) can work."""
    out_dir = Path(out_dir)
    for path in files:
        if path is not None and Path(path).is_file():
            Path(path).unlink()
    for directory in (out_dir / "features", out_dir / "labram" / "embeddings"):
        if directory.is_dir():
            shutil.rmtree(directory)
    for path in out_dir.glob("*.npy"):
        path.unlink()
    for path in (out_dir / "labram").glob("*.npy") if (out_dir / "labram").is_dir() else []:
        path.unlink()
    size = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / 1e6
    print(f"Big files removed. out_dir now: {size:.1f} MB.", flush=True)


def run_stage(stage, job_started, time_left_s, out_dir, files, data_dir, train_ids, test_ids):
    """One stage of a job; raises on an error (run_in_job catches it)."""
    from d6e_common import load as load_310

    out_dir = Path(out_dir)
    features_path = out_dir / "d6_features.csv"
    left = time_left_s - (time.time() - job_started)
    if stage in MIN_LEFT_S and left < MIN_LEFT_S[stage]:
        print(f"[{stage}] NOT RUN: {left / 60:.0f} min left in the job, about {MIN_LEFT_S[stage] / 60:.0f} min needed.", flush=True)
        return
    began = time.time()
    print(f"\n=== Test stage {stage} ({left / 60:.0f} min left in the job) ===", flush=True)
    if stage == "ridge":
        table, eeg310 = load_310(features_path, files["eeg310"])
        predictions, folds = stage_ridge(table, eeg310, train_ids, test_ids)
    elif stage == "hrv":
        predictions, folds = stage_hrv(features_path, files["hrv"], train_ids, test_ids)
    elif stage in ("rbf", "xgb"):
        table, eeg310 = load_310(features_path, files["eeg310"])
        budget = left - 3 * 60
        run = stage_rbf if stage == "rbf" else stage_xgb
        predictions, folds = run(table, eeg310, train_ids, test_ids, budget)
    elif stage == "lab":
        import d6t_models

        embedding_dir = out_dir / "labram"
        participants = pd.read_csv(features_path, usecols=["participant_id"])["participant_id"].unique()
        budget = max(min(left - 20 * 60, 20 * 60), 60)
        print(f"[lab] LaBraM embeddings of the {len(participants)} participants of the table "
              f"({budget / 60:.0f} min for the embeddings)", flush=True)
        d6t_models.embeddings_for(Path(data_dir), embedding_dir, participants, budget)
        progress = pd.read_csv(embedding_dir / "progress.csv")
        incomplete = progress[progress["status"].str.startswith(("ERROR", "NOT STARTED"))]
        if len(incomplete):
            raise RuntimeError(f"{len(incomplete)} participant(s) without embeddings: {list(incomplete['participant_id'])[:10]}.")
        predictions, folds = stage_lab(features_path, files["covariances"], embedding_dir / "labram_embeddings.npy",
                                       embedding_dir / "labram_trials.csv", train_ids, test_ids)
    else:
        raise ValueError(f"Unknown stage {stage!r}.")
    save_stage(stage, predictions, folds, out_dir)
    print(f"[{stage}] done in {time.time() - began:.0f} s", flush=True)


def run_in_job(job, data_dir, out_dir, files, time_left_s, clean_out=True):
    """process.py, JOB = "test190_*", after d6_features.csv and the other files are written. Never raises.

    files: {"eeg310": path or None, "hrv": path or None, "covariances": path or None}. A stage that fails does not stop
    the next one; a message says which one failed.
    """
    started = time.time()
    out_dir = Path(out_dir)
    train_ids, test_ids = group_ids()
    print(f"\n=== TEST ON THE PARTICIPANTS OUTSIDE DISCOVERY ({job}) ===\n"
          f"Rule fixed before the run (see the top of d6x_test190.py): train on the discovery participants, predict the "
          f"others once, change nothing after the scores.", flush=True)
    for stage in STAGES_OF_JOB[job]:
        try:
            run_stage(stage, started, time_left_s, out_dir, files, data_dir, train_ids, test_ids)
        except (Exception, SystemExit):  # SystemExit: the load() functions stop themselves if the files do not go together
            traceback.print_exc()
            print(f"[{stage}] FAILED. The other stages go on. The features are kept.", flush=True)
    if clean_out:
        clean(out_dir, files.values())
    print(f"Test job {job} finished in {time.time() - started:.0f} s.", flush=True)


def main():
    sys.exit("Run the test jobs with process.py (JOB = 'test190_eeg310' or 'test190_lab'), "
             "then d6x_combine.py on the PC. See the top of this file.")


if __name__ == "__main__":
    main()
