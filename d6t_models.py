"""D6 part 3: experiment B, task T8 and task T6 again, on DISCOVERY, with the target t2. EXPLORATORY.

Plan of 28 Nov 2026, part 3. The earlier results of B (d6c_models.py), T8 (d6l_models.py) and T6 (d6r_models.py) are on
ALL participants (17 114 trials, 259 participants) and on the target t1 only. Here: the 80 discovery participants
(about 4 900 trials), and the two targets of d6e_common.py (t1 and t2; t2 is the main one) for B and T8. T6 uses t2 only.

Decisions of the user (28 Nov 2026), written before any result:
- ONE job for the three analyses (process.py, JOB = "t_models"); B and T8 on t1 and t2; T6 on t2 only.
- No p-value and no Holm correction: intervals only (95 % bootstrap over participants). Status: EXPLORATORY.
- T6: the 10 models are kept (physio, a_*, b_*, l_*).

The ten models (all fitted on the SAME trials and the SAME folds; ridge, penalty grid, inner GroupKFold and outer
GroupKFold of d6c_models.py, used as they are):
    a_eeg, a_both_1, a_both_2   the 5 EEG band-power features, alone / fused with the body with one shared penalty /
                                 with one penalty per block
    physio                       the 5 body numbers (ECG, GSR, respiration)
    b_eeg, b_both_1, b_both_2   the 1953 tangent-space numbers of the 62x62 EEG covariance (experiment B)
    l_eeg, l_both_1, l_both_2   the 200 numbers of the frozen LaBraM embedding (task T8; z-scored within participant)
    video_mean                   control, no signal (t1 and t2 only)

Three analyses, in the same loop over the outer folds:
    t1   arousal_z (z-score of the person over all his ratings: LEAK, kept to compare with the earlier jobs)
    t2   the raw rating, minus the mean and divided by the standard deviation of the TRAINING ratings (main target)
    t6   t2 minus video_mean, the mean t2 of the same video over OTHER participants. No rating of a person is in his own
         target: for the test rows, video_mean uses the training participants of the outer fold only; for the training
         rows, video_mean leaves the participant out (d6r_models.video_mean_lopo); the same rule inside each inner fold.
         Rule written before the results (same as d6r_models.py): R2 on the residual with an interval above 0 means that
         the signals also carry how THIS person reacts to the video; otherwise there is no clear sign beyond the video.

What is shared, so that the job is fast and the three analyses cannot drift apart:
- ONE trial table: labelled trials in a file, with both targets, a covariance matrix and an embedding. Earlier jobs
  used slightly different tables for B and T8; here B, T8 and T6 use the same rows and the same folds.
- The tangent space is fitted once per (outer or inner) training set, then used for the three analyses.
- The part of the ridge that does not depend on y (standardisation, eigen decomposition) is computed once per training
  set and used for the three analyses (SharedRidge). Its numbers are the same as d6c_models.TwoBlockRidge (tests/test_d6t_models.py).

Time guard: after each finished outer fold, if the next one could run past the end of the time given to the models, the
job stops and SAVES the finished folds (PARTIAL in the log and in the result files).

Outputs in out_dir:
    d6t_results.csv       R2, interval, MAE, RMSE per model and analysis (t6: R2 on the residual and the reading of the rule)
    d6t_comparisons.csv   differences of R2 with their interval (descriptive)
    d6t_folds.csv         one row per fold and analysis: the penalties chosen
    d6t_predictions.csv   trial keys, fold, and the out-of-fold predictions of every model on every analysis (suffix _t1, _t2, _t6)

Checks (printed): with the same trials as E1 on discovery (4 923 trials), a_eeg, physio, a_both_2 and video_mean must give
the numbers of E1_FALSE.txt (ref_eeg, physio, ref_both_2, video_mean). If the number of trials is different (a trial
without covariance or without embedding is dropped here), small differences are normal; say so in the report.

Limits: the numbers of the test participants are in the statistics of their own person (no rating); t1 uses all the ratings
of a participant; the models are linear; many models on the same participants, so a small difference (less than 0.005)
cannot be told from noise; the embedding is the mean of the 621 LaBraM tokens; the covariances are "oas" shrunk, window 0-10 s.

Run on a computer, from the repository root, with the files of the job (see process.py):

    python d6t_models.py --features out/d6_features.csv --covariances out/d6b_covariances.npy \\
        --embeddings out/labram/labram_embeddings.npy --trials out/labram/labram_trials.csv --out-dir out
"""

import argparse
import copy
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from d6_02_models import EEG, PHYSIO, interval
from d6c_models import INNER_FOLDS, MIN_PARTICIPANTS, PENALTIES, TwoBlockRidge, choose, penalty_columns, tangent
from d6e_common import RAW_RATING, TARGET_1, difference, fold_targets, score, video_mean_prediction
from d6l_models import zscore_by_participant
from d6r_models import join_embeddings, reading, video_mean_lopo
from trials import KEY

ANALYSES = ("t1", "t2", "t6")
ANALYSIS_LABELS = {"t1": "t1: arousal_z (z-score of the person, leak)",
                   "t2": "t2: rating, z-scored with training statistics (main target)",
                   "t6": "t6: t2 minus video_mean (residual)"}
MODELS = ["a_eeg", "physio", "a_both_1", "a_both_2", "b_eeg", "b_both_1", "b_both_2", "l_eeg", "l_both_1", "l_both_2"]
SCORED = {"t1": MODELS + ["video_mean"], "t2": MODELS + ["video_mean"], "t6": MODELS}
# (model, reference); descriptive. t1 and t2:
COMPARISONS = [
    ("a_both_2", "physio"), ("b_both_2", "physio"), ("l_both_2", "physio"),  # does the EEG add to the body?
    ("a_both_2", "a_eeg"), ("b_both_2", "b_eeg"), ("l_both_2", "l_eeg"),  # does the body add to the EEG?
    ("b_both_2", "b_both_1"), ("l_both_2", "l_both_1"),  # one penalty per block against one shared penalty
    ("b_eeg", "a_eeg"), ("l_eeg", "a_eeg"),  # a richer EEG representation, alone
    ("b_both_2", "a_both_2"), ("l_both_2", "a_both_2"), ("l_both_2", "b_both_2"),  # and in the fusion
]
COMPARISONS_T6 = [("a_both_2", "physio"), ("b_both_2", "physio"), ("l_both_2", "physio"), ("b_eeg", "a_eeg"), ("l_eeg", "a_eeg")]
# E1 on discovery (69 participants, 4 923 trials), normalisation per person, R2 out of fold [E1_FALSE.txt]
E1_DISCOVERY = {
    ("t1", "a_eeg"): 0.0008, ("t1", "physio"): 0.0223, ("t1", "a_both_2"): 0.0233, ("t1", "video_mean"): 0.2802,
    ("t2", "a_eeg"): 0.0005, ("t2", "physio"): 0.0185, ("t2", "a_both_2"): 0.0190, ("t2", "video_mean"): 0.2414,
}
E1_TRIALS = 4923
CHECK_TOLERANCE = 0.0001  # the numbers of E1_FALSE.txt have 4 decimals
RESERVE_S = 180  # kept after the last fold for the bootstrap and the files
FITS = {  # (model name, mode of TwoBlockRidge, key of d6c_models.choose) of each block
    "a": [("a_eeg", "eeg", "eeg"), ("a_both_1", "both", "both_1"), ("a_both_2", "both", "both_2"), ("physio", "physio", "physio")],
    "b": [("b_eeg", "eeg", "eeg"), ("b_both_1", "both", "both_1"), ("b_both_2", "both", "both_2")],
    "l": [("l_eeg", "eeg", "eeg"), ("l_both_1", "both", "both_1"), ("l_both_2", "both", "both_2")],
}


# ---------------------------------------------------------------- ridge: the part that does not depend on y

class SharedRidge:
    """TwoBlockRidge for several targets on the same training rows: the work that does not use y is done once.

    The standardisation (Prep), the eigen decomposition of XE'XE and the products with the physiology block depend on
    the training rows only. Only y_mean, u and bp depend on y. target(y) returns a TwoBlockRidge with these three
    values of y: its numbers are those of TwoBlockRidge(xe, xp, y) (tests/test_d6t_models.py).
    """

    def __init__(self, xe, xp):
        self.base = TwoBlockRidge(xe, xp, np.zeros(len(xe)))
        self.ze = self.base.prep_e(xe)
        self.zp = self.base.prep_p(xp)

    def target(self, y):
        y = np.asarray(y, dtype=float)
        ridge = copy.copy(self.base)  # shares the big arrays (v, w, gpp, ...), which are never changed
        ridge.y_mean = float(np.mean(y))
        yc = y - ridge.y_mean
        ridge.u = self.base.v.T @ (self.ze.T @ yc)
        ridge.bp = self.zp.T @ yc
        return ridge


# ---------------------------------------------------------------- the targets of one fold

def residual_pair(y_fit, y_val, groups_fit, videos_fit, videos_val):
    """(residual of the fit rows, residual of the validation rows, video_mean of the validation rows).

    Fit rows: video_mean without the participant himself. Validation rows: video_mean of the fit rows only.
    """
    vm_fit = video_mean_lopo(groups_fit, videos_fit, y_fit)
    vm_val, _ = video_mean_prediction(videos_fit, y_fit, videos_val)
    return y_fit - vm_fit, y_val - vm_val, vm_val


def inner_targets(t1_train, t2_train, groups_train, videos_train, splits):
    """For each inner split: {analysis: (y of the fit rows, y of the validation rows)}."""
    out = []
    for fit_idx, val_idx in splits:
        r_fit, r_val, _ = residual_pair(t2_train[fit_idx], t2_train[val_idx], groups_train[fit_idx],
                                        videos_train[fit_idx], videos_train[val_idx])
        out.append({"t1": (t1_train[fit_idx], t1_train[val_idx]), "t2": (t2_train[fit_idx], t2_train[val_idx]),
                    "t6": (r_fit, r_val)})
    return out


# ---------------------------------------------------------------- one outer fold

def block_inputs(prefix, train_idx, test_idx, inner_splits, a_block, embeddings, covs, groups):
    """(xe_train, xe_test, inner) of one block; inner yields (xe_fit, xe_val) for each inner split, one at a time.

    The tangent space of experiment B is fitted on the outer training matrices for the outer fold, and on the inner
    training matrices only inside each inner fold (d6c_models.INNER_TANGENT_REFIT = True).
    """
    g_train, g_test = groups[train_idx], groups[test_idx]
    if prefix == "b":
        covs_train = covs[train_idx]
        xe_train, xe_test = tangent(covs_train, [covs_train, covs[test_idx]], [g_train, g_test])

        def inner():
            for fit_idx, val_idx in inner_splits:
                yield tangent(covs_train[fit_idx], [covs_train[fit_idx], covs_train[val_idx]], [g_train[fit_idx], g_train[val_idx]])
        return xe_train, xe_test, inner
    x = a_block if prefix == "a" else embeddings
    xe_train, xe_test = x[train_idx], x[test_idx]

    def inner():
        for fit_idx, val_idx in inner_splits:
            yield xe_train[fit_idx], xe_train[val_idx]
    return xe_train, xe_test, inner


def run_fold(table, a_block, xp, embeddings, covs, train_idx, test_idx):
    """Predictions of the ten models on the test rows, for the three analyses.

    Returns (predictions {analysis: {model: array}}, y of the test rows {analysis: array}, video_mean of the test rows
    {analysis: array}, penalty rows {analysis: dict}).
    """
    groups = table["participant_id"].to_numpy()
    videos = table["video"].to_numpy()
    targets, (t2_mean, t2_std) = fold_targets(table, train_idx, test_idx)
    t1_train, t1_test = targets["t1"]
    t2_train, t2_test = targets["t2"]
    g_train, v_train, v_test = groups[train_idx], videos[train_idx], videos[test_idx]
    r_train, r_test, vm_test_t6 = residual_pair(t2_train, t2_test, g_train, v_train, v_test)
    y_train = {"t1": t1_train, "t2": t2_train, "t6": r_train}
    y_test = {"t1": t1_test, "t2": t2_test, "t6": r_test}
    xp_train, xp_test = xp[train_idx], xp[test_idx]
    inner_splits = list(GroupKFold(n_splits=INNER_FOLDS).split(xp_train, groups=g_train))
    for fit_idx, val_idx in inner_splits:
        assert set(g_train[fit_idx]).isdisjoint(g_train[val_idx])  # no participant in both parts of an inner fold
    inner_y = inner_targets(t1_train, t2_train, g_train, v_train, inner_splits)

    preds = {a: {} for a in ANALYSES}
    rows = {a: {"t2_train_mean": t2_mean if a != "t1" else np.nan, "t2_train_std": t2_std if a != "t1" else np.nan}
            for a in ANALYSES}
    for prefix in ("a", "b", "l"):
        xe_train, xe_test, inner = block_inputs(prefix, train_idx, test_idx, inner_splits, a_block, embeddings, covs, groups)
        total = {a: None for a in ANALYSES}
        for (fit_idx, val_idx), (xe_fit, xe_val), ys in zip(inner_splits, inner(), inner_y):
            shared = SharedRidge(xe_fit, xp_train[fit_idx])
            for a in ANALYSES:
                y_fit, y_val = ys[a]
                grids = shared.target(y_fit).sse_grids(xe_val, xp_train[val_idx], y_val)
                total[a] = grids if total[a] is None else {k: total[a][k] + grids[k] for k in grids}
        shared = SharedRidge(xe_train, xp_train)
        for a in ANALYSES:
            chosen = choose(total[a])
            ridge = shared.target(y_train[a])
            for name, mode, key in FITS[prefix]:
                lam_e, lam_p = chosen[key]
                preds[a][name] = ridge.predict(xe_test, xp_test, mode, lam_e, lam_p)
                rows[a].update(penalty_columns(name, lam_e, lam_p))
    video_mean = {}
    for a in ("t1", "t2"):
        video_mean[a], rows[a]["video_known_share"] = video_mean_prediction(v_train, y_train[a], v_test)
        preds[a]["video_mean"] = video_mean[a]
    video_mean["t6"] = vm_test_t6  # what the residual removes (not a model of t6)
    rows["t6"]["video_known_share"] = rows["t2"]["video_known_share"]
    return preds, y_test, video_mean, rows


def cross_validate(table, a_block, xp, embeddings, covs, n_folds, deadline=None):
    """Out-of-fold predictions of every model on every analysis.

    Returns ({analysis: predictions}, one row per fold and analysis, number of finished folds, rows finished).
    predictions has the columns participant_id, y, video_mean and one column per model; a row of a fold that
    did not finish is NaN. deadline: time.time() value after which no new fold is started (see RESERVE_S).
    """
    groups = table["participant_id"].to_numpy()
    n = len(table)
    columns = {a: ["y", "video_mean"] + SCORED[a] for a in ANALYSES}
    pred = {a: pd.DataFrame({"participant_id": groups, **{c: np.nan for c in dict.fromkeys(columns[a])}}) for a in ANALYSES}
    finished = np.zeros(n, dtype=bool)
    fold_of = np.full(n, -1)
    rows, done, spent = [], 0, 0.0
    for fold, (train_idx, test_idx) in enumerate(GroupKFold(n_splits=n_folds).split(table, groups=groups)):
        if deadline is not None and done and time.time() + spent / done + RESERVE_S > deadline:
            print(f"PARTIAL: fold {fold + 1}/{n_folds} not started, the time would run out. The {done} finished folds are kept.", flush=True)
            break
        began = time.time()
        assert set(groups[train_idx]).isdisjoint(groups[test_idx])  # no participant in both
        preds, y_test, video_mean, fold_rows = run_fold(table, a_block, xp, embeddings, covs, train_idx, test_idx)
        for a in ANALYSES:
            pred[a].loc[test_idx, "y"] = y_test[a]
            pred[a].loc[test_idx, "video_mean"] = video_mean[a]
            for name, values in preds[a].items():
                pred[a].loc[test_idx, name] = values
            rows.append({"fold": fold, "analysis": a, "test_participants": ",".join(sorted(set(groups[test_idx]))),
                         "n_train": len(train_idx), "n_test": len(test_idx), **fold_rows[a]})
        finished[test_idx] = True
        fold_of[test_idx] = fold
        done += 1
        seconds = time.time() - began
        spent += seconds
        for r in rows[-len(ANALYSES):]:
            r["seconds"] = round(seconds, 1)
        print(f"  fold {fold + 1}/{n_folds} done in {seconds:.0f} s (job time left for the models: "
              f"{'no limit' if deadline is None else f'{(deadline - time.time()) / 60:.0f} min'})", flush=True)
    return pred, pd.DataFrame(rows), done, finished, fold_of


# ---------------------------------------------------------------- scores and report

def report(results, draws, fold_table, comparisons):
    for a in ANALYSES:
        print(f"\n=== {ANALYSIS_LABELS[a]} ===")
        rows = fold_table[fold_table["analysis"] == a]
        lam_columns = [c for c in rows.columns if c.startswith("lam_")]
        values = rows[lam_columns].to_numpy(dtype=float)
        edge = np.isin(values, [PENALTIES.min(), PENALTIES.max()]) & np.isfinite(values)
        if edge.any():
            where = sorted({lam_columns[j] for _, j in zip(*np.nonzero(edge))})
            print(f"Note: a penalty is at the edge of the grid ({PENALTIES.min():g} or {PENALTIES.max():g}): {where}")
        print("Out-of-fold results (R2 interval: 95 % bootstrap over participants). EXPLORATORY:")
        print(results[a].round(4).to_string())
        for model, reference, low, high, delta in comparisons[a]:
            print(f"{model} - {reference}: {delta:+.4f}, 95 % interval [{low:+.4f}, {high:+.4f}]")


def report_checks(results, n_trials, partial):
    print(f"\n=== Checks against E1 on discovery (E1_FALSE.txt): {n_trials} trials here, {E1_TRIALS} in E1 ===")
    for (a, model), expected in E1_DISCOVERY.items():
        value = results[a].loc[model, "R2"]
        status = "OK" if abs(value - expected) <= CHECK_TOLERANCE else "DIFFERENT"
        print(f"{a} {model}: {value:.4f}, E1 {expected:.4f}: {status}")
    if n_trials != E1_TRIALS or partial:
        print("The trials are not those of E1 (or the job is PARTIAL): the DIFFERENT lines mean nothing if the data are not "
              "discovery, and are small if only a few trials differ.")


def load_all(features_path, covariances_path, embeddings_path, trials_path):
    """(table, a_block, covs, embeddings): labelled trials in a file with both targets, a covariance matrix and an embedding."""
    from d6b_02_models import load as load_covariances

    table, covs = load_covariances(features_path, covariances_path)  # in a file, arousal_z known, a covariance matrix
    missing = [c for c in [RAW_RATING, "video", *EEG, *PHYSIO] if c not in table.columns]
    if missing:
        raise ValueError(f"Columns not found in {features_path}: {missing}.")
    has_rating = table[RAW_RATING].notna().to_numpy()
    print(f"{int((~has_rating).sum())} of {len(table)} trials without the raw rating (dropped).", flush=True)
    table, covs = table[has_rating].reset_index(drop=True), covs[has_rating]
    has, embeddings = join_embeddings(table, np.load(embeddings_path), pd.read_csv(trials_path))
    print(f"{int((~has).sum())} of {len(table)} trials without an embedding (dropped).", flush=True)
    table, covs = table[has].reset_index(drop=True), covs[has]
    embeddings = zscore_by_participant(embeddings, table["participant_id"].to_numpy())  # as in T8
    return table, table[EEG].to_numpy(dtype=float), covs, embeddings


def run(features_path, covariances_path, embeddings_path, trials_path, out_dir, folds=5, n_boot=2000, seed=0, deadline=None):
    """Fit and score the ten models on the three analyses, print the report, save the four result files."""
    began = time.time()
    table, a_block, covs, embeddings = load_all(features_path, covariances_path, embeddings_path, trials_path)
    n_people = table["participant_id"].nunique()
    if n_people < max(folds, MIN_PARTICIPANTS):
        raise ValueError(f"Only {n_people} participants for {folds} outer and {INNER_FOLDS} inner folds: too few.")
    print(f"{len(table)} trials, {n_people} participants, {folds} outer x {INNER_FOLDS} inner folds, "
          f"{len(PENALTIES)} penalties per block ({PENALTIES.min():g} to {PENALTIES.max():g}), {len(MODELS)} models, "
          f"3 analyses. (Experiments B, T8 and T6 of 23-24 Nov: 17114 trials, 259 participants, t1 only.)", flush=True)
    xp = table[PHYSIO].to_numpy(dtype=float)

    pred, fold_table, done, finished, fold_of = cross_validate(table, a_block, xp, embeddings, covs, folds, deadline)
    partial = done < folds
    if not done:
        raise ValueError("No fold finished: nothing to score.")
    status = "COMPLETE" if not partial else f"PARTIAL ({done} of {folds} folds)"
    print(f"\nStatus: {status}", flush=True)

    results, draws, comparisons, rows_out = {}, {}, {}, []
    for a in ANALYSES:
        scored = pred[a][finished].reset_index(drop=True)
        results[a], draws[a] = score(scored, SCORED[a], n_boot, seed)
        if a == "t6":
            results[a]["reading"] = [reading(low) for low in results[a]["R2_low"]]
        pairs = COMPARISONS_T6 if a == "t6" else COMPARISONS
        comparisons[a] = []
        for model, reference in pairs:
            d = difference(results[a], draws[a], model, reference)
            comparisons[a].append((model, reference, d["low"], d["high"], d["delta_R2"]))
            rows_out.append({"analysis": a, "model": model, "reference": reference, "delta_R2": d["delta_R2"],
                             "low": d["low"], "high": d["high"], "status": "EXPLORATORY, descriptive"})
    report(results, draws, fold_table, comparisons)
    report_checks(results, len(table), partial)
    if n_people < 20:
        print(f"Warning: {n_people} participants only. Use this to test the pipeline, not to conclude.")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat([results[a].reset_index().assign(analysis=a, job_status=status) for a in ANALYSES],
              ignore_index=True).to_csv(out_dir / "d6t_results.csv", index=False)
    pd.DataFrame(rows_out).assign(job_status=status).to_csv(out_dir / "d6t_comparisons.csv", index=False)
    fold_table.to_csv(out_dir / "d6t_folds.csv", index=False)
    columns = [table[KEY], pd.Series(fold_of, name="fold")]
    for a in ANALYSES:
        columns.append(pred[a].drop(columns="participant_id").add_suffix(f"_{a}"))
    pd.concat(columns, axis=1).to_csv(out_dir / "d6t_predictions.csv", index=False)
    print(f"\nSaved d6t_results.csv, d6t_comparisons.csv, d6t_folds.csv, d6t_predictions.csv in {out_dir} "
          f"({time.time() - began:.0f} s)", flush=True)


# ---------------------------------------------------------------- the job

def embeddings_for(data_dir, embedding_dir, participants, time_budget_s):
    """d6_labram_embeddings.run, but only for `participants` (the embedding code takes every participant of data_dir).

    choose_participants of that module is replaced for the duration of the call, and put back after.
    """
    import d6_labram_embeddings as module

    wanted = set(participants)
    original = module.choose_participants

    def only_wanted(trials, present, first=0, limit=None):
        return [p for p in original(trials, present, first, limit) if p in wanted]

    module.choose_participants = only_wanted
    try:
        module.run(data_dir, embedding_dir, 0, None, time_budget_s)
    finally:
        module.choose_participants = original


def clean(out_dir, covariances_file):
    """Remove the big files that the next job computes again, so that `habs get` (25 MB limit) can work."""
    out_dir = Path(out_dir)
    for path in [covariances_file, out_dir / "labram" / "labram_embeddings.npy"]:
        if path is not None and Path(path).is_file():
            Path(path).unlink()
    for directory in [out_dir / "features", out_dir / "labram" / "embeddings"]:
        if directory.is_dir():
            shutil.rmtree(directory)
    size = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / 1e6
    print(f"Big files removed (covariances, embeddings, per-participant features). out_dir now: {size:.1f} MB.", flush=True)


def run_in_job(data_dir, out_dir, covariances_file, time_left_s, clean_out=True):
    """process.py, JOB = "t_models", after d6_features.csv and the covariances are written: embeddings, then the models. Never raises."""
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    embedding_dir = out_dir / "labram"
    if covariances_file is None:
        print("Part 3 not run: no covariance matrices (see the messages above). The features are kept.", flush=True)
        return
    try:
        features_path = out_dir / "d6_features.csv"
        participants = pd.read_csv(features_path, usecols=["participant_id"])["participant_id"].unique()
        budget = max(min(time_left_s - 20 * 60, 20 * 60), 60)
        print(f"\n=== LaBraM embeddings of the {len(participants)} participants of the table "
              f"({time_left_s / 60:.0f} min left in the job, {budget / 60:.0f} min for the embeddings) ===", flush=True)
        started = time.time()
        embeddings_for(data_dir, embedding_dir, participants, budget)
        progress = pd.read_csv(embedding_dir / "progress.csv")
        incomplete = progress[progress["status"].str.startswith(("ERROR", "NOT STARTED"))]
        if len(incomplete):
            print(f"Models not run: {len(incomplete)} participant(s) without embeddings: "
                  f"{list(incomplete['participant_id'])[:10]}. The features and the embeddings are kept.", flush=True)
            return
        deadline = time.time() + (time_left_s - (time.time() - started))
        print("\n=== Part 3: B, T8 and T6 on discovery, targets t1 and t2 ===", flush=True)
        run(features_path, covariances_file, embedding_dir / "labram_embeddings.npy", embedding_dir / "labram_trials.csv",
            out_dir, deadline=deadline)
        if clean_out:
            clean(out_dir, covariances_file)
    except (Exception, SystemExit):  # SystemExit: d6b_02_models.load stops itself if the files do not go together
        traceback.print_exc()
        print("Part 3 failed. The features, the covariances and the embeddings are kept.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, default=Path("out") / "d6_features.csv")
    parser.add_argument("--covariances", type=Path, default=Path("out") / "d6b_covariances.npy")
    parser.add_argument("--embeddings", type=Path, default=Path("out") / "labram" / "labram_embeddings.npy")
    parser.add_argument("--trials", type=Path, default=Path("out") / "labram" / "labram_trials.csv")
    parser.add_argument("--out-dir", type=Path, default=Path("out"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        run(args.features, args.covariances, args.embeddings, args.trials, args.out_dir, args.folds, args.n_boot, args.seed)
    except ValueError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
