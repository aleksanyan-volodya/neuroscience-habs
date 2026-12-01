"""D6 experiment E3: XGBoost on the 310 EEG numbers, on physiology, and on both.

Question of E1-E3: is the low R2 of the EEG due to its representation (5 features) or to the
model (ridge)? E1 changed the representation and kept ridge. E2 kept the 310 numbers and used a
kernel model. E3 keeps the 310 numbers and uses gradient-boosted trees (XGBoost, on the GPU).

Three jobs (process.py, JOB = "e3_models", "e3a_models" or "e3b_models"). Every job fits
both targets (t1 and t2, see d6e_common.py) and writes its own files (prefix d6e3, d6e3a or d6e3b):
    job e3:  all the blocks of e3a and e3b in ONE job (added 26 Nov 2026, for the rerun on the discovery group):
             xgb_eeg, xgb_physio, xgb_both, the three ridge controls, video_mean. The three differences
             xgb_X - ridge_X are in this job. xgb_both - xgb_physio and xgb_both - xgb_eeg are NOT computed here
             either (the R2 are subtracted by hand and have NO interval: write it in the report).
    job e3a: xgb_eeg     the 310 numbers + XGBoost
             xgb_physio  the 5 physiology features + XGBoost
             ridge_eeg, ridge_physio   the ridge controls of E1 and E2, fitted again in this job
    job e3b: xgb_both    the 310 numbers + the 5 physiology features (315 columns, concatenated) + XGBoost
             ridge_both  the ridge control (one penalty per block), fitted again in this job
    both:    video_mean  control, no signal: mean target of the same video in the training trials
The ridge models are fitted again (a few seconds) so that every difference is a paired difference
on the same folds, with the same bootstrap draws. The differences between the two jobs
(xgb_both - xgb_physio, xgb_both - xgb_eeg) are NOT computed: the two jobs do not see each other and no
script compares them (decided 24 Nov 2026). The R2 of the two logs are subtracted by hand, and these two
differences have NO interval: write it in the report. The folds and the targets are the same in both jobs
(tests/test_d6e3_models.py).

The XGBoost model (one model per block and per target, trained on the trials of the training
participants only):
- Columns are not standardised (trees do not need it). A NaN is given to XGBoost as it is: it learns
  the direction to send missing values. This differs from ridge and RBF (NaN -> training median).
- Search: GRID has 96 combinations (3 x 2 x 2 x 2 x 2 x 2). N_COMBOS = 96: the full grid since 1 Dec 2026
  (before: 20 drawn once with COMBO_SEED). The same combinations in every fold, block and target.
- Number of trees: at most N_ESTIMATORS_MAX with early stopping. Every fit holds back a share of its own
  participants (ES_SHARE), chosen by participant, as the early-stopping set; the trials of this set are
  never in the training trials of that fit, and never in the validation trials of the inner fold.
- Inner choice: GroupKFold with XGB_INNER_FOLDS folds (5, as E1 and E2, since 1 Dec 2026;
  before: 3) over the training participants; the combination with the smallest summed squared error is kept,
  per block and per target.
- Final model of an outer fold: the chosen combination, trained on ALL training trials with no early-stopping
  set, with n_estimators = the median over the inner folds of the number of trees kept by early stopping.
- Nothing is adjusted on the test fold. R2 on all out-of-fold predictions together; 95 % interval:
  bootstrap over participants (2 000 draws, seed 0), as in E1 and E2.

Costs: per outer fold and per block, 96 combinations x 5 inner folds x 2 targets = 960 fits, plus 2 final
fits. Measured on discovery (job of 30 Nov, 20 combinations x 3 inner folds, 3 blocks): about 197 s for E3;
the full grid with 5 inner folds is about 8 times more [Estimate: about 26 min]. The job stops by itself after a finished fold if the next fold
could pass the budget, and SAVES the finished folds (unlike E2). The files then say "PARTIAL".

Descriptive only: R2 with its interval, and the differences below with their interval. No p-value,
no Holm (decided 24 Nov 2026). Status: EXPLORATORY. The differences in one job:
    job e3:  xgb_eeg - ridge_eeg, xgb_physio - ridge_physio, xgb_both - ridge_both
    job e3a: xgb_eeg - ridge_eeg, xgb_physio - ridge_physio
    job e3b: xgb_both - ridge_both

Limits (see d6e_features.py and d6e_common.py): the 310 numbers are z-scored within each participant over
all his trials, those of the test fold included (no rating used); t1 uses the mean and standard deviation
of all ratings of a participant; one person can have several participant ids. The search covers the full grid
(96 combinations), with no tuning of the number of columns or of the objective).

Run from the repository root, after d6_01_features.py and d6e_features.py:

    python d6e3_models.py --job e3 --features out/d6_features.csv --eeg310 out/d6e_eeg310.npy --out-dir out
"""

import argparse
import itertools
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from d6_02_models import PHYSIO
from d6c_models import MIN_PARTICIPANTS, TwoBlockRidge, choose, inner_search, penalty_columns
from d6e1_models import clean
from d6e_common import TARGET_KEYS, TARGET_LABELS, difference, fold_targets, load, score, video_mean_prediction

# --- Decided by Ilyass (E3) ---
GRID = {
    "max_depth": [3, 5, 7],
    "learning_rate": [0.03, 0.1],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0],
    "min_child_weight": [1, 5],
    "reg_lambda": [1, 10],
}
N_COMBOS = 96  # full grid (1 Dec 2026; before: 20 drawn with COMBO_SEED)
XGB_INNER_FOLDS = 5  # same as E1 and E2 (d6c_models.INNER_FOLDS); before 1 Dec 2026: 3
N_ESTIMATORS_MAX = 1000

# --- Proposed by Claude, NOT yet decided by Ilyass: to confirm ---
EARLY_STOPPING_ROUNDS = 50  # stop when the early-stopping error has not improved for this many trees
ES_SHARE = 0.2  # share of the participants of a fit held back as its early-stopping set
COMBO_SEED = 0  # the 20 combinations are drawn once with this seed (same in every fold, block and target)
ES_SEED = 0  # the choice of the early-stopping participants
XGB_SEED = 0  # random_state of XGBoost (subsample, colsample)

COMBOS_ALL = [dict(zip(GRID, values)) for values in itertools.product(*GRID.values())]  # 96
COMBOS = [COMBOS_ALL[i] for i in sorted(np.random.default_rng(COMBO_SEED).choice(len(COMBOS_ALL), N_COMBOS, replace=False))]

JOBS = {
    "e3": {"modes": ("eeg", "physio", "both"),
           "comparisons": [("xgb_eeg", "ridge_eeg"), ("xgb_physio", "ridge_physio"), ("xgb_both", "ridge_both")]},
    "e3a": {"modes": ("eeg", "physio"), "comparisons": [("xgb_eeg", "ridge_eeg"), ("xgb_physio", "ridge_physio")]},
    "e3b": {"modes": ("both",), "comparisons": [("xgb_both", "ridge_both")]},
}


def models_of(job):
    """Model names of a job: the ridge controls, the XGBoost models and video_mean."""
    modes = JOBS[job]["modes"]
    return [f"ridge_{m}" for m in modes] + [f"xgb_{m}" for m in modes] + ["video_mean"]


def cuda_available():
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def default_device():
    return "cuda" if cuda_available() else "cpu"


def block_matrix(mode, eeg310, xp):
    """Columns of one block: the 310 EEG numbers, the 5 physiology features, or the 315 together."""
    if mode == "eeg":
        return eeg310
    if mode == "physio":
        return xp
    return np.hstack([eeg310, xp])


def make_model(params, device, n_estimators, early_stopping_rounds=None):
    from xgboost import XGBRegressor  # in requirements.txt, not in the first image

    return XGBRegressor(n_estimators=n_estimators, early_stopping_rounds=early_stopping_rounds, device=device,
                        tree_method="hist", random_state=XGB_SEED, **params)


def participant_split(groups):
    """Indices (fit, early-stopping) of a training part: ES_SHARE of its participants, never split."""
    ids = np.unique(groups)
    if len(ids) < 2:
        raise ValueError("At least 2 participants are needed to hold back an early-stopping set.")
    n_stop = min(max(1, int(round(ES_SHARE * len(ids)))), len(ids) - 1)
    stop_ids = np.random.default_rng(ES_SEED).choice(ids, n_stop, replace=False)
    is_stop = np.isin(groups, stop_ids)
    return np.flatnonzero(~is_stop), np.flatnonzero(is_stop)


def fit_early_stop(x_fit, y_fit, x_stop, y_stop, params, device):
    """Fit with early stopping on a held-back set. Returns (model, number of trees kept)."""
    model = make_model(params, device, N_ESTIMATORS_MAX, EARLY_STOPPING_ROUNDS)
    model.fit(x_fit, y_fit, eval_set=[(x_stop, y_stop)], verbose=False)
    return model, int(model.best_iteration) + 1


def xgb_inner_search(x, y, groups, device):
    """Summed validation error and early-stopping tree counts of every combination (y: n x targets).

    Returns (sse of shape (combinations, targets), trees of shape (combinations, inner folds, targets)).
    """
    n_targets = y.shape[1]
    sse = np.zeros((len(COMBOS), n_targets))
    trees = np.zeros((len(COMBOS), XGB_INNER_FOLDS, n_targets), dtype=int)
    for k, (fit_idx, val_idx) in enumerate(GroupKFold(n_splits=XGB_INNER_FOLDS).split(x, groups=groups)):
        assert set(groups[fit_idx]).isdisjoint(groups[val_idx])
        sub_fit, sub_stop = participant_split(groups[fit_idx])  # early-stopping set: taken inside the fit part
        assert set(groups[fit_idx][sub_fit]).isdisjoint(groups[fit_idx][sub_stop])  # no participant in both
        x_fit, x_stop, x_val = x[fit_idx][sub_fit], x[fit_idx][sub_stop], x[val_idx]
        for c, params in enumerate(COMBOS):
            for t in range(n_targets):
                model, n = fit_early_stop(x_fit, y[fit_idx][sub_fit, t], x_stop, y[fit_idx][sub_stop, t], params, device)
                pred = model.predict(x_val, iteration_range=(0, n))
                sse[c, t] += float(((y[val_idx, t] - pred) ** 2).sum())
                trees[c, k, t] = n
    return sse, trees


def xgb_choose(sse_target, trees_target):
    """(index of the combination with the smallest error, median number of trees over the inner folds)."""
    c = int(np.argmin(sse_target))
    return c, int(round(float(np.median(trees_target[c]))))


def cross_validate(table, eeg310, n_folds, job, budget_s=None):
    """Out-of-fold predictions of every model of the job on every target.

    Returns ({target: predictions}, one row per fold and target, number of folds finished). predictions has
    the columns participant_id, y (NaN for a fold not run) and one column per model.
    budget_s: stop after a finished fold if the next one could pass it; the finished folds are kept.
    """
    modes = JOBS[job]["modes"]
    models = models_of(job)
    device = default_device()
    groups = table["participant_id"].to_numpy()
    videos = table["video"].to_numpy()
    xp = table[PHYSIO].to_numpy(dtype=float)
    matrices = {mode: block_matrix(mode, eeg310, xp) for mode in modes}
    pred = {t: pd.DataFrame({"participant_id": groups, "y": np.nan, **{m: np.nan for m in models}}) for t in TARGET_KEYS}
    folds, fold_seconds = [], []
    began_all = time.time()
    for fold, (train_idx, test_idx) in enumerate(GroupKFold(n_splits=n_folds).split(table, groups=groups)):
        began = time.time()
        assert set(groups[train_idx]).isdisjoint(groups[test_idx])  # no participant in both
        targets, (t2_mean, t2_std) = fold_targets(table, train_idx, test_idx)
        y_train = np.column_stack([targets[t][0] for t in TARGET_KEYS])  # one column per target
        rows = {}
        for j, t in enumerate(TARGET_KEYS):
            pred[t].loc[test_idx, "y"] = targets[t][1]
            rows[t] = {"fold": fold, "target": t, "test_participants": ",".join(sorted(set(groups[test_idx]))),
                       "n_train": len(train_idx), "n_test": len(test_idx), "device": device,
                       "t2_train_mean": t2_mean if t == "t2" else np.nan, "t2_train_std": t2_std if t == "t2" else np.nan}
            # ridge controls: same inner search and penalties as E1 and E2
            chosen = choose(inner_search(eeg310[train_idx], xp[train_idx], y_train[:, j], groups[train_idx]))
            ridge = TwoBlockRidge(eeg310[train_idx], xp[train_idx], y_train[:, j])
            for mode in modes:
                lam_e, lam_p = chosen["both_2" if mode == "both" else mode]
                pred[t].loc[test_idx, f"ridge_{mode}"] = ridge.predict(eeg310[test_idx], xp[test_idx], mode, lam_e, lam_p)
                rows[t].update(penalty_columns(f"ridge_{mode}", lam_e, lam_p))
        # XGBoost: one inner search per block, both targets
        for mode in modes:
            name, x = f"xgb_{mode}", matrices[mode]
            sse, trees = xgb_inner_search(x[train_idx], y_train, groups[train_idx], device)
            for j, t in enumerate(TARGET_KEYS):
                c, n = xgb_choose(sse[:, j], trees[:, :, j])
                final = make_model(COMBOS[c], device, n)  # all training trials, no early-stopping set
                final.fit(x[train_idx], y_train[:, j], verbose=False)
                pred[t].loc[test_idx, name] = final.predict(x[test_idx])
                rows[t].update({f"combo_{name}": c, f"n_trees_{name}": n, f"params_{name}": json.dumps(COMBOS[c])})
        for t in TARGET_KEYS:
            pred[t].loc[test_idx, "video_mean"], rows[t]["video_known_share"] = video_mean_prediction(
                videos[train_idx], targets[t][0], videos[test_idx])
            rows[t]["fold_seconds"] = round(time.time() - began, 1)  # both targets together
            folds.append(rows[t])
        fold_seconds.append(time.time() - began)
        elapsed = time.time() - began_all
        print(f"fold {fold + 1}/{n_folds}, both targets: {rows['t1']['fold_seconds']} s "
              f"(projected total {elapsed / (fold + 1) * n_folds:.0f} s)", flush=True)
        if budget_s is not None and fold + 1 < n_folds and elapsed + max(fold_seconds) > budget_s:
            print(f"Time guard: {elapsed:.0f} s used, the next fold may need {max(fold_seconds):.0f} s, the budget "
                  f"is {budget_s:.0f} s. Stopping after {fold + 1} of {n_folds} folds. PARTIAL results are saved.", flush=True)
            break
    return pred, pd.DataFrame(folds), fold + 1


def report(job, target, result, draws, fold_table, models):
    print(f"\n=== Target {target}: {TARGET_LABELS[target]} ===")
    rows = fold_table[fold_table["target"] == target]
    lam_columns = [c for c in fold_table.columns if c.startswith("lam_")]
    print("Ridge penalties chosen by the inner folds, one row per fold (lam_eeg_<model>, lam_physio_<model>):")
    print(rows[["fold", "n_test", *lam_columns]].dropna(axis=1, how="all").round(1).to_string(index=False))
    xgb_columns = [c for c in fold_table.columns if c.startswith(("combo_", "n_trees_"))]
    print("XGBoost: combination (index in COMBOS) and number of trees chosen, one row per fold:")
    print(rows[["fold", *xgb_columns]].to_string(index=False))
    trees = rows[[c for c in xgb_columns if c.startswith("n_trees_")]].to_numpy(dtype=float)
    if np.any(trees >= N_ESTIMATORS_MAX):
        print(f"Note: a final model uses {N_ESTIMATORS_MAX} trees: early stopping did not stop before the limit.")
    print("Out-of-fold results (R2 interval: 95 % bootstrap over participants):")
    print(result.round(4).to_string())
    for model, reference in JOBS[job]["comparisons"]:
        d = difference(result, draws, model, reference)
        print(f"{d['comparison']}: {d['delta_R2']:+.4f}, 95 % interval [{d['low']:+.4f}, {d['high']:+.4f}]")


def run(job, features_path, eeg310_path, out_dir, folds=5, n_boot=2000, seed=0, budget_s=None):
    """Fit and score the models of the job on both targets, print the report and save the four result files."""
    began = time.time()
    models = models_of(job)
    table, eeg310 = load(features_path, eeg310_path)
    n_people = table["participant_id"].nunique()
    if n_people < max(folds, MIN_PARTICIPANTS):
        raise ValueError(f"Only {n_people} participants for {folds} outer and {XGB_INNER_FOLDS} inner folds: too few.")
    print(f"Job {job}: {len(table)} trials, {n_people} participants, {folds} outer x {XGB_INNER_FOLDS} inner folds, "
          f"{eeg310.shape[1]} numbers per trial, {len(COMBOS)} of {len(COMBOS_ALL)} combinations, "
          f"up to {N_ESTIMATORS_MAX} trees, early stopping after {EARLY_STOPPING_ROUNDS} rounds, device {default_device()}")

    pred, fold_table, folds_done = cross_validate(table, eeg310, folds, job, budget_s)
    partial = folds_done < folds
    if partial:
        print(f"\nPARTIAL: {folds_done} of {folds} folds finished. The scores use the trials of these folds only.")
    results, comparisons = [], []
    for t in TARGET_KEYS:
        done = pred[t].dropna(subset=["y"]).reset_index(drop=True)  # the trials of the finished folds
        result, draws = score(done, models, n_boot, seed)
        report(job, t, result, draws, fold_table, models)
        results.append(result.reset_index().assign(target=t, folds_done=folds_done))
        comparisons.append(pd.DataFrame([difference(result, draws, m, r) for m, r in JOBS[job]["comparisons"]])
                           .assign(target=t, folds_done=folds_done))
    if n_people < 20:
        print(f"Warning: {n_people} participants only. Use this to test the pipeline, not to conclude.")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"d6{job}"
    pd.concat(results, ignore_index=True).to_csv(out_dir / f"{prefix}_results.csv", index=False)
    pd.concat(comparisons, ignore_index=True).to_csv(out_dir / f"{prefix}_comparisons.csv", index=False)
    fold_table.to_csv(out_dir / f"{prefix}_folds.csv", index=False)
    keys = table[["participant_id", "start_marker", "video"]]  # the trial keys, to join with E1, E2 and the other job
    both = pd.concat([keys, *[pred[t].drop(columns="participant_id").add_suffix(f"_{t}") for t in TARGET_KEYS]], axis=1)
    both.to_csv(out_dir / f"{prefix}_predictions.csv", index=False)
    print(f"\nSaved in {out_dir}: {prefix}_results.csv, {prefix}_comparisons.csv, {prefix}_folds.csv, "
          f"{prefix}_predictions.csv ({time.time() - began:.0f} s)")


def run_in_job(job, out_dir, eeg310_file, keep_eeg310=False, budget_s=None):
    """process.py, JOB = "e3_models", "e3a_models" or "e3b_models", after d6_features.csv and d6e_eeg310.npy are written. Never raises."""
    out_dir = Path(out_dir)
    if eeg310_file is None:
        print(f"E3 ({job}) not run: no file of 310 numbers (see the messages above). The features are kept.", flush=True)
        return
    try:
        print(f"\n=== Experiment E3, job {job} ===", flush=True)
        run(job, out_dir / "d6_features.csv", eeg310_file, out_dir, budget_s=budget_s)
        clean(out_dir, eeg310_file, keep_eeg310)
    except (Exception, SystemExit):  # SystemExit: load() stops itself if the two files do not go together
        traceback.print_exc()
        print(f"E3 ({job}) failed. The features and the 310 numbers are kept.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job", choices=sorted(JOBS), required=True)
    parser.add_argument("--features", type=Path, default=Path("out") / "d6_features.csv")
    parser.add_argument("--eeg310", type=Path, default=Path("out") / "d6e_eeg310.npy")
    parser.add_argument("--out-dir", type=Path, default=Path("out"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget-s", type=float, default=None)
    args = parser.parse_args()
    try:
        run(args.job, args.features, args.eeg310, args.out_dir, args.folds, args.n_boot, args.seed, args.budget_s)
    except ValueError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
