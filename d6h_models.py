"""D6 part 5, step 2: which part of the body carries the signal, and does the heart rate variability add to it?

Two questions (plan of 30 Nov 2026), asked before any result of this file:
    Q1  the body block has 5 numbers: heart rate (ECG), mean and slope of the skin level (GSR), breathing rate and
        amplitude. Which of the three channels, alone, predicts the rating? (descriptive, no ranking is claimed)
    Q2  the ECG has ONE number, the mean heart rate. Do two HRV numbers (d6h_features.py: ln RMSSD, ln SDNN) add to it?

The models are ridge models on the body only (no EEG), each on one block of numbers:
    body_5       the 5 body numbers of E1 ("physio"). Control: it must give the numbers of E1 on discovery.
    body_5_hrv   the 5 body numbers + ln RMSSD + ln SDNN (7 columns)
    ecg_hr       heart rate alone (1 column)
    ecg_hrv      heart rate + ln RMSSD + ln SDNN (3 columns)
    hrv_only     ln RMSSD + ln SDNN (2 columns)
    gsr          skin level mean and slope (2 columns)
    resp         breathing rate and amplitude (2 columns)
    video_mean   control, no signal: mean target of the same video in the training trials

Protocol: exactly the one of E1 (d6e1_models.py), as in d6w_models.py. Its functions are used as they are:
d6c_models.inner_search, choose and TwoBlockRidge (outer GroupKFold with 5 folds over participants, inner GroupKFold with 5
folds for the penalty, a grid of 37 penalties), d6e_common.fold_targets, video_mean_prediction and score (2 000 bootstrap
draws over participants, seed 0). The body block is given to TwoBlockRidge as its "physiology" block and the EEG block is a
column of zeros that the model "physio" never uses: the predictions of body_5 are those of "physio" in E1. Every number is
z-scored within each participant, over all his trials, with no rating (as in E1). A NaN is replaced by the training median.

The trials are those of E1: inside the file, with both targets, and a complete 10 s window. E1 drops a trial when its EEG
window has a NaN (window cut by the end of the file); the ECG window of the same trial is cut in the same way, so the rule
is applied to the ECG (d6h_features.window_complete) and the EEG is not read. The check below (4 923 trials, numbers of E1)
shows whether this gives the trials of E1.

Targets: t1 and t2 (d6e_common.py; t2 is the main one). Descriptive only: R2 with its interval, and differences with their
interval. No p-value, no correction. Status: EXPLORATORY. Every model is reported, with no choice of the best one.
Reading rule (decided before the results): a block counts only if the lower bound of its R2 interval is above 0.

Limits: 69 participants, so the intervals are wide and a small difference (less than 0.005) cannot be told from noise; the
blocks are small and linear; the channels are not independent (a person who breathes fast has a faster heart); the
difference "one channel alone" says nothing on what a channel adds to the others (it is not a leave-one-out); 8 differences on
the same participants are reported without correction; HRV on 10 s is noisy (see d6h_features.py).

Run from the repository root, after d6_01_features.py and d6h_features.py:

    python d6h_models.py --features out/d6_features.csv --hrv out/d6h_hrv.npy --out-dir out
"""

import argparse
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from d6_02_models import PHYSIO
from d6c_models import INNER_FOLDS, MIN_PARTICIPANTS, PENALTIES, TwoBlockRidge, choose, inner_search, penalty_columns
from d6e_common import (RAW_RATING, TARGET_1, TARGET_KEYS, TARGET_LABELS, difference, fold_targets, score,
                        video_mean_prediction)
from d6h_features import HRV_COLUMNS, index_path
from d6w_models import PHYSIO_RAW, zscore_by_group
from trials import KEY

BLOCKS = ["body_5", "body_5_hrv", "ecg_hr", "ecg_hrv", "hrv_only", "gsr", "resp"]
MODELS = BLOCKS + ["video_mean"]
COMPARISONS = [  # (model, reference); descriptive, all reported (proposal of Claude, 30 Nov)
    ("body_5_hrv", "body_5"),  # Q2: do the two HRV numbers add to the 5 body numbers?
    ("ecg_hrv", "ecg_hr"),  # Q2: do they add to the heart rate alone?
    ("ecg_hr", "gsr"), ("ecg_hr", "resp"), ("gsr", "resp"),  # Q1: one channel against another, alone
    ("body_5", "ecg_hr"), ("body_5", "gsr"), ("body_5", "resp"),  # Q1: what the other channels add to one channel
]
# E1 on discovery (69 participants, 4 923 trials), R2 out of fold [E1_FALSE.txt]; body_5 = "physio" of E1
E1_DISCOVERY = {
    ("t2", "body_5"): 0.0185, ("t2", "video_mean"): 0.2414,
    ("t1", "body_5"): 0.0223, ("t1", "video_mean"): 0.2802,
}
E1_TRIALS = 4923
CHECK_TOLERANCE = 0.0001  # the numbers of E1_FALSE.txt have 4 decimals
HR_TOLERANCE = 1e-9  # bpm; hr_again and ecg_hr come from the same intervals


def load(features_path, hrv_path):
    """Trials of part 5: returns (table, hrv, keep) with row i of each = row i of the table.

    table: d6_features.csv. hrv: array (n, 4), columns HRV_COLUMNS. keep: the rows used by the models: inside the file,
    both targets, a complete ECG window (the rule of E1, see the top of this file). The z-scores are computed on ALL the
    rows, as in E1, and then the rows are chosen.
    """
    table = pd.read_csv(features_path)
    missing = [c for c in [TARGET_1, RAW_RATING, "in_file", "video", *KEY, *PHYSIO, *PHYSIO_RAW] if c not in table.columns]
    if missing:
        sys.exit(f"Columns not found in {features_path}: {missing}. Run d6_01_features.py again.")
    hrv = np.load(hrv_path)
    index = pd.read_csv(index_path(hrv_path))
    if hrv.shape != (len(table), len(HRV_COLUMNS)) or not index[KEY].equals(table[KEY]):
        sys.exit("The HRV file and the feature table do not go together. Run d6h_features.py again.")
    has_targets = table[TARGET_1].notna() & table[RAW_RATING].notna()
    inside = (table["in_file"].astype(bool) & has_targets).to_numpy()
    complete = hrv[:, HRV_COLUMNS.index("window_complete")] == 1
    print(f"{int(inside.sum())} labelled trials in a file, {int((inside & ~complete).sum())} of them "
          f"without a complete ECG window (dropped).")
    return table, hrv, inside & complete


def heart_rate_check(table, hrv, keep):
    """Compare the heart rate of d6_01_features (ecg_hr) with the one computed from the intervals of d6h_features.

    The two must be equal, trial by trial, and NaN together: the HRV numbers then come from the same beats as the heart
    rate. Prints the result and returns the number of trials that differ.
    """
    hr, again = table["ecg_hr"].to_numpy(dtype=float)[keep], hrv[keep, HRV_COLUMNS.index("hr_again")]
    nan_differs = int((np.isnan(hr) != np.isnan(again)).sum())
    both = np.isfinite(hr) & np.isfinite(again)
    worst = float(np.abs(hr[both] - again[both]).max()) if both.any() else 0.0
    differs = nan_differs + int((np.abs(hr[both] - again[both]) > HR_TOLERANCE).sum())
    status = "OK" if differs == 0 else "DIFFERENT"
    print(f"\n=== Check: heart rate of d6_01_features and of d6h_features, {int(keep.sum())} trials ===\n"
          f"{int(both.sum())} trials with both, largest difference {worst:.2e} bpm, NaN in only one of them: {nan_differs}: {status}")
    return differs


def numbers(table, hrv):
    """The blocks of the models, z-scored within each participant: {name: array (n, columns)}, all rows of `table`.

    The 5 body numbers are the `_z` columns of d6_features.csv, exactly as in E1. The two HRV numbers get the same z-score.
    """
    groups = table["participant_id"].to_numpy()
    body = table[PHYSIO].to_numpy(dtype=float)
    col = {name: body[:, [i]] for i, name in enumerate(PHYSIO)}
    hrv_z = zscore_by_group(hrv[:, [HRV_COLUMNS.index("ecg_lnrmssd"), HRV_COLUMNS.index("ecg_lnsdnn")]], groups)
    return {
        "body_5": body,
        "body_5_hrv": np.hstack([body, hrv_z]),
        "ecg_hr": col["ecg_hr_z"],
        "ecg_hrv": np.hstack([col["ecg_hr_z"], hrv_z]),
        "hrv_only": hrv_z,
        "gsr": np.hstack([col["gsr_scl_mean_z"], col["gsr_scl_slope_z"]]),
        "resp": np.hstack([col["resp_rate_z"], col["resp_amp_z"]]),
    }


def cross_validate(table, blocks, n_folds):
    """Out-of-fold predictions of every model on both targets.

    table: the rows of the models; blocks: the arrays of numbers(), same rows.
    Returns ({target: predictions}, one row per fold and target). predictions has the columns
    participant_id, y (the target of that fold) and one column per model.
    """
    groups = table["participant_id"].to_numpy()
    videos = table["video"].to_numpy()
    pred = {t: pd.DataFrame({"participant_id": groups, "y": np.nan, **{m: np.nan for m in MODELS}}) for t in TARGET_KEYS}
    folds = []
    for fold, (train_idx, test_idx) in enumerate(GroupKFold(n_splits=n_folds).split(table, groups=groups)):
        assert set(groups[train_idx]).isdisjoint(groups[test_idx])  # no participant in both
        targets, (t2_mean, t2_std) = fold_targets(table, train_idx, test_idx)
        filler_train, filler_test = np.zeros((len(train_idx), 1)), np.zeros((len(test_idx), 1))  # the EEG block, never used
        for t in TARGET_KEYS:
            began = time.time()
            y_train, y_test = targets[t]
            pred[t].loc[test_idx, "y"] = y_test
            row = {"fold": fold, "target": t, "test_participants": ",".join(sorted(set(groups[test_idx]))),
                   "n_train": len(train_idx), "n_test": len(test_idx),
                   "t2_train_mean": t2_mean if t == "t2" else np.nan, "t2_train_std": t2_std if t == "t2" else np.nan}
            for name in BLOCKS:
                xp = blocks[name]
                chosen = choose(inner_search(filler_train, xp[train_idx], y_train, groups[train_idx]))
                ridge = TwoBlockRidge(filler_train, xp[train_idx], y_train)
                lam_e, lam_p = chosen["physio"]
                pred[t].loc[test_idx, name] = ridge.predict(filler_test, xp[test_idx], "physio", lam_e, lam_p)
                row.update(penalty_columns(name, lam_e, lam_p))
            pred[t].loc[test_idx, "video_mean"], row["video_known_share"] = video_mean_prediction(
                videos[train_idx], y_train, videos[test_idx])
            row["seconds"] = round(time.time() - began, 1)
            print(f"  fold {fold + 1}/{n_folds}, target {t}: {row['seconds']} s", flush=True)
            folds.append(row)
    return pred, pd.DataFrame(folds)


def nan_shares(table, hrv, keep):
    """Share of NaN of each raw number, on the rows of the models (before any normalisation)."""
    rows = [{"number": c, "nan_share": float(table.loc[keep, c].isna().mean())} for c in PHYSIO_RAW]
    rows += [{"number": c, "nan_share": float(np.isnan(hrv[keep, HRV_COLUMNS.index(c)]).mean())}
             for c in ("ecg_lnrmssd", "ecg_lnsdnn")]
    return pd.DataFrame(rows)


def report_target(target, result, draws, fold_table):
    print(f"\n=== Target {target}: {TARGET_LABELS[target]} ===")
    rows = fold_table[fold_table["target"] == target]
    lam_columns = [c for c in rows.columns if c.startswith("lam_")]
    values = rows[lam_columns].to_numpy(dtype=float)
    edge = np.isin(values, [PENALTIES.min(), PENALTIES.max()]) & np.isfinite(values)
    if edge.any():
        where = sorted({lam_columns[j] for _, j in zip(*np.nonzero(edge))})
        print(f"Note: a penalty is at the edge of the grid ({PENALTIES.min():g} or {PENALTIES.max():g}): {where}")
    print("Out-of-fold results (R2 interval: 95 % bootstrap over participants):")
    print(result.round(4).to_string())
    print("Blocks whose R2 interval is above 0:",
          [m for m in BLOCKS if result.loc[m, "R2_low"] > 0] or "none")
    for model, reference in COMPARISONS:
        d = difference(result, draws, model, reference)
        print(f"{d['comparison']}: {d['delta_R2']:+.4f}, 95 % interval [{d['low']:+.4f}, {d['high']:+.4f}]")


def report_checks(results, n_trials):
    """Compare body_5 and video_mean with E1 on discovery. A difference is a defect of the code, unless the data are not
    the 69 participants of discovery (a local test)."""
    print(f"\n=== Checks against E1 on discovery (E1_FALSE.txt): {n_trials} trials here, {E1_TRIALS} in E1 ===")
    for (target, model), expected in E1_DISCOVERY.items():
        value = results[target].loc[model, "R2"]
        status = "OK" if abs(value - expected) <= CHECK_TOLERANCE else "DIFFERENT"
        print(f"{target} {model}: {value:.4f}, E1 {expected:.4f}: {status}")
    if n_trials != E1_TRIALS:
        print("The number of trials is not the one of E1: the DIFFERENT lines mean nothing if the data are not discovery.")


def run(features_path, hrv_path, out_dir, folds=5, n_boot=2000, seed=0):
    """Fit and score the models on both targets, print the report, save the result files."""
    began = time.time()
    full, hrv, keep = load(features_path, hrv_path)
    table = full[keep].reset_index(drop=True)
    n_people = table["participant_id"].nunique()
    if n_people < max(folds, MIN_PARTICIPANTS):
        raise ValueError(f"Only {n_people} participants for {folds} outer and {INNER_FOLDS} inner folds: too few.")
    print(f"{len(table)} trials, {n_people} participants, {folds} outer x {INNER_FOLDS} inner folds, "
          f"{len(PENALTIES)} penalties ({PENALTIES.min():g} to {PENALTIES.max():g}), {len(MODELS)} models")
    differs = heart_rate_check(full, hrv, keep)
    nan_table = nan_shares(full, hrv, keep)
    print("\nShare of NaN (replaced by the training median):")
    print(nan_table.round(3).to_string(index=False))

    blocks = {name: block[keep] for name, block in numbers(full, hrv).items()}
    pred, fold_table = cross_validate(table, blocks, folds)
    results, draws = {}, {}
    for t in TARGET_KEYS:
        results[t], draws[t] = score(pred[t], MODELS, n_boot, seed)
        report_target(t, results[t], draws[t], fold_table)
    report_checks(results, len(table))
    if differs:
        print(f"WARNING: the heart rate of {differs} trials differs between the two files: read the HRV numbers with care.")
    if n_people < 20:
        print(f"Warning: {n_people} participants only. Use this to test the pipeline, not to conclude.")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat([results[t].reset_index().assign(target=t) for t in TARGET_KEYS], ignore_index=True).to_csv(
        out_dir / "d6h_results.csv", index=False)
    pd.concat([pd.DataFrame([difference(results[t], draws[t], m, r) for m, r in COMPARISONS]).assign(target=t)
               for t in TARGET_KEYS], ignore_index=True).to_csv(out_dir / "d6h_comparisons.csv", index=False)
    fold_table.to_csv(out_dir / "d6h_folds.csv", index=False)
    nan_table.to_csv(out_dir / "d6h_nan_share.csv", index=False)
    pd.concat([table[KEY]] + [pred[t].drop(columns="participant_id").add_suffix(f"_{t}") for t in TARGET_KEYS],
              axis=1).to_csv(out_dir / "d6h_predictions.csv", index=False)
    print(f"\nSaved in {out_dir}: d6h_results.csv, d6h_comparisons.csv, d6h_folds.csv, d6h_nan_share.csv, "
          f"d6h_predictions.csv ({time.time() - began:.0f} s)")


def clean(out_dir, hrv_file):
    """Remove the files that the next job computes again, so that `habs get` (25 MB limit) can work."""
    out_dir = Path(out_dir)
    if hrv_file is not None and Path(hrv_file).is_file():
        Path(hrv_file).unlink()
    if (out_dir / "features").is_dir():
        shutil.rmtree(out_dir / "features")  # the per-participant feature tables; d6_features.csv has them all
    size = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / 1e6
    print(f"Big files removed (HRV array, per-participant features). out_dir now: {size:.1f} MB.", flush=True)


def run_in_job(out_dir, hrv_file):
    """process.py, JOB = "hrv_models", after d6_features.csv and d6h_hrv.npy are written. Never raises."""
    out_dir = Path(out_dir)
    if hrv_file is None:
        print("Part 5 not run: no file of HRV numbers (see the messages above). The features are kept.", flush=True)
        return
    try:
        print("\n=== Part 5: body channels and heart rate variability ===", flush=True)
        run(out_dir / "d6_features.csv", hrv_file, out_dir)
        clean(out_dir, hrv_file)
    except (Exception, SystemExit):  # SystemExit: load() stops itself if the files do not go together
        traceback.print_exc()
        print("Part 5 failed. The features and the HRV numbers are kept.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, default=Path("out") / "d6_features.csv")
    parser.add_argument("--hrv", type=Path, default=Path("out") / "d6h_hrv.npy")
    parser.add_argument("--out-dir", type=Path, default=Path("out"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        run(args.features, args.hrv, args.out_dir, args.folds, args.n_boot, args.seed)
    except ValueError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
