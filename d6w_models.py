"""D6 part 1, step 2: the EEG and the body in time windows, two normalisations, ridge models (H1, H2, H3).

Hypotheses (plan of 28 Nov 2026, not verified):
    H1  the EEG reacts early in the video, the body later: compare the windows 1_4, 4_7, 7_10 and the two halves.
    H2  the flash at the start of the clip changes the EEG score: compare 0_10 (flash included) and 1_10.
    H3  the normalisation "per session" gives a better score than "per person".

The numbers come from d6w_features.py (EEG in five windows, body in two halves) and from d6_features.csv
(the 5 body numbers over 10 s, body_10). Every model is fitted and scored on two targets (t1 and t2, see
d6e_common.py; t2 is the main one) and with two normalisations of the numbers:

    person    each column is z-scored within each participant, over all his trials (as in E1)
    session   each column is z-scored within each session = one file = one day of one person. Two people are
              never mixed. It uses no rating. The test trials of the session are in its statistics, as with "person".

The models (blocks: 310 EEG numbers per window; body_10 = 5 numbers; body_halves = 8 numbers):
    brain_0_10 brain_1_10 brain_1_4 brain_4_7 brain_7_10   the EEG of one window, alone
    body_10, body_halves                                   the body alone
    F0  brain_0_10 + body_10        F1  brain_1_10 + body_10
    F2  brain_1_10 + body_halves    F3  brain_1_4 + brain_4_7 + brain_7_10 (930 numbers) + body_halves (938 columns)
    video_mean                      control, no signal: mean target of the same video in the training trials

Protocol: exactly the one of E1 (d6e1_models.py). Its functions are used as they are: d6c_models.inner_search, choose and
TwoBlockRidge (outer GroupKFold with 5 folds over participants, inner GroupKFold with 5 folds for the penalties, one
penalty per block in the fusions, a grid of 37 penalties), d6e_common.fold_targets, video_mean_prediction and score
(2 000 bootstrap draws over participants, seed 0). The trials are those of E1: the same rows, so the same folds.
Descriptive only: R2 with its interval, and differences with their interval. No p-value. Status: EXPLORATORY.
Every model, window and normalisation is reported, with no choice of the best one.

Checks (printed): with the normalisation "person", brain_0_10, body_10, F0 and video_mean must give the numbers of E1 on
discovery (E1_FALSE.txt): brain_0_10 = e1, body_10 = physio, F0 = e1_both_2. If they do not, the code has a defect.

Limits: the numbers of the test participants are in the statistics of their own person or session (no rating);
t1 uses the mean and standard deviation of all the ratings of a participant; a short session gives noisy statistics and
a session with one trial gives NaN (replaced by the training median); the models are linear; many variants on the same
participants, so a small difference (less than 0.005) cannot be told from noise; the heart rate on 5 s is NaN more often.

Run from the repository root, after d6_01_features.py and d6w_features.py:

    python d6w_models.py --features out/d6_features.csv --brain out/d6w_brain.npy --out-dir out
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

from d6_01_features import zscore_within
from d6_02_models import PHYSIO, interval
from d6c_models import INNER_FOLDS, MIN_PARTICIPANTS, PENALTIES, TwoBlockRidge, choose, inner_search, penalty_columns
from d6e_common import (RAW_RATING, TARGET_1, TARGET_KEYS, TARGET_LABELS, difference, fold_targets, score,
                        video_mean_prediction)
from d6w_features import BRAIN_WINDOWS, HALF_COLUMNS, halves_path, index_path
from trials import KEY

NORMS = ("person", "session")
PHYSIO_RAW = [name.removesuffix("_z") for name in PHYSIO]  # the 5 body numbers over 10 s, before the z-score
THREE_WINDOWS = ["1_4", "4_7", "7_10"]

# (name of the model, EEG block, body block, mode of TwoBlockRidge, key of d6c_models.choose)
SPECS = [
    ("brain_0_10", "brain_0_10", "body_10", "eeg", "eeg"),
    ("brain_1_10", "brain_1_10", "body_10", "eeg", "eeg"),
    ("brain_1_4", "brain_1_4", "body_10", "eeg", "eeg"),
    ("brain_4_7", "brain_4_7", "body_10", "eeg", "eeg"),
    ("brain_7_10", "brain_7_10", "body_10", "eeg", "eeg"),
    ("body_10", "brain_0_10", "body_10", "physio", "physio"),
    ("body_halves", "brain_1_10", "body_halves", "physio", "physio"),
    ("F0", "brain_0_10", "body_10", "both", "both_2"),
    ("F1", "brain_1_10", "body_10", "both", "both_2"),
    ("F2", "brain_1_10", "body_halves", "both", "both_2"),
    ("F3", "brain_3_windows", "body_halves", "both", "both_2"),
]
MODELS = [name for name, *_ in SPECS] + ["video_mean"]
# One inner search of the penalties gives the penalties of all the models that share the same two blocks.
# The penalty of an EEG-only model does not depend on the body block, and the one of a body-only model does not
# depend on the EEG block (d6c_models.TwoBlockRidge): the body block given to an EEG-only model is only a filler.
PAIRS = list(dict.fromkeys((xe, xp) for _, xe, xp, _, _ in SPECS))
COMPARISONS = [  # (model, reference); descriptive, all reported (proposal of Claude, 28 Nov)
    ("brain_1_10", "brain_0_10"),  # H2: the first second
    ("brain_1_4", "brain_1_10"), ("brain_4_7", "brain_1_10"), ("brain_7_10", "brain_1_10"),  # H1, EEG
    ("body_halves", "body_10"),  # H1, body
    ("F0", "body_10"), ("F1", "body_10"), ("F2", "body_halves"), ("F3", "body_halves"),  # does the EEG add to the body?
    ("F0", "brain_0_10"), ("F1", "brain_1_10"), ("F2", "brain_1_10"),  # does the body add to the EEG?
    ("F2", "F1"), ("F3", "F2"),  # two halves against one 10 s body; three windows against one
]
# E1 on discovery (69 participants, 4 923 trials), normalisation per person, R2 out of fold [E1_FALSE.txt]
E1_DISCOVERY = {
    ("t2", "brain_0_10"): 0.0057, ("t2", "body_10"): 0.0185, ("t2", "F0"): 0.0203, ("t2", "video_mean"): 0.2414,
    ("t1", "brain_0_10"): 0.0075, ("t1", "body_10"): 0.0223, ("t1", "F0"): 0.0255, ("t1", "video_mean"): 0.2802,
}
E1_TRIALS = 4923
CHECK_TOLERANCE = 0.0001  # the numbers of E1_FALSE.txt have 4 decimals


def zscore_by_group(values, groups):
    """z-score of each column within each group (a participant or a session); NaN ignored.

    Same function as d6e_features.zscore_by_participant (d6_01_features.zscore_within): NaN if the standard
    deviation is 0 or the group has one trial. values: array (n_trials, n_columns); groups: one id per row.
    """
    names = [f"c{i}" for i in range(values.shape[1])]
    frame = pd.DataFrame(values, columns=names)
    frame["group"] = np.asarray(groups)
    return zscore_within(frame, names, group="group").to_numpy()


def load(features_path, brain_path):
    """Trials of part 1: returns (table, brain, halves, keep) with row i of each = row i of the table.

    table: d6_features.csv plus the column `file` (the session). brain: array (n, 5, 310), halves: array (n, 8).
    keep: the rows used by the models. The rule is the one of E1 (d6e_common.load): the trial is inside its file,
    has both targets, and has at least one of the 310 numbers of the window 0_10. All the windows and both
    normalisations use these rows. The z-scores are computed on ALL the rows, as in E1, and then the rows are chosen.
    """
    table = pd.read_csv(features_path)
    missing = [c for c in [TARGET_1, RAW_RATING, "in_file", "video", *KEY, *PHYSIO, *PHYSIO_RAW] if c not in table.columns]
    if missing:
        sys.exit(f"Columns not found in {features_path}: {missing}. Run d6_01_features.py again.")
    brain, halves = np.load(brain_path), np.load(halves_path(brain_path))
    index = pd.read_csv(index_path(brain_path))
    if len(brain) != len(table) or len(halves) != len(table) or not index[KEY].equals(table[KEY]):
        sys.exit("The window files and the feature table do not go together. Run d6w_features.py again.")
    table["file"] = index["file"]
    if (table.dropna(subset=["file"]).groupby("file")["participant_id"].nunique() > 1).any():
        sys.exit("A session (file) belongs to several participants: the normalisation per session would mix people.")
    has_targets = table[TARGET_1].notna() & table[RAW_RATING].notna()
    inside = (table["in_file"].astype(bool) & has_targets).to_numpy()
    has_numbers = np.isfinite(brain[:, 0]).any(axis=1)
    print(f"{int(inside.sum())} labelled trials in a file, {int((inside & ~has_numbers).sum())} of them "
          f"without the 310 numbers (dropped).")
    return table, brain, halves, inside & has_numbers


def normalised_blocks(table, brain, halves, norm):
    """The blocks of the models, normalised per person or per session: {name: array (n, columns)}, all rows of `table`.

    body_10 per person is the 5 columns `_z` of d6_features.csv, exactly as in E1.
    """
    groups = table["participant_id"].to_numpy() if norm == "person" else table["file"].to_numpy()
    blocks = {f"brain_{name}": zscore_by_group(brain[:, k], groups) for k, name in enumerate(BRAIN_WINDOWS)}
    blocks["brain_3_windows"] = np.hstack([blocks[f"brain_{name}"] for name in THREE_WINDOWS])
    if norm == "person":
        blocks["body_10"] = table[PHYSIO].to_numpy(dtype=float)
    else:
        blocks["body_10"] = zscore_by_group(table[PHYSIO_RAW].to_numpy(dtype=float), groups)
    blocks["body_halves"] = zscore_by_group(halves, groups)
    return blocks


def cross_validate(table, blocks, n_folds):
    """Out-of-fold predictions of every model on every target.

    table: the rows of the models; blocks: the arrays of normalised_blocks, same rows.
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
        for t in TARGET_KEYS:
            began = time.time()
            y_train, y_test = targets[t]
            pred[t].loc[test_idx, "y"] = y_test
            row = {"fold": fold, "target": t, "test_participants": ",".join(sorted(set(groups[test_idx]))),
                   "n_train": len(train_idx), "n_test": len(test_idx),
                   "t2_train_mean": t2_mean if t == "t2" else np.nan, "t2_train_std": t2_std if t == "t2" else np.nan}
            for xe_key, xp_key in PAIRS:
                xe, xp = blocks[xe_key], blocks[xp_key]
                chosen = choose(inner_search(xe[train_idx], xp[train_idx], y_train, groups[train_idx]))
                ridge = TwoBlockRidge(xe[train_idx], xp[train_idx], y_train)
                for name, spec_xe, spec_xp, mode, key in SPECS:
                    if (spec_xe, spec_xp) != (xe_key, xp_key):
                        continue
                    lam_e, lam_p = chosen[key]
                    pred[t].loc[test_idx, name] = ridge.predict(xe[test_idx], xp[test_idx], mode, lam_e, lam_p)
                    row.update(penalty_columns(name, lam_e, lam_p))
            pred[t].loc[test_idx, "video_mean"], row["video_known_share"] = video_mean_prediction(
                videos[train_idx], y_train, videos[test_idx])
            row["seconds"] = round(time.time() - began, 1)
            print(f"  fold {fold + 1}/{n_folds}, target {t}: {row['seconds']} s", flush=True)
            folds.append(row)
    return pred, pd.DataFrame(folds)


def norm_difference(results, draws, model):
    """R2 with the normalisation per session minus per person, for one model. 95 % bootstrap interval.

    The two normalisations use the same trials, the same folds and the same bootstrap draws (same seed, same
    participants in the same order), so the draws are paired and the interval of the difference is valid.
    """
    low, high = interval(draws["session"][model] - draws["person"][model])
    return {"model": model, "delta_R2": results["session"].loc[model, "R2"] - results["person"].loc[model, "R2"],
            "low": low, "high": high}


def nan_shares(table, brain, halves, keep):
    """Share of NaN of each block, on the rows of the models (raw numbers, before any normalisation)."""
    rows = [{"block": f"brain_{name}", "column": "all 310", "nan_share": float(np.isnan(brain[keep, k]).mean())}
            for k, name in enumerate(BRAIN_WINDOWS)]
    rows += [{"block": "body_halves", "column": c, "nan_share": float(np.isnan(halves[keep][:, j]).mean())}
             for j, c in enumerate(HALF_COLUMNS)]
    rows += [{"block": "body_10", "column": c, "nan_share": float(table.loc[keep, c].isna().mean())} for c in PHYSIO_RAW]
    return pd.DataFrame(rows)


def report_target(norm, target, result, draws, fold_table):
    print(f"\n=== Normalisation {norm}, target {target}: {TARGET_LABELS[target]} ===")
    rows = fold_table[(fold_table["norm"] == norm) & (fold_table["target"] == target)]
    lam_columns = [c for c in rows.columns if c.startswith("lam_")]
    values = rows[lam_columns].to_numpy(dtype=float)
    edge = np.isin(values, [PENALTIES.min(), PENALTIES.max()]) & np.isfinite(values)
    if edge.any():
        where = sorted({lam_columns[j] for _, j in zip(*np.nonzero(edge))})
        print(f"Note: a penalty is at the edge of the grid ({PENALTIES.min():g} or {PENALTIES.max():g}): {where}")
    print("Out-of-fold results (R2 interval: 95 % bootstrap over participants):")
    print(result.round(4).to_string())
    for model, reference in COMPARISONS:
        d = difference(result, draws, model, reference)
        print(f"{d['comparison']}: {d['delta_R2']:+.4f}, 95 % interval [{d['low']:+.4f}, {d['high']:+.4f}]")


def report_checks(results, n_trials):
    """Compare four models with E1 on discovery (normalisation per person). A difference is a defect of the code,
    unless the data are not the 69 participants of discovery (a local test)."""
    print(f"\n=== Checks against E1 on discovery (E1_FALSE.txt): {n_trials} trials here, {E1_TRIALS} in E1 ===")
    for (target, model), expected in E1_DISCOVERY.items():
        value = results[("person", target)].loc[model, "R2"]
        status = "OK" if abs(value - expected) <= CHECK_TOLERANCE else "DIFFERENT"
        print(f"{target} {model}: {value:.4f}, E1 {expected:.4f}: {status}")
    if n_trials != E1_TRIALS:
        print("The number of trials is not the one of E1: the DIFFERENT lines mean nothing if the data are not discovery.")


def sessions_summary(table):
    sizes = table.groupby("file").size()
    print(f"{len(sizes)} sessions, trials per session: min {sizes.min()}, median {int(sizes.median())}, max {sizes.max()}; "
          f"{int((sizes < 10).sum())} with fewer than 10 trials, {int((sizes == 1).sum())} with one trial.")


def run(features_path, brain_path, out_dir, folds=5, n_boot=2000, seed=0):
    """Fit and score the models on both targets and both normalisations, print the report, save the result files."""
    began = time.time()
    full, brain, halves, keep = load(features_path, brain_path)
    table = full[keep].reset_index(drop=True)
    n_people = table["participant_id"].nunique()
    if n_people < max(folds, MIN_PARTICIPANTS):
        raise ValueError(f"Only {n_people} participants for {folds} outer and {INNER_FOLDS} inner folds: too few.")
    print(f"{len(table)} trials, {n_people} participants, {folds} outer x {INNER_FOLDS} inner folds, "
          f"{len(PENALTIES)} penalties per block ({PENALTIES.min():g} to {PENALTIES.max():g}), {len(MODELS)} models")
    sessions_summary(table)
    nan_table = nan_shares(full, brain, halves, keep)
    print("Share of NaN (replaced by the training median):")
    print(nan_table.round(3).to_string(index=False))

    results, draws, preds, fold_tables = {}, {}, {}, []
    for norm in NORMS:
        print(f"\n--- Normalisation {norm} ---", flush=True)
        blocks = {name: block[keep] for name, block in normalised_blocks(full, brain, halves, norm).items()}
        pred, fold_table = cross_validate(table, blocks, folds)
        preds[norm] = pred
        fold_tables.append(fold_table.assign(norm=norm))
        for t in TARGET_KEYS:
            results[(norm, t)], draws[(norm, t)] = score(pred[t], MODELS, n_boot, seed)
    fold_table = pd.concat(fold_tables, ignore_index=True)
    assert preds["person"]["t2"]["participant_id"].equals(preds["session"]["t2"]["participant_id"])  # paired draws

    for norm in NORMS:
        for t in TARGET_KEYS:
            report_target(norm, t, results[(norm, t)], draws[(norm, t)], fold_table)
    norm_rows = []
    for t in TARGET_KEYS:
        by_norm = {norm: results[(norm, t)] for norm in NORMS}
        by_draws = {norm: draws[(norm, t)] for norm in NORMS}
        print(f"\n=== H3, target {t}: R2 per session minus per person ===")
        for model in MODELS[:-1]:  # video_mean uses no number: the same for both
            d = norm_difference(by_norm, by_draws, model)
            print(f"{model}: {d['delta_R2']:+.4f}, 95 % interval [{d['low']:+.4f}, {d['high']:+.4f}]")
            norm_rows.append({**d, "target": t})
    report_checks(results, len(table))
    if n_people < 20:
        print(f"Warning: {n_people} participants only. Use this to test the pipeline, not to conclude.")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat([results[(n, t)].reset_index().assign(norm=n, target=t) for n in NORMS for t in TARGET_KEYS],
              ignore_index=True).to_csv(out_dir / "d6w_results.csv", index=False)
    pd.concat([pd.DataFrame([difference(results[(n, t)], draws[(n, t)], m, r) for m, r in COMPARISONS])
               .assign(norm=n, target=t) for n in NORMS for t in TARGET_KEYS],
              ignore_index=True).to_csv(out_dir / "d6w_comparisons.csv", index=False)
    pd.DataFrame(norm_rows).to_csv(out_dir / "d6w_norm_comparisons.csv", index=False)
    fold_table.to_csv(out_dir / "d6w_folds.csv", index=False)
    nan_table.to_csv(out_dir / "d6w_nan_share.csv", index=False)
    columns = [table[KEY]]
    for n in NORMS:
        for t in TARGET_KEYS:
            columns.append(preds[n][t].drop(columns="participant_id").add_suffix(f"_{n}_{t}"))
    pd.concat(columns, axis=1).to_csv(out_dir / "d6w_predictions.csv", index=False)
    print(f"\nSaved in {out_dir}: d6w_results.csv, d6w_comparisons.csv, d6w_norm_comparisons.csv, d6w_folds.csv, "
          f"d6w_nan_share.csv, d6w_predictions.csv ({time.time() - began:.0f} s)")


def clean(out_dir, brain_file, keep_windows=False):
    """Remove the big files that the next job computes again, so that `habs get` (25 MB limit) can work."""
    out_dir = Path(out_dir)
    if not keep_windows and brain_file is not None and Path(brain_file).is_file():
        Path(brain_file).unlink()
    if (out_dir / "features").is_dir():
        shutil.rmtree(out_dir / "features")  # the per-participant feature tables; d6_features.csv has them all
    size = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / 1e6
    print(f"Big files removed (EEG numbers of the windows unless kept, per-participant features). out_dir now: {size:.1f} MB.",
          flush=True)


def run_in_job(out_dir, brain_file, keep_windows=False):
    """process.py, JOB = "windows_models", after d6_features.csv and d6w_brain.npy are written. Never raises."""
    out_dir = Path(out_dir)
    if brain_file is None:
        print("Part 1 not run: no file of window numbers (see the messages above). The features are kept.", flush=True)
        return
    try:
        print("\n=== Part 1: windows and normalisation ===", flush=True)
        run(out_dir / "d6_features.csv", brain_file, out_dir)
        clean(out_dir, brain_file, keep_windows)
    except (Exception, SystemExit):  # SystemExit: load() stops itself if the files do not go together
        traceback.print_exc()
        print("Part 1 failed. The features and the window numbers are kept.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, default=Path("out") / "d6_features.csv")
    parser.add_argument("--brain", type=Path, default=Path("out") / "d6w_brain.npy")
    parser.add_argument("--out-dir", type=Path, default=Path("out"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        run(args.features, args.brain, args.out_dir, args.folds, args.n_boot, args.seed)
    except ValueError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
