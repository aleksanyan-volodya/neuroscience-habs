"""D6 experiment E1: ridge on the 310 EEG numbers (62 channels x 5 bands), alone and fused with physiology.

Question of E1-E3: is the low R2 of the EEG due to its representation (5 features) or to the
model (ridge)? E1 changes the representation and keeps the model: the same ridge as the earlier
experiments, on the 310 numbers of d6e_features.py instead of the 5 EEG features of d6_01_features.py.
E2 (kernel model) and E3 (XGBoost) will change the model on the same 310 numbers.

The three blocks of the question (EEG, physiology, fusion) are all fitted here, on each target
(t1 and t2, see d6e_common.py). They are the models of experiment C (d6c_models.py), with the 310 numbers:
    ref_eeg      Reference: the 5 EEG features of experiment A + ridge (a_eeg of experiment C)
    physio       the 5 physiology features + ridge (physio of experiment C)
    ref_both_2   Reference: the 5 EEG features + physiology, one penalty per block (a_both_2 of experiment C)
    e1           the 310 numbers + ridge
    e1_both_1    the 310 numbers + physiology, one shared penalty
    e1_both_2    the 310 numbers + physiology, one penalty per block
    video_mean   control, no signal: mean target of the same video in the training trials

Protocol: exactly the one of d6c_models.py (its inner_search, choose and TwoBlockRidge are used as they are):
- outer GroupKFold, 5 folds, groups = participants: a test fold holds participants the model never saw;
- the ridge penalties are chosen by an INNER GroupKFold (5 folds) over the training participants, on the
  grid of 37 penalties (d6c_models.PENALTIES), the pair (or the single penalty) with the smallest summed
  squared error; the fusion "_2" has one penalty per block, the fusion "_1" one shared penalty;
- on each training set, NaN -> median, then mean and standard deviation of each column, from the training
  rows only (d6c_models.Prep); y is centred on its training mean; the intercept is not penalised;
- nothing is adjusted on the test fold. The target t2 uses the training ratings only (d6e_common.target_t2);
- R2 on all out-of-fold predictions together; 95 % interval: bootstrap over participants (2 000 draws).

Checks with the same trials and the same folds as experiment C (results of the jobs of 23 and 24 Nov 2026,
target t1) [to check at the next job]: ref_eeg 0.0029, physio 0.0176, ref_both_2 0.0206, video_mean 0.3316.
The first run of E1 (ridge on the 310 numbers only) gave e1 = 0.0093 on t1 and 0.0091 on t2.

Descriptive only: R2 with its interval, and the differences below with their interval. No p-value,
no Holm (decided 24 Nov 2026). Status: EXPLORATORY. The differences are:
    e1 - ref_eeg            a richer EEG representation, alone
    e1_both_2 - ref_both_2  a richer EEG representation, in the fusion
    e1_both_2 - physio      does the 310-number EEG add to physiology?
    e1_both_2 - e1          does physiology add to the 310-number EEG?
    e1_both_2 - e1_both_1   one penalty per block against one shared penalty

Limits (see d6e_features.py and d6e_common.py): the 310 numbers are z-scored within each participant over
all his trials, those of the test fold included (no rating used); t1 uses the mean and standard deviation
of all ratings of a participant; one person can have several participant ids.

Run from the repository root, after d6_01_features.py and d6e_features.py:

    python d6e1_models.py --features out/d6_features.csv --eeg310 out/d6e_eeg310.npy --out-dir out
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

from d6_02_models import EEG, PHYSIO
from d6c_models import (INNER_FOLDS, MIN_PARTICIPANTS, PENALTIES, TwoBlockRidge, choose, inner_search,
                        penalty_columns)
from d6e_common import (TARGET_KEYS, TARGET_LABELS, difference, fold_targets, load, score,
                        video_mean_prediction)

# (EEG block, name of the model, mode of TwoBlockRidge, key of d6c_models.choose)
SPECS = [
    ("ref", "ref_eeg", "eeg", "eeg"),
    ("ref", "physio", "physio", "physio"),
    ("ref", "ref_both_2", "both", "both_2"),
    ("e1", "e1", "eeg", "eeg"),
    ("e1", "e1_both_1", "both", "both_1"),
    ("e1", "e1_both_2", "both", "both_2"),
]
MODELS = [name for _, name, _, _ in SPECS] + ["video_mean"]
COMPARISONS = [  # (model, reference), descriptive
    ("e1", "ref_eeg"),
    ("e1_both_2", "ref_both_2"),
    ("e1_both_2", "physio"),
    ("e1_both_2", "e1"),
    ("e1_both_2", "e1_both_1"),
]


def cross_validate(table, eeg310, n_folds):
    """Out-of-fold predictions of every model on every target.

    Returns ({target: predictions}, one row per fold and target). predictions has the columns
    participant_id, y (the target of that fold) and one column per model.
    """
    groups = table["participant_id"].to_numpy()
    videos = table["video"].to_numpy()
    blocks = {"ref": table[EEG].to_numpy(dtype=float), "e1": eeg310}  # the two EEG blocks
    xp = table[PHYSIO].to_numpy(dtype=float)  # the physiology block, the same for all fusions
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
            for block, xe in blocks.items():
                # one inner search gives the penalties of the three models of this block (and of physio)
                chosen = choose(inner_search(xe[train_idx], xp[train_idx], y_train, groups[train_idx]))
                ridge = TwoBlockRidge(xe[train_idx], xp[train_idx], y_train)
                for spec_block, name, mode, key in SPECS:
                    if spec_block != block:
                        continue
                    lam_e, lam_p = chosen[key]
                    pred[t].loc[test_idx, name] = ridge.predict(xe[test_idx], xp[test_idx], mode, lam_e, lam_p)
                    row.update(penalty_columns(name, lam_e, lam_p))
            pred[t].loc[test_idx, "video_mean"], row["video_known_share"] = video_mean_prediction(
                videos[train_idx], y_train, videos[test_idx])
            row["seconds"] = round(time.time() - began, 1)
            print(f"fold {fold + 1}/{n_folds}, target {t}: {row['seconds']} s", flush=True)
            folds.append(row)
    return pred, pd.DataFrame(folds)


def report(target, result, draws, fold_table):
    print(f"\n=== Target {target}: {TARGET_LABELS[target]} ===")
    rows = fold_table[fold_table["target"] == target]
    lam_columns = [c for c in fold_table.columns if c.startswith("lam_")]
    print("Penalties chosen by the inner folds, one row per fold (lam_eeg_<model>, lam_physio_<model>):")
    print(rows[["fold", "n_test", *lam_columns]].dropna(axis=1, how="all").round(1).to_string(index=False))
    values = rows[lam_columns].to_numpy(dtype=float)
    if np.any(np.isin(values[np.isfinite(values)], [PENALTIES.min(), PENALTIES.max()])):
        print(f"Note: a penalty is at the edge of the grid ({PENALTIES.min():g} or {PENALTIES.max():g}).")
    print("Out-of-fold results (R2 interval: 95 % bootstrap over participants):")
    print(result.round(4).to_string())
    for model, reference in COMPARISONS:
        d = difference(result, draws, model, reference)
        print(f"{d['comparison']}: {d['delta_R2']:+.4f}, 95 % interval [{d['low']:+.4f}, {d['high']:+.4f}]")


def run(features_path, eeg310_path, out_dir, folds=5, n_boot=2000, seed=0):
    """Fit and score the models on both targets, print the report and save the four result files."""
    began = time.time()
    table, eeg310 = load(features_path, eeg310_path)
    n_people = table["participant_id"].nunique()
    if n_people < max(folds, MIN_PARTICIPANTS):
        raise ValueError(f"Only {n_people} participants for {folds} outer and {INNER_FOLDS} inner folds: too few.")
    print(f"{len(table)} trials, {n_people} participants, {folds} outer x {INNER_FOLDS} inner folds, "
          f"{eeg310.shape[1]} numbers per trial, {len(PENALTIES)} penalties per block "
          f"({PENALTIES.min():g} to {PENALTIES.max():g})")

    pred, fold_table = cross_validate(table, eeg310, folds)
    results, comparisons = [], []
    for t in TARGET_KEYS:
        result, draws = score(pred[t], MODELS, n_boot, seed)
        report(t, result, draws, fold_table)
        results.append(result.reset_index().assign(target=t))
        comparisons.append(pd.DataFrame([difference(result, draws, m, r) for m, r in COMPARISONS]).assign(target=t))
    if n_people < 20:
        print(f"Warning: {n_people} participants only. Use this to test the pipeline, not to conclude.")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(results, ignore_index=True).to_csv(out_dir / "d6e1_results.csv", index=False)
    pd.concat(comparisons, ignore_index=True).to_csv(out_dir / "d6e1_comparisons.csv", index=False)
    fold_table.to_csv(out_dir / "d6e1_folds.csv", index=False)
    keys = table[["participant_id", "start_marker", "video"]]  # the trial keys, to join with E2 and E3
    both = pd.concat([keys, *[pred[t].drop(columns="participant_id").add_suffix(f"_{t}") for t in TARGET_KEYS]], axis=1)
    both.to_csv(out_dir / "d6e1_predictions.csv", index=False)
    print(f"\nSaved in {out_dir}: d6e1_results.csv, d6e1_comparisons.csv, d6e1_folds.csv, d6e1_predictions.csv "
          f"({time.time() - began:.0f} s)")


def clean(out_dir, eeg310_file, keep_eeg310=False):
    """Remove the big files that the next job computes again, so that `habs get` (25 MB limit) can work."""
    out_dir = Path(out_dir)
    if not keep_eeg310 and eeg310_file is not None and Path(eeg310_file).is_file():
        Path(eeg310_file).unlink()
    if (out_dir / "features").is_dir():
        shutil.rmtree(out_dir / "features")  # the per-participant feature tables; d6_features.csv has them all
    size = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / 1e6
    print(f"Big files removed (310 numbers unless kept, per-participant features). out_dir now: {size:.1f} MB.", flush=True)


def run_in_job(out_dir, eeg310_file, keep_eeg310=False):
    """process.py, JOB = "e1_models", after d6_features.csv and d6e_eeg310.npy are written. Never raises."""
    out_dir = Path(out_dir)
    if eeg310_file is None:
        print("E1 not run: no file of 310 numbers (see the messages above). The features are kept.", flush=True)
        return
    try:
        print("\n=== Experiment E1 ===", flush=True)
        run(out_dir / "d6_features.csv", eeg310_file, out_dir)
        clean(out_dir, eeg310_file, keep_eeg310)
    except (Exception, SystemExit):  # SystemExit: load() stops itself if the two files do not go together
        traceback.print_exc()
        print("E1 failed. The features and the 310 numbers are kept.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, default=Path("out") / "d6_features.csv")
    parser.add_argument("--eeg310", type=Path, default=Path("out") / "d6e_eeg310.npy")
    parser.add_argument("--out-dir", type=Path, default=Path("out"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        run(args.features, args.eeg310, args.out_dir, args.folds, args.n_boot, args.seed)
    except ValueError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
