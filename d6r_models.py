"""D6 task T6: ridge on the RESIDUAL after video_mean. EXPLORATORY.

Question: when the signals predict arousal_z, do they only see WHICH video is played (the part that
video_mean already gives), or also how THIS person reacts to the video?

    residual = arousal_z - video_mean
    video_mean = mean arousal_z of the same video over OTHER participants (never the person himself)

Interpretation rule, written and validated BEFORE any result (24 Nov 2026):
- R2 on the residual with a 95 % interval above 0 -> the signals also carry the person's own reaction.
- Otherwise (R2 near 0, or interval with 0) -> no clear sign beyond the type of video.
The same rule for every model (physio, a_*, b_*, l_*).

No leak of a rating into its own target (tests/test_d6r_models.py checks it):
- Test participants (outer fold): video_mean from the training participants of the outer fold only
  (d6_02_models.video_mean_prediction, as in d6c_models.py).
- Training rows: video_mean leave-one-participant-out: the mean of the same video over the OTHER
  training participants. If no other training participant saw the video: the mean of all the trials
  of the other training participants.
- The same rule inside every inner fold (the inner validation participants play the role of the test).

Models (same ridge, penalty grid, inner GroupKFold and outer folds as d6c_models.py and d6l_models.py):
    physio, a_eeg, a_both_1, a_both_2       5 physiology / 5 EEG band-power features
    b_eeg, b_both_1, b_both_2               EEG tangent space (only with the covariance matrices)
    l_eeg, l_both_1, l_both_2               LaBraM embedding (z-scored within participant, as in T8)

The same job also gives the p-value of l_both_2 - physio on arousal_z itself (task T8 again, same trials),
and the Holm correction for 3 tests: a_both_2 - physio, b_both_2 - physio (raw p-values of d6c_holm.py,
23 Nov 2026) and l_both_2 - physio (ADDED AFTER the T8 results; written as such in the report).

Outputs in out_dir:
    d6r_predictions.csv   trial keys, residual target, video_mean and the out-of-fold predictions
    d6r_results.csv       R2 on the residual, 95 % interval, reading of the rule
    d6r_comparisons.csv   differences of R2 on the residual (descriptive)
    d6r_folds.csv         penalties chosen per fold
    d6r_holm.csv          the 3 tests on arousal_z with Holm

Run on a computer, from the repository root, with the files of earlier jobs:

    python d6r_models.py --features out/d6_features.csv --covariances out/d6b_covariances.npy \\
        --embeddings out/labram/labram_embeddings.npy --trials out/labram/labram_trials.csv --out-dir out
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

from d6_02_models import EEG, PHYSIO, TARGET, interval, r2, video_mean_prediction
from d6c_holm import bootstrap_p, holm
from d6c_models import (INNER_FOLDS, INNER_TANGENT_REFIT, MIN_PARTICIPANTS, TwoBlockRidge, choose, penalty_columns,
                        tangent)

KEY = ["participant_id", "start_marker", "video"]
# Raw (not corrected) p-values of the two main tests, from results/d6c_holm.csv (job of 23 Nov 2026, same trials).
P_RAW_D6C = {"a_both_2 - physio": 0.0029985007496251873, "b_both_2 - physio": 0.14792603698150925}
COMPARISONS = [  # (model, reference) on the residual; descriptive
    ("a_both_2", "physio"), ("b_both_2", "physio"), ("l_both_2", "physio"), ("l_eeg", "a_eeg"),
]


# ---------------------------------------------------------------- video_mean without the person himself

def video_mean_lopo(participants, videos, y):
    """For every row: mean y of the same video over the OTHER participants (leave one participant out).

    If no other participant has this video: mean y of all the rows of the other participants.
    """
    df = pd.DataFrame({"p": np.asarray(participants), "v": np.asarray(videos), "y": np.asarray(y, dtype=float)})
    sum_v = df.groupby("v")["y"].transform("sum")
    n_v = df.groupby("v")["y"].transform("size")
    sum_vp = df.groupby(["v", "p"])["y"].transform("sum")
    n_vp = df.groupby(["v", "p"])["y"].transform("size")
    sum_p = df.groupby("p")["y"].transform("sum")
    n_p = df.groupby("p")["y"].transform("size")
    others_n = (n_v - n_vp).to_numpy(dtype=float)
    fallback_n = (len(df) - n_p).to_numpy(dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        same_video = (sum_v - sum_vp).to_numpy() / others_n
        fallback = (df["y"].sum() - sum_p).to_numpy() / fallback_n
    return np.where(others_n > 0, same_video, fallback)


def residual_targets(train, test):
    """(residual of the training rows, residual of the test rows, video_mean of the test rows).

    train, test: tables with participant_id, video and TARGET. The test residual uses the training rows only;
    the training residual uses the OTHER training participants only.
    """
    vm_train = video_mean_lopo(train["participant_id"], train["video"], train[TARGET])
    vm_test, _ = video_mean_prediction(train, test)
    return train[TARGET].to_numpy(dtype=float) - vm_train, test[TARGET].to_numpy(dtype=float) - vm_test, vm_test


# ---------------------------------------------------------------- ridge on the residual

def inner_search_residual(table, xe, xp, covs=None):
    """Summed validation errors over the inner GroupKFold, the residual recomputed inside every inner fold.

    table: the outer training rows (participant_id, video, TARGET). xe, xp: their EEG and physiology blocks.
    covs: experiment B (the tangent space is computed here, as in d6c_models.inner_search).
    """
    groups = table["participant_id"].to_numpy()
    total = None
    for fit_idx, val_idx in GroupKFold(n_splits=INNER_FOLDS).split(xp, groups=groups):
        assert set(groups[fit_idx]).isdisjoint(groups[val_idx])
        r_fit, r_val, _ = residual_targets(table.iloc[fit_idx], table.iloc[val_idx])
        if covs is not None and INNER_TANGENT_REFIT:
            xe_fit, xe_val = tangent(covs[fit_idx], [covs[fit_idx], covs[val_idx]], [groups[fit_idx], groups[val_idx]])
        else:
            xe_fit, xe_val = xe[fit_idx], xe[val_idx]
        grids = TwoBlockRidge(xe_fit, xp[fit_idx], r_fit).sse_grids(xe_val, xp[val_idx], r_val)
        total = grids if total is None else {k: total[k] + grids[k] for k in total}
    return total


def models(blocks):
    names = ["physio"]
    for prefix in blocks:
        names += [f"{prefix}_eeg", f"{prefix}_both_1", f"{prefix}_both_2"]
    return names


def cross_validate(table, blocks, n_folds, covs=None):
    """Out-of-fold predictions of the residual. blocks: {"a": array, "l": array}; "b" uses covs (tangent space).

    Returns (predictions, one row per fold). The column "y" of the predictions is the residual target.
    """
    groups = table["participant_id"].to_numpy()
    xp = table[PHYSIO].to_numpy(dtype=float)
    names = models([*blocks, *(["b"] if covs is not None else [])])
    pred = pd.DataFrame({"participant_id": groups, "y": np.nan, "video_mean": np.nan})
    folds = []
    for fold, (train_idx, test_idx) in enumerate(GroupKFold(n_splits=n_folds).split(table, groups=groups)):
        began = time.time()
        assert set(groups[train_idx]).isdisjoint(groups[test_idx])  # no participant in both
        train, test = table.iloc[train_idx], table.iloc[test_idx]
        r_train, r_test, vm_test = residual_targets(train, test)
        pred.loc[test_idx, "y"], pred.loc[test_idx, "video_mean"] = r_test, vm_test
        row = {"fold": fold, "test_participants": ",".join(sorted(set(groups[test_idx]))), "n_test": len(test_idx)}

        todo = [(prefix, xe[train_idx], xe[test_idx], None) for prefix, xe in blocks.items()]
        if covs is not None:  # experiment B: reference point of the tangent space fitted on the outer training rows
            xb_train, xb_test = tangent(covs[train_idx], [covs[train_idx], covs[test_idx]], [groups[train_idx], groups[test_idx]])
            todo.append(("b", xb_train, xb_test, covs[train_idx]))
        for prefix, xe_train, xe_test, covs_train in todo:
            chosen = choose(inner_search_residual(train, xe_train, xp[train_idx], covs_train))
            ridge = TwoBlockRidge(xe_train, xp[train_idx], r_train)
            fits = [(f"{prefix}_eeg", "eeg", "eeg"), (f"{prefix}_both_1", "both", "both_1"), (f"{prefix}_both_2", "both", "both_2")]
            if prefix == "a":  # the physiology model does not depend on the EEG block: fitted once
                fits.append(("physio", "physio", "physio"))
            for name, model, key in fits:
                lam_e, lam_p = chosen[key]
                pred.loc[test_idx, name] = ridge.predict(xe_test, xp[test_idx], model, lam_e, lam_p)
                row.update(penalty_columns(name, lam_e, lam_p))
        row["seconds"] = round(time.time() - began, 1)
        print(f"residual fold {fold + 1}/{n_folds} done in {row['seconds']} s", flush=True)
        folds.append(row)
    return pred[["participant_id", "y", "video_mean", *names]], pd.DataFrame(folds)


# ---------------------------------------------------------------- scores

def bootstrap(pred, names, n_boot, seed):
    """R2 of every model on participants resampled with replacement (same code as d6c_models.bootstrap)."""
    rng = np.random.default_rng(seed)
    ids = pred["participant_id"].unique()
    by = pred.groupby("participant_id")
    stats = pd.DataFrame({"n": by.size(), "sy": by["y"].sum(), "syy": (pred["y"] ** 2).groupby(pred["participant_id"]).sum()})
    for name in names:
        stats[name] = ((pred["y"] - pred[name]) ** 2).groupby(pred["participant_id"]).sum()
    stats = stats.loc[ids].to_numpy()
    draws = np.empty((n_boot, len(names)))
    for b in range(n_boot):
        s = stats[rng.integers(0, len(ids), len(ids))].sum(axis=0)
        draws[b] = 1.0 - s[3:] / (s[2] - s[1] ** 2 / s[0])
    return pd.DataFrame(draws, columns=names)


def reading(low):
    """The rule written before the results (top of this file)."""
    if low > 0:
        return "interval above 0: the signals also carry the person's own reaction"
    return "interval contains 0 or is below: no clear sign beyond the type of video"


def results_table(pred, draws):
    rows = []
    for name in draws.columns:
        low, high = interval(draws[name])
        rows.append({"model": name, "R2_residual": r2(pred["y"].to_numpy(), pred[name].to_numpy()),
                     "low": low, "high": high, "reading": reading(low)})
    return pd.DataFrame(rows).set_index("model")


def comparisons_table(result, draws):
    rows = []
    for model, reference in COMPARISONS:
        if model in draws.columns and reference in draws.columns:
            low, high = interval(draws[model] - draws[reference])
            rows.append({"comparison": f"{model} - {reference}",
                         "delta_R2_residual": result.loc[model, "R2_residual"] - result.loc[reference, "R2_residual"],
                         "low": low, "high": high, "status": "EXPLORATORY, descriptive"})
    return pd.DataFrame(rows)


def holm_table(raw_pred, n_boot, seed):
    """The 3 tests on arousal_z: p of l_both_2 - physio from raw_pred (T8 models), the two others from d6c_holm.csv."""
    from d6l_models import bootstrap as bootstrap_l

    draws = bootstrap_l(raw_pred, ["physio", "l_both_2"], n_boot, seed)
    d = draws["l_both_2"] - draws["physio"]
    low, high = interval(d)
    delta = r2(raw_pred["y"].to_numpy(), raw_pred["l_both_2"].to_numpy()) - r2(raw_pred["y"].to_numpy(), raw_pred["physio"].to_numpy())
    rows = [{"comparison": name, "p_boot": p, "source": "results/d6c_holm.csv (23 Nov 2026), declared before the results"}
            for name, p in P_RAW_D6C.items()]
    rows.append({"comparison": "l_both_2 - physio", "delta_R2": delta, "low": low, "high": high, "p_boot": bootstrap_p(d.to_numpy()),
                 "source": "this job (T8 models again); ADDED AFTER the T8 results"})
    table = pd.DataFrame(rows)
    table["p_holm_3"] = holm(table["p_boot"].to_numpy())
    return table


# ---------------------------------------------------------------- data

def join_embeddings(table, embeddings, keys):
    """Rows of `table` that have an embedding, with their embeddings in the same order."""
    if len(embeddings) != len(keys):
        raise ValueError(f"{len(embeddings)} embeddings but {len(keys)} trial keys: the two files do not go together.")
    if keys.duplicated(KEY).any():
        raise ValueError("Duplicate trial keys in the embedding trial file.")
    joined = table.merge(keys[KEY].assign(_row=np.arange(len(keys))), on=KEY, how="left", validate="one_to_one")
    has = joined["_row"].notna().to_numpy()
    return has, embeddings[joined.loc[has, "_row"].astype(int).to_numpy()]


def load_all(features_path, covariances_path, embeddings_path, trials_path):
    """(table, covs or None, embeddings): labelled trials in a file with an embedding (and a covariance matrix)."""
    from d6l_models import zscore_by_participant

    if covariances_path is not None:
        from d6b_02_models import load

        table, covs = load(features_path, covariances_path)  # trials with a covariance matrix
    else:
        features = pd.read_csv(features_path)
        table, covs = features[features["in_file"] & features[TARGET].notna()].reset_index(drop=True), None
    has, embeddings = join_embeddings(table, np.load(embeddings_path), pd.read_csv(trials_path))
    print(f"{int((~has).sum())} of {len(table)} trials without an embedding (dropped).", flush=True)
    table = table[has].reset_index(drop=True)
    covs = None if covs is None else covs[has]
    embeddings = zscore_by_participant(embeddings, table["participant_id"].to_numpy())  # as in T8
    return table, covs, embeddings


# ---------------------------------------------------------------- run

def run(features_path, covariances_path, embeddings_path, trials_path, out_dir, folds=5, n_boot=2000, seed=0):
    from d6l_models import cross_validate as cross_validate_l

    began = time.time()
    table, covs, embeddings = load_all(features_path, covariances_path, embeddings_path, trials_path)
    n_people = table["participant_id"].nunique()
    if n_people < max(folds, MIN_PARTICIPANTS):
        raise ValueError(f"Only {n_people} participants for {folds} outer and {INNER_FOLDS} inner folds: too few.")
    print(f"{len(table)} trials, {n_people} participants, experiment B: {covs is not None}. "
          f"(Experiments C and T8 used 17114 trials, 259 participants.)", flush=True)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. the 3 tests on arousal_z (T8 models again on these trials, a few seconds)
    print("\n=== Holm, 3 tests on arousal_z ===", flush=True)
    raw_pred, _ = cross_validate_l(table, embeddings, folds)
    for name, expected in [("a_both_2", 0.0206), ("physio", 0.0176), ("l_both_2", 0.0242)]:
        print(f"check {name}: R2 {r2(raw_pred['y'].to_numpy(), raw_pred[name].to_numpy()):.4f} (earlier jobs: {expected})", flush=True)
    holm3 = holm_table(raw_pred, n_boot, seed)
    print(holm3.drop(columns="source").round(4).to_string(index=False), flush=True)
    holm3.to_csv(out_dir / "d6r_holm.csv", index=False)

    # 2. the residual models
    print("\n=== T6: ridge on the residual (arousal_z - video_mean) ===", flush=True)
    blocks = {"a": table[EEG].to_numpy(dtype=float), "l": embeddings}
    pred, fold_table = cross_validate(table, blocks, folds, covs)
    names = [c for c in pred.columns if c not in ("participant_id", "y", "video_mean")]
    draws = bootstrap(pred, names, n_boot, seed)
    result = results_table(pred, draws)
    compared = comparisons_table(result, draws)
    print("\nR2 on the residual, out of fold (95 % bootstrap interval over participants). EXPLORATORY.", flush=True)
    print(result.round(4).to_string(), flush=True)
    print("\nDifferences of R2 on the residual (95 % interval), descriptive:", flush=True)
    print(compared.drop(columns="status").round(4).to_string(index=False), flush=True)

    pd.concat([table[KEY].reset_index(drop=True), pred.drop(columns="participant_id")], axis=1).to_csv(
        out_dir / "d6r_predictions.csv", index=False)
    result.to_csv(out_dir / "d6r_results.csv")
    compared.to_csv(out_dir / "d6r_comparisons.csv", index=False)
    fold_table.to_csv(out_dir / "d6r_folds.csv", index=False)
    print(f"\nSaved five d6r_*.csv files in {out_dir} ({time.time() - began:.0f} s)", flush=True)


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
    """process.py, JOB = "d6_residual", after d6_features.csv (and the covariances) are written. Never raises."""
    from d6_labram_embeddings import run as run_embeddings

    data_dir, out_dir = Path(data_dir), Path(out_dir)
    embedding_dir = out_dir / "labram"
    print(f"\n=== LaBraM embeddings ({time_left_s / 60:.0f} min left in the time budget) ===", flush=True)
    run_embeddings(data_dir, embedding_dir, 0, None, max(time_left_s, 60))
    try:
        progress = pd.read_csv(embedding_dir / "progress.csv")
        incomplete = progress[progress["status"].str.startswith(("ERROR", "NOT STARTED"))]
        if len(incomplete):
            print(f"Models not run: {len(incomplete)} participant(s) without embeddings: "
                  f"{list(incomplete['participant_id'])[:10]}.", flush=True)
            return
        if covariances_file is None:
            print("No covariance matrices: the b_* models are not run.", flush=True)
        run(out_dir / "d6_features.csv", covariances_file, embedding_dir / "labram_embeddings.npy",
            embedding_dir / "labram_trials.csv", out_dir)
        if clean_out:
            clean(out_dir, covariances_file)
    except (Exception, SystemExit):
        traceback.print_exc()
        print("The T6 models failed. The features and the embeddings are kept.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, default=Path("out") / "d6_features.csv")
    parser.add_argument("--covariances", type=Path, default=None, help="d6b_covariances.npy; without it, no b_* model")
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
