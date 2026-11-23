"""D6 task T8: the EEG block is the frozen LaBraM embedding (200 numbers per trial). EXPLORATORY.

Same question and same ridge as d6c_models.py. Fitted in ONE platform job (process.py, JOB = "labram_models"):
features (d6_01_features), then the LaBraM embeddings (d6_labram_embeddings), then the models below.
No file of a previous job is needed.

Models (all predict arousal_z, out of fold, on participants the model never saw; same folds for all):
    a_eeg      5 EEG band-power features (as experiment A of d6c_models.py)
    physio     5 physiology features
    a_both_1   a_eeg + physio, one shared penalty
    a_both_2   a_eeg + physio, one penalty per block
    l_eeg      the 200 LaBraM numbers (L = LaBraM; not the "C" of d6c_models.py)
    l_both_1   l_eeg + physio, one shared penalty
    l_both_2   l_eeg + physio, one penalty per block
    video_mean control, no signal
The a_* models are fitted again here so that A and L use EXACTLY the same trials and folds. Their R2 can be
compared with d6c_results.csv: a large difference means the trials are not the same.

Decisions fixed BEFORE any result (24 Nov 2026):
- Trials: in_file, arousal_z known, and an embedding exists (the embedding job drops a window with NaN).
- Folds: GroupKFold(5) over participants. Ridge, penalty grid and inner GroupKFold of d6c_models.py.
- The embedding is z-scored within each participant over all his trials, as the features of A and B
  (no rating is used). --no-zscore skips it (sensitivity run, saved under the prefix d6l_raw).
- The embedding is the mean of the 621 LaBraM tokens (see d6_labram_embeddings.py).
- No p-value and no Holm correction: the two main tests stay those of d6c_holm.py.
  All comparisons below are descriptive (95 % bootstrap interval over participants), status EXPLORATORY.

Outputs in out_dir (prefix d6l, or d6l_raw with --no-zscore):
    d6l_predictions.csv   trial keys, y and the out-of-fold predictions of every model
    d6l_results.csv       R2, its 95 % interval, MAE and RMSE per model
    d6l_comparisons.csv   differences of R2 with their 95 % interval
    d6l_folds.csv         one row per fold: penalties chosen

Run on a computer, from the repository root, with files of earlier jobs:

    python d6l_models.py --features out/d6_features.csv --embeddings out_labram/labram_embeddings.npy \\
        --trials out_labram/labram_trials.csv --out-dir out
"""

import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from d6_02_models import EEG, PHYSIO, TARGET, interval, r2, video_mean_prediction
from d6c_models import INNER_FOLDS, MIN_PARTICIPANTS, TwoBlockRidge, choose, inner_search, penalty_columns

KEY = ["participant_id", "start_marker", "video"]
MODELS = ["a_eeg", "physio", "a_both_1", "a_both_2", "l_eeg", "l_both_1", "l_both_2", "video_mean"]
COMPARISONS = [  # (model, reference); all descriptive
    ("l_both_2", "physio"), ("l_both_2", "l_eeg"), ("l_both_2", "l_both_1"),
    ("l_eeg", "a_eeg"), ("l_both_2", "a_both_2"), ("a_both_2", "physio"),
]


def zscore_by_participant(values, participants):
    """z-score of every column within each participant (ddof 1); NaN if the std is 0 or the participant has one trial.

    Same code as d6b_02_models.zscore_by_participant (copied: that module needs the EEG reading code).
    """
    out = np.full(values.shape, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        for person in np.unique(participants):
            rows = participants == person
            if rows.sum() < 2:
                continue
            std = values[rows].std(axis=0, ddof=1)
            out[rows] = (values[rows] - values[rows].mean(axis=0)) / np.where(std > 0, std, np.nan)
    return out


def build_table(features_path, embeddings_path, trials_path):
    """(table, embeddings): the labelled trials in a file that have an embedding, in the order of the feature table."""
    features = pd.read_csv(features_path)
    missing = [c for c in [TARGET, "in_file", *KEY, *EEG, *PHYSIO] if c not in features.columns]
    if missing:
        raise ValueError(f"Columns not found in {features_path}: {missing}.")
    embeddings = np.load(embeddings_path)
    keys = pd.read_csv(trials_path)
    if len(embeddings) != len(keys):
        raise ValueError(f"{len(embeddings)} embeddings but {len(keys)} trial keys: the two files do not go together.")
    if keys.duplicated(KEY).any():
        raise ValueError("Duplicate trial keys in the embedding trial file.")
    table = features[features["in_file"] & features[TARGET].notna()].reset_index(drop=True)
    joined = table.merge(keys[KEY].assign(_row=np.arange(len(keys))), on=KEY, how="left", validate="one_to_one")
    has = joined["_row"].notna().to_numpy()
    print(f"{len(table)} labelled trials in a file; {int((~has).sum())} without an embedding (dropped); "
          f"{len(embeddings) - int(has.sum())} embeddings without a labelled trial (not used).", flush=True)
    return joined[has].drop(columns="_row").reset_index(drop=True), embeddings[joined.loc[has, "_row"].astype(int).to_numpy()]


def cross_validate(table, embeddings, n_folds):
    """Out-of-fold predictions of every model in MODELS. Returns (predictions, one row per fold)."""
    groups = table["participant_id"].to_numpy()
    y = table[TARGET].to_numpy(dtype=float)
    xp = table[PHYSIO].to_numpy(dtype=float)
    blocks = {"a": table[EEG].to_numpy(dtype=float), "l": embeddings}
    pred = pd.DataFrame({"participant_id": groups, "y": y})
    folds = []
    for fold, (train_idx, test_idx) in enumerate(GroupKFold(n_splits=n_folds).split(table, groups=groups)):
        began = time.time()
        assert set(groups[train_idx]).isdisjoint(groups[test_idx])  # no participant in both
        row = {"fold": fold, "test_participants": ",".join(sorted(set(groups[test_idx]))), "n_test": len(test_idx)}
        for prefix, xe in blocks.items():
            chosen = choose(inner_search(xe[train_idx], xp[train_idx], y[train_idx], groups[train_idx]))
            ridge = TwoBlockRidge(xe[train_idx], xp[train_idx], y[train_idx])
            fits = [(f"{prefix}_eeg", "eeg", "eeg"), (f"{prefix}_both_1", "both", "both_1"), (f"{prefix}_both_2", "both", "both_2")]
            if prefix == "a":  # the physiology model does not depend on the EEG block: fitted once
                fits.append(("physio", "physio", "physio"))
            for name, model, key in fits:
                lam_e, lam_p = chosen[key]
                pred.loc[test_idx, name] = ridge.predict(xe[test_idx], xp[test_idx], model, lam_e, lam_p)
                row.update(penalty_columns(name, lam_e, lam_p))
        pred.loc[test_idx, "video_mean"], row["video_known_share"] = video_mean_prediction(table.iloc[train_idx], table.iloc[test_idx])
        row["seconds"] = round(time.time() - began, 1)
        print(f"fold {fold + 1}/{n_folds} done in {row['seconds']} s", flush=True)
        folds.append(row)
    return pred[["participant_id", "y", *MODELS]], pd.DataFrame(folds)


def bootstrap(pred, models, n_boot, seed):
    """R2 of every model on participants resampled with replacement (the same draws as d6c_models.bootstrap)."""
    rng = np.random.default_rng(seed)
    ids = pred["participant_id"].unique()
    by = pred.groupby("participant_id")
    stats = pd.DataFrame({"n": by.size(), "sy": by["y"].sum(), "syy": (pred["y"] ** 2).groupby(pred["participant_id"]).sum()})
    for name in models:
        stats[name] = ((pred["y"] - pred[name]) ** 2).groupby(pred["participant_id"]).sum()
    stats = stats.loc[ids].to_numpy()
    draws = np.empty((n_boot, len(models)))
    for b in range(n_boot):
        s = stats[rng.integers(0, len(ids), len(ids))].sum(axis=0)
        total = s[2] - s[1] ** 2 / s[0]
        draws[b] = 1.0 - s[3:] / total
    return pd.DataFrame(draws, columns=models)


def metrics(pred, draws):
    rows = []
    for name in draws.columns:
        err = pred["y"] - pred[name]
        low, high = interval(draws[name])
        rows.append({"model": name, "R2": r2(pred["y"].to_numpy(), pred[name].to_numpy()), "R2_low": low, "R2_high": high,
                     "MAE": err.abs().mean(), "RMSE": float(np.sqrt((err ** 2).mean()))})
    return pd.DataFrame(rows).set_index("model")


def comparisons(result, draws):
    rows = []
    for model, reference in COMPARISONS:
        low, high = interval(draws[model] - draws[reference])
        rows.append({"comparison": f"{model} - {reference}", "delta_R2": result.loc[model, "R2"] - result.loc[reference, "R2"],
                     "low": low, "high": high, "status": "EXPLORATORY, descriptive"})
    return pd.DataFrame(rows)


def run(features_path, embeddings_path, trials_path, out_dir, folds=5, n_boot=2000, seed=0, zscore=True):
    began = time.time()
    table, embeddings = build_table(features_path, embeddings_path, trials_path)
    n_people = table["participant_id"].nunique()
    if n_people < max(folds, MIN_PARTICIPANTS):
        raise ValueError(f"Only {n_people} participants for {folds} outer and {INNER_FOLDS} inner folds: too few.")
    if zscore:
        embeddings = zscore_by_participant(embeddings, table["participant_id"].to_numpy())
    print(f"{len(table)} trials, {n_people} participants, embedding z-scored within participant: {zscore}. "
          f"(Experiment C of 23 Nov used 17114 trials, 259 participants.)", flush=True)

    pred, fold_table = cross_validate(table, embeddings, folds)
    draws = bootstrap(pred, MODELS, n_boot, seed)
    result = metrics(pred, draws)
    compared = comparisons(result, draws)

    print("\nOut-of-fold results (R2 interval: 95 % bootstrap over participants). EXPLORATORY.", flush=True)
    print(result.round(4).to_string(), flush=True)
    print("\nDifferences of R2 (95 % interval), descriptive:", flush=True)
    print(compared.drop(columns="status").round(4).to_string(index=False), flush=True)

    prefix = "d6l" if zscore else "d6l_raw"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat([table[KEY].reset_index(drop=True), pred.drop(columns="participant_id")], axis=1).to_csv(
        out_dir / f"{prefix}_predictions.csv", index=False)
    result.to_csv(out_dir / f"{prefix}_results.csv")
    compared.to_csv(out_dir / f"{prefix}_comparisons.csv", index=False)
    fold_table.to_csv(out_dir / f"{prefix}_folds.csv", index=False)
    print(f"\nSaved four {prefix}_*.csv files in {out_dir} ({time.time() - began:.0f} s)", flush=True)


def run_in_job(data_dir, out_dir, time_left_s):
    """process.py, JOB = "labram_models", after d6_features.csv is written: embeddings, then models. Never raises."""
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
                  f"{list(incomplete['participant_id'])[:10]}. The embeddings are kept.", flush=True)
            return
        print("\n=== T8 models (LaBraM) ===", flush=True)
        run(out_dir / "d6_features.csv", embedding_dir / "labram_embeddings.npy", embedding_dir / "labram_trials.csv", out_dir)
    except (Exception, SystemExit):
        traceback.print_exc()
        print("The T8 models failed. The features and the embeddings are kept.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, default=Path("out") / "d6_features.csv")
    parser.add_argument("--embeddings", type=Path, default=Path("out_labram") / "labram_embeddings.npy")
    parser.add_argument("--trials", type=Path, default=Path("out_labram") / "labram_trials.csv")
    parser.add_argument("--out-dir", type=Path, default=Path("out"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-zscore", action="store_true", help="sensitivity run: the embedding is not z-scored within participant")
    args = parser.parse_args()
    try:
        run(args.features, args.embeddings, args.trials, args.out_dir, args.folds, args.n_boot, args.seed, not args.no_zscore)
    except ValueError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
