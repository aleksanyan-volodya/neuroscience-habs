"""D6 task T1: bootstrap p-values and Holm correction for the two main comparisons.

Reads the out-of-fold predictions saved by d6c_models.py (no model is fitted here, no job needed).

Main comparisons (declared before looking at any p-value):
    1. a_both_2 - physio   (EEG band power + physiology, minus physiology alone)
    2. b_both_2 - physio   (EEG tangent space + physiology, minus physiology alone)
All other comparisons are descriptive: interval only, no p-value, no correction.

Method:
- The bootstrap is the one of d6c_models.py: participants are resampled with replacement, R2 is
  recomputed on each resample (n_boot = 2000, seed = 0). The same draws give the intervals and the p-values.
- Two-sided bootstrap p-value of a difference D:
      p = 2 * min( (k_le + 1) / (B + 1), (k_ge + 1) / (B + 1) ), at most 1
  k_le = number of draws with D <= 0, k_ge = number of draws with D >= 0, B = number of draws.
  The "+ 1" means p is never 0: with 2000 draws the smallest p is 2 / 2001, about 0.001.
- Holm correction for 2 tests: sort p1 <= p2; p1_adj = min(1, 2 * p1); p2_adj = max(p1_adj, p2).

Run from the repository root:

    python d6c_holm.py --predictions results/d6c/d6c_predictions.csv --results results/d6c/d6c_results.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ["a_eeg", "physio", "a_both_1", "a_both_2", "b_eeg", "b_both_1", "b_both_2", "video_mean"]
MAIN = [("a_both_2", "physio"), ("b_both_2", "physio")]  # (model, reference): the tests
DESCRIPTIVE = [
    ("a_both_2", "a_eeg"), ("b_both_2", "b_eeg"),
    ("a_both_2", "a_both_1"), ("b_both_2", "b_both_1"),
    ("b_eeg", "a_eeg"), ("b_both_2", "a_both_2"),
]


def r2(y, p):
    return 1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def bootstrap(pred, n_boot, seed):
    """R2 of every model on participants resampled with replacement (same code as d6c_models.bootstrap)."""
    rng = np.random.default_rng(seed)
    ids = pred["participant_id"].unique()
    by = pred.groupby("participant_id")
    stats = pd.DataFrame({"n": by.size(), "sy": by["y"].sum(), "syy": (pred["y"] ** 2).groupby(pred["participant_id"]).sum()})
    for name in MODELS:
        stats[name] = ((pred["y"] - pred[name]) ** 2).groupby(pred["participant_id"]).sum()
    stats = stats.loc[ids].to_numpy()
    draws = np.empty((n_boot, len(MODELS)))
    for b in range(n_boot):
        s = stats[rng.integers(0, len(ids), len(ids))].sum(axis=0)
        total = s[2] - s[1] ** 2 / s[0]  # total sum of squares of y in this resample
        draws[b] = 1.0 - s[3:] / total
    return pd.DataFrame(draws, columns=MODELS)


def interval(values):
    return tuple(np.percentile(values, [2.5, 97.5]))


def bootstrap_p(delta_draws):
    """Two-sided bootstrap p-value, never 0 (see the top of this file)."""
    b = len(delta_draws)
    k_le = int(np.sum(delta_draws <= 0))
    k_ge = int(np.sum(delta_draws >= 0))
    return min(1.0, 2 * min((k_le + 1) / (b + 1), (k_ge + 1) / (b + 1)))


def holm(p_values):
    """Holm adjusted p-values (same order as the input)."""
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))  # never decreases
        adjusted[i] = running
    return adjusted


def compare(pred, draws, model, reference):
    delta = r2(pred["y"].to_numpy(), pred[model].to_numpy()) - r2(pred["y"].to_numpy(), pred[reference].to_numpy())
    d = draws[model] - draws[reference]
    low, high = interval(d)
    return {"comparison": f"{model} - {reference}", "delta_R2": delta, "low": low, "high": high, "p_boot": bootstrap_p(d.to_numpy())}


def check_against_results(pred, draws, results_path):
    """The R2 and the intervals must be the ones of d6c_results.csv (same data, same seed)."""
    saved = pd.read_csv(results_path, index_col=0)
    for name in MODELS:
        own = r2(pred["y"].to_numpy(), pred[name].to_numpy())
        low, high = interval(draws[name])
        assert abs(own - saved.loc[name, "R2"]) < 1e-9, f"R2 differs for {name}"
        assert abs(low - saved.loc[name, "R2_low"]) < 1e-9 and abs(high - saved.loc[name, "R2_high"]) < 1e-9, f"interval differs for {name}"
    print("Check passed: R2 and intervals are identical to d6c_results.csv.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True, help="d6c_results.csv, used only for the check")
    parser.add_argument("--out", type=Path, default=Path("results") / "d6c_holm.csv")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    pred = pd.read_csv(args.predictions)
    draws = bootstrap(pred, args.n_boot, args.seed)
    if args.n_boot == 2000 and args.seed == 0:
        check_against_results(pred, draws, args.results)

    main_rows = pd.DataFrame([compare(pred, draws, m, r) for m, r in MAIN])
    main_rows["p_holm"] = holm(main_rows["p_boot"].to_numpy())
    main_rows["type"] = "test (Holm, 2 tests)"
    other_rows = pd.DataFrame([compare(pred, draws, m, r) for m, r in DESCRIPTIVE])
    other_rows["p_boot"], other_rows["p_holm"], other_rows["type"] = np.nan, np.nan, "descriptive (interval only)"
    table = pd.concat([main_rows, other_rows], ignore_index=True)

    print(f"\n{pred['participant_id'].nunique()} participants, {len(pred)} trials, {args.n_boot} draws, seed {args.seed}")
    print(table.round(4).to_string(index=False))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
