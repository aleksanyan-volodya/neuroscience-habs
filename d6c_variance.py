"""D6 task T2: variance partition of the out-of-fold R2, with bootstrap intervals.

Reads the out-of-fold predictions saved by d6c_models.py (no model is fitted here, no job needed).
Uses the same bootstrap as d6c_holm.py and d6c_models.py (participants resampled, 2000 draws, seed 0).

For each experiment, with E = EEG model, P = physiology model, F = fusion model (one penalty per block):
    unique_EEG     = R2(F) - R2(P)           what the EEG adds to the physiology
    unique_physio  = R2(F) - R2(E)           what the physiology adds to the EEG
    shared         = R2(E) + R2(P) - R2(F)   what both models explain in common
    unique_EEG + unique_physio + shared = R2(F)

Experiment A: E = a_eeg, F = a_both_2.   Experiment B: E = b_eeg, F = b_both_2.   P = physio in both.

Reading rules:
- These are cross-validated R2, so a part can be negative (a negative part is estimation noise, not a real
  negative amount of information). An interval that contains 0 means "not clearly different from 0".
- This is a descriptive decomposition of predictions of linear models. It does not say that the signals
  "contain" or "do not contain" information. The study is EXPLORATORY.

Run from the repository root:

    python d6c_variance.py --predictions results/d6c/d6c_predictions.csv
"""

import argparse
from pathlib import Path

import pandas as pd

from d6c_holm import bootstrap, interval, r2

EXPERIMENTS = {"A": ("a_eeg", "physio", "a_both_2"), "B": ("b_eeg", "physio", "b_both_2")}
PARTS = ["unique_EEG", "unique_physio", "shared"]


def partition(r2_eeg, r2_physio, r2_fusion):
    """The three parts from three R2 values (numbers or arrays)."""
    return {
        "unique_EEG": r2_fusion - r2_physio,
        "unique_physio": r2_fusion - r2_eeg,
        "shared": r2_eeg + r2_physio - r2_fusion,
    }


def partition_table(pred, draws):
    """One row per experiment and per part: value on the real data, 95 % bootstrap interval."""
    rows = []
    y = pred["y"].to_numpy()
    for experiment, (eeg, physio, fusion) in EXPERIMENTS.items():
        real = partition(r2(y, pred[eeg].to_numpy()), r2(y, pred[physio].to_numpy()), r2(y, pred[fusion].to_numpy()))
        boot = partition(draws[eeg], draws[physio], draws[fusion])  # the parts in every draw
        for part in PARTS:
            low, high = interval(boot[part])
            rows.append({"experiment": experiment, "part": part, "R2_part": real[part], "low": low, "high": high})
        rows.append({"experiment": experiment, "part": "total (R2 of fusion)", "R2_part": r2(y, pred[fusion].to_numpy()),
                     "low": interval(draws[fusion])[0], "high": interval(draws[fusion])[1]})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results") / "d6c_variance.csv")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    pred = pd.read_csv(args.predictions)
    draws = bootstrap(pred, args.n_boot, args.seed)
    table = partition_table(pred, draws)

    print(f"{pred['participant_id'].nunique()} participants, {len(pred)} trials, {args.n_boot} draws, seed {args.seed}")
    print(table.round(4).to_string(index=False))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
