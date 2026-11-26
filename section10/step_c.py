"""Step C (C1-C3) on Clarisa's A4 features: do the signals add up?

C1: each signal's out-of-fold opinion from its A4 ridge (one feature: the A3 window mean,
section10/a4_features.py). C2: every subset of the signals that have an A3 window for the
target, by a second ridge on their opinions, nested (section10/combine.py). C3: each signal
alone, the loss when it is removed, its Shapley value; main test C = all available signals
against the best single one, one-sided, paired participant resamples. No shuffle chance level
for the subsets (intervals only). Folds as in step_a4.py: participant_folds of the
participants with that target, 5, seed 0.
    python -m section10.step_c                discovery
    python -m section10.step_c confirmation   refused until reports/frozen_choices.md exists
Writes results/step_c_<group>.csv, results/step_c_<group>_contributions.csv,
figures/step_c_<group>_subsets.png, and the opinions (they contain ratings) to data/models/.
"""

import sys
from pathlib import Path

import pandas as pd

from section10.a4_features import a4_data
from section10.combine import c_tables, stacked_predictions
from section10.figures import subsets_figure
from section10.models import TARGETS
from splits import participant_folds

ROOT = Path(__file__).resolve().parent.parent


def main(group="discovery"):
    data, features = a4_data(group)
    rows, parts = [], []
    for target in TARGETS:
        columns = features[target]
        trials = data[data[target].notna()].reset_index(drop=True)
        folds = participant_folds(sorted(trials["participant_id"].unique()), 5, seed=0)
        pred = stacked_predictions(trials, {s: [c] for s, c in columns.items()}, target, folds)
        opinions = ROOT / "data" / "models" / f"step_c_opinions_{group}_{target}.csv.gz"
        opinions.parent.mkdir(parents=True, exist_ok=True)
        pred.to_csv(opinions, index=False)
        c_rows, c_parts = c_tables(pred, list(columns))
        rows += [{"target": target} | row for row in c_rows]
        parts += [{"target": target} | part for part in c_parts]
        print(target, parts[-1], flush=True)
    results = pd.DataFrame(rows)
    results.to_csv(ROOT / "results" / f"step_c_{group}.csv", index=False)
    pd.DataFrame(parts).to_csv(ROOT / "results" / f"step_c_{group}_contributions.csv", index=False)
    subsets_figure(results, ROOT / "figures" / f"step_c_{group}_subsets.png")


if __name__ == "__main__":
    main(*sys.argv[1:])
