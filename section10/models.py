"""Each signal alone (A4) with negative controls (b) and (c), then the signals together (C1-C3).

Same script for discovery now and confirmation after the freeze, nothing else changes:
    python -m section10.models                  discovery
    python -m section10.models confirmation     refused until reports/frozen_choices.md exists
Rules: reports/evaluation_rules.md. Features fixed before any result (freeze draft, part 3):
EEG = band power per channel, early and late; body signals = early and late minus pre.
Targets: arousal (main) and valence, z-scored within participant. Unseen participants only.
Writes results/models_<group>*.csv, figures/models_<group>*.png, and the per-trial
opinions (C1, they contain ratings) to data/models/.
"""

import re
import sys
from pathlib import Path

import pandas as pd

from baselines import video_mean
from evaluate import chance_columns, evaluate, interval, scores
from feature_table import FOLDERS, JOIN_KEY, load_feature_table
from section10.combine import all_against_best, contributions, resampled_r, stacked_predictions, subsets, summary
from section10.ridge import ridge_chance, ridge_on
from splits import participant_folds, participants
from trials import load_trials

ROOT = Path(__file__).resolve().parent.parent
TARGETS = {"arousal_z": "rating_arousal", "valence_z": "rating_valence"}  # main, secondary
SIGNALS = ["EEG", "ECG", "Resp", "GSR"]
BODY = {"ECG": ["heart_rate"], "Resp": ["breath_rate", "breath_depth"], "GSR": ["skin_level", "skin_fast"]}
SETS = ["main", "control (b) pre-video only", "control (c) trial n+1"]


def zscore(values, groups):
    """Z-score inside each group; a constant group gives NaN, not inf."""
    by = values.groupby(groups, dropna=False)
    std = by.transform("std")
    return (values - by.transform("mean")) / std.where(std > 0)


def signal_features(table, windows):
    """{signal: DataFrame} of raw features. Body signals: window minus pre, or pre itself."""
    eeg = [c for c in table if re.fullmatch(rf"eeg_(theta|alpha|beta)_[^_]+_({'|'.join(windows)})", c)]
    out = {"EEG": table[eeg]}
    for signal, curves in BODY.items():
        out[signal] = pd.DataFrame({f"{c}_{w}": table[f"{c}_{w}"] - (0 if w == "pre" else table[f"{c}_pre"])
                                    for c in curves for w in windows})
    return out


def model_trials(group="discovery"):
    """Kept trials with targets and features, {(set, signal): columns}, and the drop counts.

    Kept: a released recording at 1 kHz and an arousal rating. Features are
    z-scored within participant-day; set (c) gives each trial the features of the
    next kept trial of the same recording (NaN for the last one).
    """
    labels = load_trials(group)
    labels[list(TARGETS)] = zscore(labels[list(TARGETS.values())], labels["participant_id"]).to_numpy()
    table = load_feature_table(ROOT / "data" / "features" / FOLDERS[group])
    trials = table.merge(labels, on=JOIN_KEY, suffixes=("", "_labels"), validate="one_to_one")
    drops = {"labelled trials": len(labels), "in feature table": len(trials)}
    trials = trials[trials["has_recording"]]
    drops["with a recording"] = len(trials)
    trials = trials[trials["not_1khz"] == False]  # noqa: E712 (column holds bools)
    drops["recording at 1 kHz"] = len(trials)
    trials = trials[trials["arousal_z"].notna()].sort_values(["participant_id", "recording_day", "onset_s"])
    trials = trials.reset_index(drop=True)
    drops["with an arousal rating (kept)"] = len(trials)
    drops["with a valence rating"] = int(trials["valence_z"].notna().sum())

    session = [trials["participant_id"], trials["recording_day"]]
    main, pre = signal_features(trials, ["early", "late"]), signal_features(trials, ["pre"])
    columns, parts = {}, []
    for signal in SIGNALS:
        z_main = zscore(main[signal], session)
        for name, values in zip(SETS, [z_main, zscore(pre[signal], session),
                                       z_main.groupby(session).shift(-1)]):
            values = values.add_prefix(f"{name}|")
            columns[(name, signal)] = list(values.columns)
            parts.append(values)
    has_next = (trials.groupby(session).cumcount(ascending=False) > 0).rename("has_next")
    drops["with a next trial in the recording (control c)"] = int(has_next.sum())
    trials = pd.concat([trials[["participant_id", "video", "cohort"] + list(TARGETS)], has_next] + parts, axis=1)
    return trials, columns, drops


def signal_rows(trials, columns, target, folds):
    """Baseline (c), then A4 and controls (b), (c): each signal alone, chance from 1,000 shuffles."""
    rows = [{"analysis": "baseline (c) video mean"} | evaluate(trials, video_mean, target, folds)]
    for name in SETS:
        for signal in SIGNALS:
            cols = columns[(name, signal)]
            keep = trials["has_next"] if name == SETS[2] else trials[target].notna()
            data = trials.loc[keep, ["participant_id", "video", target] + cols].reset_index(drop=True)
            row = evaluate(data, ridge_on(cols), target, folds, with_chance=False)
            row |= chance_columns(row, ridge_chance(data, cols, target, folds))
            rows.append({"analysis": "A4" if name == "main" else name, "signal": signal,
                         "n_features": len(cols)} | row)
            print(target, rows[-1]["analysis"], signal, round(row["r_within"], 3), row["r_within_p"], flush=True)
    return rows


def combination_rows(trials, columns, target, folds, group):
    """C2 (15 subsets, no chance level: intervals only), C3 and main test C; saves the C1 opinions."""
    main = {signal: columns[("main", signal)] for signal in SIGNALS}
    pred = stacked_predictions(trials, main, target, folds)
    opinions = ROOT / "data" / "models" / f"opinions_{group}_{target}.csv.gz"
    opinions.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(opinions, index=False)
    rows = [{"analysis": "C2 subset", "signal": name, "n_features": name.count("+") + 1}
            | scores(pred, "y", name) | interval(pred, "y", name) for name in subsets(SIGNALS)]
    r = resampled_r(pred, subsets(SIGNALS))
    parts = [{"signal": s, "measure": m} | summary(values[m])
             for s, values in contributions(r, SIGNALS).items() for m in values]
    parts.append({"signal": "all against best single", "measure": "r_within difference"}
                 | all_against_best(r, SIGNALS))
    return rows, parts


def main(group="discovery"):
    trials, columns, drops = model_trials(group)
    folds = participant_folds(participants(group), 5, seed=0)
    rows, parts = [], []
    for target in TARGETS:
        rows += [{"target": target} | row for row in signal_rows(trials, columns, target, folds)]
        c_rows, c_parts = combination_rows(trials, columns, target, folds, group)
        rows += [{"target": target} | row for row in c_rows]
        parts += [{"target": target} | part for part in c_parts]
    out = ROOT / "results"
    pd.DataFrame(rows).to_csv(out / f"models_{group}.csv", index=False)
    pd.DataFrame(parts).to_csv(out / f"models_{group}_contributions.csv", index=False)
    pd.Series(drops, name="trials").rename_axis("step").to_csv(out / f"models_{group}_drops.csv")


if __name__ == "__main__":
    main(*sys.argv[1:])
