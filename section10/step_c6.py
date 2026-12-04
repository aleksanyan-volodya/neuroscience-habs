"""C6: step B meets step C (Selima). C2-C3 again, for the crowd rating and the deviation.

Same pipeline as step B (section10/crowd.py): Clarisa's A4 features, the targets of B1
(crowd = mean z-scored arousal of the fold's training participants, deviation = own - crowd,
videos with at least 20 training raters), and each signal's out-of-fold opinion (C1). Then,
as in C2, a second ridge on every subset of the opinions, nested, and as in C3 each signal
alone, its loss when removed and its Shapley value, with 2,000 paired participant resamples.
Crowd is scored on unseen participants AND unseen videos (does the body carry information
about the stimulus?); deviation on unseen participants (does it carry the personal part?).
    python -m section10.step_c6
Writes results/step_c6_<group>.csv (subsets), results/step_c6_<group>_contributions.csv
and figures/step_c6_<group>.png (the synthesis figure: which signal carries what).
"""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import interval, scores
from section10.a4_features import a4_data
from section10.combine import all_against_best, contributions, resampled_r, subsets, summary
from section10.crowd import fold_targets, opinions, person_video_means
from section10.ridge import ridge_many
from splits import fold_roles, participant_folds

ROOT = Path(__file__).resolve().parent.parent
CASES = {"crowd": True, "deviation": False}  # target: unseen videos too?


def subset_predictions(trials, columns, targets, person_fold, unseen_videos, target):
    """Test trials with y, each signal's opinion and the prediction of every subset."""
    out = []
    names = subsets(list(columns))
    for fold in sorted(person_fold.unique()):
        roles = fold_roles(trials, person_fold, fold, unseen_videos)
        y = targets[fold][target]
        keep = (roles.notna() & y.notna()).to_numpy()
        rows, role = trials[keep], roles[keep].to_numpy()
        Y = y[keep].to_numpy()[:, None]
        train, test = role == "train", role == "test"
        train_op, test_op = opinions(rows[train], rows[test], columns, Y[train])
        pred = pd.DataFrame({"participant_id": rows["participant_id"].to_numpy()[test], "y": Y[test, 0]})
        signals = list(columns)
        for name in names:
            idx = [signals.index(s) for s in name.split("+")]
            pred[name] = ridge_many(train_op[:, idx, 0], Y[train], rows["participant_id"][train], test_op[:, idx, 0])[:, 0]
        out.append(pred)
    return pd.concat(out, ignore_index=True)


def main(group="discovery"):
    data, features = a4_data(group)
    trials = data[data["arousal_z"].notna()].reset_index(drop=True)
    columns = {signal: [column] for signal, column in features["arousal_z"].items()}
    means = person_video_means(group)
    folds = participant_folds(sorted(trials["participant_id"].unique()), 5, seed=0)
    targets = {k: fold_targets(trials, means, folds.index[folds != k]) for k in sorted(folds.unique())}
    rows, parts = [], []
    for target, unseen_videos in CASES.items():
        pred = subset_predictions(trials, columns, targets, folds, unseen_videos, target)
        head = {"target": target, "situation": "unseen participant + video" if unseen_videos else "unseen participant",
                "n_trials": len(pred)}
        names = subsets(list(columns))
        rows += [head | {"subset": name} | scores(pred, "y", name) | interval(pred, "y", name) for name in names]
        r = resampled_r(pred, names)
        parts += [head | {"signal": s, "measure": m} | summary(values[m])
                  for s, values in contributions(r, list(columns)).items() for m in values]
        parts.append(head | {"signal": "all against best single", "measure": "r_within difference"}
                     | all_against_best(r, list(columns)))
        print(target, parts[-1], flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / f"step_c6_{group}.csv", index=False)
    contrib = pd.DataFrame(parts)
    contrib.to_csv(ROOT / "results" / f"step_c6_{group}_contributions.csv", index=False)
    figure(contrib, list(columns), ROOT / "figures" / f"step_c6_{group}.png")


def figure(contrib, signals, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    measures = ["alone", "loss_when_removed", "shapley"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    x = np.arange(len(signals))
    for ax, m in zip(axes, measures):
        for i, (target, colour) in enumerate([("crowd", "C0"), ("deviation", "C1")]):
            t = contrib[(contrib["target"] == target) & (contrib["measure"] == m)].set_index("signal").loc[signals]
            ax.errorbar(x + (i - 0.5) * 0.25, t["value"], yerr=[t["value"] - t["low"], t["high"] - t["value"]],
                        fmt="o", capsize=3, color=colour, label=f"{target} ({t['situation'].iloc[0]})")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x, signals)
        ax.set_title(m.replace("_", " "), fontsize=10)
    axes[0].set_ylabel("within-participant r")
    axes[0].legend(fontsize=7)
    fig.suptitle("C6: which signal carries 'video' (crowd) and which 'person' (deviation) information? "
                 "Arousal, discovery, 95% CI", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main(*sys.argv[1:])
