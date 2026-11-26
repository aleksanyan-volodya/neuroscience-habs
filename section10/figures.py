"""Figures of section10/models.py, from its results file (no model is refitted here).

    python -m section10.figures                 discovery
    python -m section10.figures confirmation
figures/models_<group>_signals.png: each signal alone (A4) and controls (b), (c), against baseline (c).
figures/models_<group>_subsets.png: the 15 subsets of signals (C2), best single signal marked.
figures/crowd_<group>.png: own, crowd and deviation in the two situations (B4, section10/crowd.py).
Within-participant r with 95% participant-resampled intervals.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TARGETS = {"arousal_z": "Arousal (z within participant), main", "valence_z": "Valence (z), secondary"}
SERIES = {"A4": "#2a78d6", "control (b) pre-video only": "#eb6834", "control (c) trial n+1": "#1baf7a"}
SIGNALS = ["EEG", "ECG", "Resp", "GSR"]
INK, MUTED = "#3d3d3a", "#8a8980"


def axis_style(ax, title):
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.grid(axis="x", color="#e5e4df", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK, labelsize=9)
    ax.set_xlabel("within-participant r (unseen participants)", fontsize=9, color=INK)


def interval_dot(ax, x, low, high, y, color, label=None):
    ax.hlines(y, low, high, color=color, linewidth=2, linestyles="solid")
    ax.plot(x, y, "o", color=color, markersize=7, markeredgecolor="white", markeredgewidth=1.5, label=label)


def signals_figure(results, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, (target, title) in zip(axes, TARGETS.items()):
        rows = results[results["target"] == target]
        base = rows[rows["analysis"] == "baseline (c) video mean"].iloc[0]
        ax.axvspan(base["r_within_low"], base["r_within_high"], color="#e5e4df")
        ax.axvline(base["r_within"], color=MUTED, linestyle="--", linewidth=1)
        ax.text(base["r_within"], len(SIGNALS) - 0.45, " video mean (c)", fontsize=8, color=MUTED, va="bottom")
        for k, (analysis, color) in enumerate(SERIES.items()):
            for i, signal in enumerate(SIGNALS):
                row = rows[(rows["analysis"] == analysis) & (rows["signal"] == signal)].iloc[0]
                interval_dot(ax, row["r_within"], row["r_within_low"], row["r_within_high"],
                             len(SIGNALS) - 1 - i + 0.22 * (1 - k), color, analysis if i == 0 else None)
        ax.set_yticks(range(len(SIGNALS)), SIGNALS[::-1])
        axis_style(ax, title)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def subsets_figure(results, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, (target, title) in zip(axes, TARGETS.items()):
        rows = results[(results["target"] == target) & (results["analysis"] == "C2 subset")]
        rows = rows.sort_values("r_within").reset_index(drop=True)
        best = rows[rows["n_features"] == 1]["r_within"].max()
        ax.axvline(best, color=MUTED, linestyle="--", linewidth=1)
        for i, row in rows.iterrows():
            color = SERIES["A4"] if row["n_features"] == 1 else INK
            interval_dot(ax, row["r_within"], row["r_within_low"], row["r_within_high"], i, color)
        ax.set_yticks(range(len(rows)), rows["signal"])
        axis_style(ax, f"{title}\nblue = one signal; dashed = best single signal")
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def crowd_figure(results, path):
    """B4: own, crowd and deviation; each signal alone and all together, in the two situations of B3."""
    targets = {"own": "own rating", "crowd": "crowd rating", "deviation": "deviation (own − crowd)"}
    models = list(dict.fromkeys(results.loc[results["analysis"] == "B4", "signal"]))  # signals, then all
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.4), sharey=True)
    for ax, situation in zip(axes, ["unseen participant", "unseen participant + video"]):
        rows = results[results["situation"] == situation]
        ticks = []
        for t, (target, label) in enumerate(targets.items()):
            top = (len(targets) - t) * (len(models) + 1.5)
            base = rows[(rows["target"] == target) & (rows["analysis"] == "baseline (c) video mean")].iloc[0]
            ax.plot(base["r_within"], top, "|", color=MUTED, markersize=12, markeredgewidth=2,
                    label="video mean (c)" if t == 0 else None)
            ax.text(-0.25, top + 0.7, label, fontsize=9, color=INK, va="center", fontweight="bold")
            for i, model in enumerate(models):
                row = rows[(rows["target"] == target) & (rows["signal"] == model)].iloc[0]
                color = INK if model == models[-1] else SERIES["A4"]
                interval_dot(ax, row["r_within"], row["r_within_low"], row["r_within_high"], top - 1 - i, color)
                ticks.append((top - 1 - i, "all together" if model == models[-1] else model))
        ax.set_yticks([y for y, _ in ticks], [name for _, name in ticks], fontsize=8)
        ax.set_xlim(-0.25, 1.05)
        axis_style(ax, situation)
        ax.set_xlabel("within-participant r", fontsize=9, color=INK)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main(group="discovery"):
    results = pd.read_csv(ROOT / "results" / f"models_{group}.csv")
    (ROOT / "figures").mkdir(exist_ok=True)
    signals_figure(results, ROOT / "figures" / f"models_{group}_signals.png")
    subsets_figure(results, ROOT / "figures" / f"models_{group}_subsets.png")
    crowd_figure(pd.read_csv(ROOT / "results" / f"crowd_{group}.csv"), ROOT / "figures" / f"crowd_{group}.png")


if __name__ == "__main__":
    main(*sys.argv[1:])
