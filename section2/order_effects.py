"""Do arousal ratings drift with the position of the video in the session?

Position = rank of `video_presentation_order` inside each participant-day
(0 = first video of that session). Cohort 1 has no presentation order and is
left out here. Arousal is z-scored per participant. A second version removes
each video's mean z-arousal, so that the drift is not just which videos tend
to come early or late. Intervals resample participants.

Writes figures/order_effects.png, results/order_effects_curve.csv and
results/order_effects_slopes.csv.
"""

import sys
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from labels import load_labels  # noqa: E402

matplotlib.use("Agg")  # write files only, no window

N_BOOT = 1000
MIN_PARTICIPANTS = 10  # positions seen by fewer participants are not plotted
TARGETS = {"arousal_z": "arousal (z per participant)",
           "arousal_z_minus_video": "arousal z minus video mean"}


def order_table():
    """Trials with a rating and a presentation order, plus position and targets."""
    d = load_labels().dropna(subset=["rating_arousal"])
    d["arousal_z"] = d.groupby("participant_id")["rating_arousal"].transform(
        lambda x: (x - x.mean()) / x.std())
    d["arousal_z_minus_video"] = d["arousal_z"] - d.groupby("video")["arousal_z"].transform("mean")
    d = d.dropna(subset=["video_presentation_order"]).copy()
    session = d.groupby(["participant_id", "day"], dropna=False)["video_presentation_order"]
    d["position"] = session.rank(method="first").astype(int) - 1
    return d


def participant_by_position(d, target):
    """Matrix of one cohort: rows = participants, columns = positions (mean over sessions)."""
    return d.pivot_table(index="participant_id", columns="position", values=target, aggfunc="mean")


def bootstrap_curve(matrix, rng):
    """Mean over participants at each position, with a 95% interval resampling participants."""
    values = matrix.to_numpy()
    idx = rng.integers(0, len(values), size=(N_BOOT, len(values)))
    with warnings.catch_warnings():  # rare late positions can be empty in a resample
        warnings.simplefilter("ignore", RuntimeWarning)
        boots = np.nanmean(values[idx], axis=1)
    return pd.DataFrame({"position": matrix.columns,
                         "mean": np.nanmean(values, axis=0),
                         "low": np.nanpercentile(boots, 2.5, axis=0),
                         "high": np.nanpercentile(boots, 97.5, axis=0),
                         "n_participants": matrix.notna().sum().to_numpy()})


def participant_slopes(d, target):
    """Least-squares slope of the target on position, one per participant (z per 10 videos)."""
    return d.groupby("participant_id").apply(
        lambda g: 10 * np.polyfit(g["position"], g[target], 1)[0], include_groups=False)


def bootstrap_mean(values, rng):
    """Mean and 95% interval of per-participant values, resampling participants."""
    values = np.asarray(values)
    boots = values[rng.integers(0, len(values), size=(N_BOOT, len(values)))].mean(axis=1)
    return values.mean(), *np.percentile(boots, [2.5, 97.5])


def main():
    rng = np.random.default_rng(0)
    d = order_table()
    curves, slopes = [], []
    for target in TARGETS:
        for cohort, dc in d.groupby("cohort"):
            curve = bootstrap_curve(participant_by_position(dc, target), rng)
            curves.append(curve.assign(target=target, cohort=cohort))
            mean, low, high = bootstrap_mean(participant_slopes(dc, target), rng)
            slopes.append({"target": target, "cohort": cohort,
                           "n_participants": dc["participant_id"].nunique(),
                           "slope_per_10_videos": mean, "low": low, "high": high})
    curves = pd.concat(curves)
    slopes = pd.DataFrame(slopes)
    (ROOT / "results").mkdir(exist_ok=True)
    curves.to_csv(ROOT / "results" / "order_effects_curve.csv", index=False)
    slopes.to_csv(ROOT / "results" / "order_effects_slopes.csv", index=False)
    print(slopes.round(3).to_string(index=False))
    plot(curves)


def plot(curves):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, (target, title) in zip(axes, TARGETS.items()):
        for cohort, c in curves[curves["target"] == target].groupby("cohort"):
            c = c[c["n_participants"] >= MIN_PARTICIPANTS]
            ax.plot(c["position"], c["mean"], label=f"cohort {cohort}")
            ax.fill_between(c["position"], c["low"], c["high"], alpha=0.2)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("position in the session (0 = first video)")
    axes[0].set_ylabel("mean over participants (95% CI, participants resampled)")
    axes[0].legend()
    fig.suptitle("Order effects on arousal (cohort 1: no presentation order)")
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "order_effects.png", dpi=120)


if __name__ == "__main__":
    main()
