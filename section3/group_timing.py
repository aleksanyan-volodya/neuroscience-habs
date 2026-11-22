"""Group timing test: is there a visual response 80-250 ms after video onset, over participants?

Run from the repo root:  python -m section3.group_timing
Rule fixed 22 Nov before looking, after the single-participant tests of
sanity_timing.py (so it is a choice made after seeing those): every downloaded
discovery participant; same windows, reference, baseline and occipital mean as
sanity_timing.py. Each participant-day's trials are divided by the SD of their
own -200-0 ms baseline (z-scored within participant-day), averaged per
participant, then sign flips over PARTICIPANTS with the maximum |t| over
0-500 ms. Pass if some point in 80-250 ms has p < 0.05. Same test at the video's
end and at random times between videos (control, should fail).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd

from labels import DATA_DIR
from section3.sanity_timing import (
    BEFORE_S, OCCIPITAL, SEED, SFREQ, WINDOW_MS, epochs, max_t_test, onsets_and_controls, video_ends,
)
from splits import participants
from trials import load_all_events

ROOT = Path(__file__).parent.parent
LANDMARKS = ["video_onset", "video_end", "random_time"]
BASE = round(BEFORE_S * SFREQ)  # samples before the event


def downloaded():
    """Discovery participants with at least one emotion-video BDF on disk."""
    events = load_all_events()
    local = events["file"].map(lambda f: (DATA_DIR / f).is_file())
    return sorted(set(events.loc[local, "participant_id"]) & set(participants()))


def participant_curve(times):
    """Occipital mean per trial, z-scored by its day's baseline SD, averaged over the participant."""
    curves = []
    for _, day in times.groupby("file"):
        data, channels = epochs(day)
        occipital = data[:, [channels.index(c) for c in OCCIPITAL]].mean(axis=1)
        curves.append(occipital / occipital[:, :BASE].std())
    curves = np.concatenate(curves)
    return curves.mean(axis=0), len(curves)


def group_test(curves, rng):
    """t over participants, max-|t| corrected p, and the result inside WINDOW_MS."""
    post = curves[:, BASE:]  # 0-500 ms, one sample per ms
    t, p = max_t_test(post, rng)
    lo, hi = WINDOW_MS
    peak_ms = lo + int(np.argmax(np.abs(t[lo : hi + 1])))
    return {
        "participants": len(curves),
        "peak_ms": peak_ms,
        "peak_z": post[:, peak_ms].mean(),
        "peak_t": t[peak_ms],
        "min_p_in_window": p[lo : hi + 1].min(),
        "first_significant_ms": int(np.argmax(p < 0.05)) if (p < 0.05).any() else None,
        "passes": bool(p[lo : hi + 1].min() < 0.05),
    }


def figure(curves, ids, path):
    """Left: group mean, 95% interval over participants. Right: each participant at onset."""
    fig, (ax, ax_each) = plt.subplots(1, 2, figsize=(11, 4), sharey=True, facecolor="#fcfcfb")
    ms = np.arange(curves["video_onset"].shape[1]) - BASE
    colors = {"video_onset": "#2a78d6", "video_end": "#1baf7a", "random_time": "#eb6834"}
    for name, curve in curves.items():
        mean, sem = curve.mean(axis=0), curve.std(axis=0, ddof=1) / np.sqrt(len(curve))
        ax.fill_between(ms, mean - 1.96 * sem, mean + 1.96 * sem, color=colors[name], alpha=0.2, lw=0)
        ax.plot(ms, mean, color=colors[name], lw=2, label=name.replace("_", " "))
    for curve in curves["video_onset"]:
        ax_each.plot(ms, curve, color="#2a78d6", lw=0.8, alpha=0.5)
    for a, title in [(ax, f"mean of {len(ids)} discovery participants"), (ax_each, "video onset, each participant")]:
        a.axvspan(*WINDOW_MS, color="#e6e5e0", zorder=0)
        a.axvline(0, color="#7a7974", lw=1)
        a.set(xlabel="time from the event (ms)", title=title, facecolor="#fcfcfb")
        a.spines[["top", "right"]].set_visible(False)
    ax.set_ylabel("occipital EEG (baseline SD units)")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ids = downloaded()
    curves, trials = {name: [] for name in LANDMARKS}, []
    for participant in ids:
        real, fake, events = onsets_and_controls(participant, np.random.default_rng(SEED))
        row = {"participant": participant}
        for name, times in zip(LANDMARKS, [real, video_ends(events), fake]):
            curve, row[name] = participant_curve(times)
            curves[name].append(curve)
        trials.append(row)
        print(participant, row)
    curves = {name: np.stack(c) for name, c in curves.items()}
    rng = np.random.default_rng(SEED)
    table = pd.DataFrame({name: group_test(curves[name], rng) for name in LANDMARKS})
    table.to_csv(ROOT / "results" / "timing_group.csv")
    pd.DataFrame(trials).to_csv(ROOT / "results" / "timing_group_trials.csv", index=False)
    figure(curves, ids, ROOT / "figures" / "timing_group.png")
    print(table.to_string())


if __name__ == "__main__":
    main()
