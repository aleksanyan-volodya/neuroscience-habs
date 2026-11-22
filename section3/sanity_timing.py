"""Timing sanity test: is there a visual response 80-250 ms after video onset?

Run from the repo root:  python -m section3.sanity_timing
Rule fixed before looking (19 Nov): every video onset with a 200 ms baseline in
the file; EEG average-referenced, baseline -200-0 ms; mean of O1, O2, POz, PO7,
PO8; sign-flip permutation over trials with the maximum |t| over 0-500 ms. Pass
if some point in 80-250 ms has p < 0.05. Control: random times between videos.
22 Nov, fixed before looking: the same rule on one discovery participant per
cohort (downloaded files only), and on the video's END (its end marker in the
BDF) as a second landmark. Early end response + late onset response = gradual
start (fade-in); both late by the same amount = constant marker-to-screen delay.
P001 (confirmation, no ratings used) is kept as the first run.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import mne
import numpy as np
import pandas as pd

from epochs import SFREQ, cut, eeg_channels
from labels import DATA_DIR
from section3.check_trials import bdf_markers
from trials import load_all_events

PARTICIPANTS = ["P001", "P117", "P159", "P314", "P351", "P368"]  # P001, then cohorts 1-5
OCCIPITAL = ["O1", "O2", "POz", "PO7", "PO8"]
BEFORE_S, AFTER_S = 0.2, 0.5
WINDOW_MS = (80, 250)
N_PERMUTATIONS = 5000
SEED = 0
ROOT = Path(__file__).parent.parent


def fits(times, length_s):
    """The -200 to +500 ms window lies inside the file."""
    return (times >= BEFORE_S) & (times + AFTER_S <= length_s)


def onsets_and_controls(participant, rng):
    """Video onsets with room for the window, and one random time in each gap."""
    events = load_all_events()
    local = events["file"].map(lambda f: (DATA_DIR / f).is_file())
    events = events[(events["participant_id"] == participant) & local].sort_values(["file", "onset_s"])
    real = events.loc[fits(events["onset_s"], events["file_length_s"]), ["file", "onset_s"]]
    gaps = events.assign(next_onset=events.groupby("file")["onset_s"].shift(-1)).dropna()
    low, high = gaps["onset_s"] + 12 + BEFORE_S, gaps["next_onset"] - 1 - AFTER_S
    keep = high > low  # 12 s: past the video (about 10.3 s) and its end
    fake = gaps.loc[keep, ["file"]].assign(onset_s=rng.uniform(low[keep], high[keep]))
    return real, fake, events


def video_ends(events):
    """Time of each video's end marker (start marker + 1), read from the BDF."""
    ends = []
    for file, group in events.groupby("file"):
        markers, _ = bdf_markers(DATA_DIR / file)
        ends += [(file, markers[m + 1]) for m in group["start_marker"] if m + 1 in markers]
    ends = pd.DataFrame(ends, columns=["file", "onset_s"])
    length = events.groupby("file")["file_length_s"].first()
    return ends[fits(ends["onset_s"], ends["file"].map(length))]


def epochs(times):
    """(trials, channels, samples): average reference, baseline -200-0 ms removed."""
    channels = eeg_channels(DATA_DIR / times["file"].iloc[0])
    data = np.stack(
        [cut(DATA_DIR / f, channels, t - BEFORE_S, t + AFTER_S) for f, t in times.itertuples(index=False)]
    )
    data -= data.mean(axis=1, keepdims=True)
    data -= data[:, :, : round(BEFORE_S * SFREQ)].mean(axis=2, keepdims=True)
    return data, channels


def max_t_test(x, rng):
    """t over trials at each time, and p corrected by the max |t| of sign flips."""
    def t_values(signed):
        mean = signed.mean(axis=-2)
        sd = np.sqrt((np.sum(signed**2, axis=-2) - len(x) * mean**2) / (len(x) - 1))
        return mean / sd * np.sqrt(len(x))

    observed = t_values(x)
    flips = rng.choice([-1.0, 1.0], size=(N_PERMUTATIONS, len(x), 1))
    null_max = np.abs(t_values(flips * x)).max(axis=1)
    p = (1 + (null_max[:, None] >= np.abs(observed)).sum(axis=0)) / (1 + N_PERMUTATIONS)
    return observed, p


def test(data, channels, rng):
    """Occipital mean curve, t, corrected p, and the result inside WINDOW_MS."""
    curve = data[:, [channels.index(c) for c in OCCIPITAL]].mean(axis=1)
    post = curve[:, round(BEFORE_S * SFREQ) :]  # 0-500 ms, one sample per ms
    t, p = max_t_test(post, rng)
    lo, hi = WINDOW_MS
    peak_ms = lo + int(np.argmax(np.abs(t[lo : hi + 1])))
    result = {
        "trials": len(data),
        "peak_ms": peak_ms,
        "peak_uV": post[:, peak_ms].mean(),
        "peak_t": t[peak_ms],
        "min_p_in_window": p[lo : hi + 1].min(),
        "first_significant_ms": int(np.argmax(p < 0.05)) if (p < 0.05).any() else None,
        "uV_at_500_ms": post[:, -1].mean(),
        "passes": bool(p[lo : hi + 1].min() < 0.05),
    }
    return curve, result


def figure(participant, curves, data, channels, peak_ms, path):
    """Occipital curves (mean, 95% interval over trials) and the scalp map at the onset peak."""
    fig, (ax, ax_map) = plt.subplots(1, 2, figsize=(10, 4), width_ratios=[2, 1], facecolor="#fcfcfb")
    ms = np.arange(curves["video_onset"].shape[1]) - round(BEFORE_S * SFREQ)
    colors = {"video_onset": "#2a78d6", "video_end": "#1baf7a", "random_time": "#eb6834"}
    for name, curve in curves.items():
        color, name = colors[name], name.replace("_", " ")
        mean, sem = curve.mean(axis=0), curve.std(axis=0, ddof=1) / np.sqrt(len(curve))
        ax.fill_between(ms, mean - 1.96 * sem, mean + 1.96 * sem, color=color, alpha=0.2, lw=0)
        ax.plot(ms, mean, color=color, lw=2, label=f"{name} (n={len(curve)})")
        ax.annotate(name, (ms[-1], mean[-1]), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9)
    ax.axvspan(*WINDOW_MS, color="#e6e5e0", zorder=0)
    ax.axvline(0, color="#7a7974", lw=1)
    ax.set(xlabel="time from the event (ms)", ylabel="occipital EEG (µV)", facecolor="#fcfcfb",
           title=f"{participant}: mean of {', '.join(OCCIPITAL)}")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    info = mne.create_info(channels, SFREQ, "eeg")
    info.set_montage("colin27_1005")
    at = round(BEFORE_S * SFREQ) + peak_ms
    scalp = data[:, :, at - 10 : at + 11].mean(axis=(0, 2))
    im, _ = mne.viz.plot_topomap(scalp, info, axes=ax_map, cmap="RdBu_r", show=False)
    ax_map.set_title(f"{peak_ms} ± 10 ms (µV)")
    fig.colorbar(im, ax=ax_map, shrink=0.7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def run(participant):
    """All three landmarks for one participant; saves its table and figure."""
    rng = np.random.default_rng(SEED)  # same draws as the first P001 run
    real, fake, events = onsets_and_controls(participant, rng)
    curves, results, data = {}, {}, {}
    for name, times in [("video_onset", real), ("random_time", fake), ("video_end", video_ends(events))]:
        data[name], channels = epochs(times)
        curves[name], results[name] = test(data[name], channels, rng)
    table = pd.DataFrame(results)[["video_onset", "video_end", "random_time"]]
    table.to_csv(ROOT / "results" / f"timing_sanity_{participant}.csv")
    figure(participant, curves, data["video_onset"], channels, results["video_onset"]["peak_ms"],
           ROOT / "figures" / f"timing_sanity_{participant}.png")
    return table


def main():
    tables = {p: run(p) for p in PARTICIPANTS}
    summary = pd.concat(tables, names=["participant", "measure"]).unstack("measure")
    summary.to_csv(ROOT / "results" / "timing_sanity_summary.csv")
    print(summary.T.to_string())


if __name__ == "__main__":
    main()
