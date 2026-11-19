"""Timing sanity test: is there a visual response 80-250 ms after video onset?

Run from the repo root:  python -m section3.sanity_timing
Rule fixed before looking (19 Nov): P001 days 1-2, every video onset with a
200 ms baseline in the file; EEG average-referenced, baseline -200-0 ms; mean of
O1, O2, POz, PO7, PO8; sign-flip permutation over trials with the maximum |t|
over 0-500 ms. Pass if some point in 80-250 ms has p < 0.05. Control: the same
on random times between videos, which should not pass.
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
from trials import load_all_events

PARTICIPANT = "P001"
OCCIPITAL = ["O1", "O2", "POz", "PO7", "PO8"]
BEFORE_S, AFTER_S = 0.2, 0.5
WINDOW_MS = (80, 250)
N_PERMUTATIONS = 5000
SEED = 0
ROOT = Path(__file__).parent.parent


def onsets_and_controls(rng):
    """Video onsets with room for the window, and one random time in each gap."""
    events = load_all_events()
    events = events[events["participant_id"] == PARTICIPANT].sort_values(["file", "onset_s"])
    fits = (events["onset_s"] >= BEFORE_S) & (events["onset_s"] + AFTER_S <= events["file_length_s"])
    real = events.loc[fits, ["file", "onset_s"]]
    gaps = events.assign(next_onset=events.groupby("file")["onset_s"].shift(-1)).dropna()
    low, high = gaps["onset_s"] + 12 + BEFORE_S, gaps["next_onset"] - 1 - AFTER_S
    keep = high > low  # 12 s: past the video (about 10.3 s) and its end
    fake = gaps.loc[keep, ["file"]].assign(onset_s=rng.uniform(low[keep], high[keep]))
    return real, fake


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


def figure(real_curve, fake_curve, data, channels, peak_ms, path):
    """Occipital curves (mean, 95% interval over trials) and the scalp map at the peak."""
    fig, (ax, ax_map) = plt.subplots(1, 2, figsize=(10, 4), width_ratios=[2, 1], facecolor="#fcfcfb")
    ms = np.arange(real_curve.shape[1]) - round(BEFORE_S * SFREQ)
    for curve, color, name in [(real_curve, "#2a78d6", "video onset"), (fake_curve, "#eb6834", "random time")]:
        mean, sem = curve.mean(axis=0), curve.std(axis=0, ddof=1) / np.sqrt(len(curve))
        ax.fill_between(ms, mean - 1.96 * sem, mean + 1.96 * sem, color=color, alpha=0.2, lw=0)
        ax.plot(ms, mean, color=color, lw=2, label=f"{name} (n={len(curve)})")
        ax.annotate(name, (ms[-1], mean[-1]), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9)
    ax.axvspan(*WINDOW_MS, color="#e6e5e0", zorder=0)
    ax.axvline(0, color="#7a7974", lw=1)
    ax.set(xlabel="time from onset (ms)", ylabel="occipital EEG (µV)", facecolor="#fcfcfb",
           title=f"{PARTICIPANT}: mean of {', '.join(OCCIPITAL)}")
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


def main():
    rng = np.random.default_rng(SEED)
    real, fake = onsets_and_controls(rng)
    real_data, channels = epochs(real)
    fake_data, _ = epochs(fake)
    real_curve, real_result = test(real_data, channels, rng)
    fake_curve, fake_result = test(fake_data, channels, rng)
    table = pd.DataFrame({"video_onset": real_result, "random_time": fake_result})
    table.to_csv(ROOT / "results" / f"timing_sanity_{PARTICIPANT}.csv")
    figure(real_curve, fake_curve, real_data, channels, real_result["peak_ms"],
           ROOT / "figures" / f"timing_sanity_{PARTICIPANT}.png")
    print(table.to_string())


if __name__ == "__main__":
    main()
