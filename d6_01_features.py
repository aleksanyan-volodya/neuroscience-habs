"""D6 step 1: ten simple features per video trial, for "are the signals redundant?".

One row per labelled trial of the chosen participants. Each feature is computed on
the 10 s of the video (onset_s to onset_s + 10 s, see trials.py), from PREPROCESSED.

    EEG   log10 of alpha power (O1, O2), theta power (Fz), beta power (C3, C4),
          and the log10 of alpha/theta and beta/alpha (a difference of two logs)
    ECG   mean heart rate
    GSR   mean level (SCL mean), slope of the level (SCL slope)
    Resp  breathing rate, breathing amplitude

A feature that cannot be computed is NaN, never 0 (too few beats or breaths, NaN
in the window, trial cut by the end of the file). NaN is not imputed here: the
model step replaces it with the median of the training folds (decided 21 Nov 2026).

Decisions of 21 Nov 2026:
- EEG powers are very skewed (a few huge values distort the mean and the standard
  deviation of the z-score), so the log10 is taken BEFORE the z-score. The columns
  are named `*_log`; their unit is log10(uV^2).
- A GSR window with no change at all (max = min, a sensor that records nothing) gets
  NaN for the two GSR features and gsr_flat = 1. A session (one file) where at least
  half of the trials are flat is removed from the table, all signals included, so
  that the EEG, physiology and fusion models use the same trials. The removal is
  done before the z-scores and is printed.
- A session whose GSR moves very little between trials is removed too (decided 21 Nov
  2026): the standard deviation of its trial-mean SCL is below MIN_SCL_SPREAD
  (0.02 uS). Such a session (P017 day 1, P024 day 2 in the first run) sits on the
  plateau of the uV -> uS calibration around 0 V, so its GSR carries no information.
  Valid sessions seen so far have a spread of 0.067 uS or more.
- A session where epochs.cut refuses a channel because it is not sampled at 1 kHz
  (P036 day 1, O1) is skipped, all signals included (option A, decided 21 Nov 2026).
  Pass a list as `skipped` to build_table to get the removed sessions with the reason.

Normalisation:
- every feature also gets a column `<name>_z`: z-score within each participant
  (all of his or her sessions together), NaN ignored;
- `arousal_z` is the arousal rating z-scored within each participant, over ALL of
  his or her labelled trials in labels_train.csv (also the trials without a
  released recording). The mean and standard deviation of a test participant
  therefore use that participant's own ratings: write this in the report.
- flagged_outliers is kept as a column and NOT used to filter anything.

Run from the repository root:

    python d6_01_features.py --out out/d6_features.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

from epochs import TARGET_HZ, cut, downsample
from labels import DATA_DIR
from splits import participants
from trials import match_trials

WINDOW_S = 10.0
CHANNELS = ["O1", "O2", "Fz", "C3", "C4", "ECG", "Resp", "GSR"]
EEG_CHANNELS = {"alpha": ["O1", "O2"], "theta": ["Fz"], "beta": ["C3", "C4"]}
BANDS_HZ = {"theta": (4, 7), "alpha": (8, 12), "beta": (13, 30)}  # TODO.md, 10.2
WELCH_SEGMENT_S = 2.0
MIN_FLAT_SHARE = 0.5  # a session is removed if at least this share of its trials has a flat GSR
MIN_SCL_SPREAD = 0.02  # uS; a session is removed if the std of its trial-mean SCL is below this

# Plausible limits for a beat-to-beat interval of a person watching videos:
# 140 to 30 beats per minute. Band-limited noise peaks about 0.4 s apart, which
# would read as 150 beats per minute: the lower limit keeps it out.
RR_MIN_S, RR_MAX_S = 0.43, 2.0
PEAK_DISTANCE_S = 0.3  # closest two R peaks find_peaks may return
MIN_RR_INTERVALS = 4  # about 5 beats; a 10 s window holds 10 to 13 at rest
RR_TOLERANCE = 0.25  # an interval counts as regular within 25 % of the median interval
MIN_REGULAR_SHARE = 0.7  # at least 70 % of the intervals must be regular, else NaN
MIN_BREATH_PEAKS = 2  # two peaks give one breath-to-breath interval
MIN_BREATH_INTERVAL_S = 1.5  # at most 40 breaths per minute

FEATURES = [
    "eeg_alpha_log",
    "eeg_theta_log",
    "eeg_beta_log",
    "eeg_alpha_theta_log",
    "eeg_beta_alpha_log",
    "ecg_hr",
    "gsr_scl_mean",
    "gsr_scl_slope",
    "resp_rate",
    "resp_amp",
]
QUALITY = ["n_beats", "n_breaths", "gsr_flat"]  # gsr_flat: 1 = no change in the 10 s, 0 = normal


def band_power(eeg, fs):
    """Power in theta, alpha and beta, in uV^2, averaged over the channels of eeg.

    eeg: array (n_channels, n_samples). Welch estimate with 2 s segments, 50 %
    overlap; the power of a band is the sum of the PSD bins in [low, high] times
    the bin width.
    """
    nperseg = int(WELCH_SEGMENT_S * fs)
    freqs, psd = signal.welch(eeg, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
    df = freqs[1] - freqs[0]
    powers = {}
    for band, (low, high) in BANDS_HZ.items():
        keep = (freqs >= low) & (freqs <= high)
        powers[band] = psd[:, keep].sum(axis=-1) * df  # one value per channel
    return powers


def heart_rate(ecg, fs):
    """(mean heart rate in beats per minute, number of beats), or (NaN, n_beats).

    The median is removed first: the ECG is stored with a large constant offset
    that differs between participants. Band-pass 5-20 Hz, then R peaks with
    find_peaks; intervals outside 0.43-2.0 s are discarded, and so are intervals
    far from the median interval. NaN when the beats are too few or too irregular.
    Limit: a lead that records only noise can still pass these tests (tested on
    synthetic noise). Look at the heart rate of each session, and at n_beats, before
    trusting it; P028 day 2 is noisy and has a large artefact in some trials.
    """
    x = ecg - np.median(ecg)
    b, a = signal.butter(2, [5, 20], btype="band", fs=fs)
    y = signal.filtfilt(b, a, x)
    if abs(y.min()) > abs(y.max()):  # R wave stored upside down
        y = -y
    height = 0.5 * np.percentile(y, 99)
    if not np.isfinite(height) or height <= 0:
        return np.nan, 0
    peaks, _ = signal.find_peaks(y, height=height, distance=int(PEAK_DISTANCE_S * fs))
    # Pure noise also has peaks, but at irregular intervals; real beats are regular.
    # Keep the intervals within 25 % of the median interval (this drops a missed
    # beat or an extra detection) and require that they are most of the intervals.
    rr = np.diff(peaks) / fs
    rr = rr[(rr >= RR_MIN_S) & (rr <= RR_MAX_S)]
    if len(rr) < MIN_RR_INTERVALS:
        return np.nan, len(peaks)
    close = np.abs(rr - np.median(rr)) <= RR_TOLERANCE * np.median(rr)
    if close.sum() < MIN_RR_INTERVALS or close.mean() < MIN_REGULAR_SHARE:
        return np.nan, len(peaks)
    return 60.0 / rr[close].mean(), len(peaks)


def scl_features(gsr, fs):
    """(mean level in uS, slope of the level in uS per second) over the window.

    The slope is the least-squares line through the samples. It mixes the real
    response with the slow drift of the signal and with the end of the previous
    video: check this on data before reading it as a reaction.
    """
    t = np.arange(len(gsr)) / fs
    slope = np.polyfit(t, gsr, 1)[0]
    return gsr.mean(), slope


def breathing_features(resp, fs):
    """(breaths per minute, amplitude, number of peaks); NaN if too few cycles.

    Linear detrend, low-pass at 0.7 Hz, then peaks and troughs at least 1.5 s
    apart. Rate = 60 / mean peak-to-peak interval (needs two peaks). Amplitude =
    mean peak height minus mean trough height, in the stored arbitrary units.
    """
    x = signal.detrend(resp)
    b, a = signal.butter(2, 0.7, btype="low", fs=fs)
    y = signal.filtfilt(b, a, x)
    spread = np.std(y)
    if not np.isfinite(spread) or spread == 0:
        return np.nan, np.nan, 0
    distance = int(MIN_BREATH_INTERVAL_S * fs)
    peaks, _ = signal.find_peaks(y, distance=distance, prominence=0.5 * spread)
    troughs, _ = signal.find_peaks(-y, distance=distance, prominence=0.5 * spread)
    rate = 60.0 * fs / np.diff(peaks).mean() if len(peaks) >= MIN_BREATH_PEAKS else np.nan
    amplitude = y[peaks].mean() - y[troughs].mean() if len(peaks) >= 1 and len(troughs) >= 1 else np.nan
    return rate, amplitude, len(peaks)


def trial_features(window):
    """Features of one trial. window: array (8, n_samples) at 1 kHz, rows as CHANNELS."""
    out = {name: np.nan for name in FEATURES + QUALITY}
    names = {name: i for i, name in enumerate(CHANNELS)}

    eeg = window[[names[c] for c in ("O1", "O2", "Fz", "C3", "C4")]]
    if not np.isnan(eeg).any():
        eeg = downsample(eeg, TARGET_HZ["EEG"])
        powers = band_power(eeg, TARGET_HZ["EEG"])
        rows = {c: i for i, c in enumerate(("O1", "O2", "Fz", "C3", "C4"))}
        picked = {
            band: np.mean([powers[band][rows[c]] for c in chans]) for band, chans in EEG_CHANNELS.items()
        }
        # log10 of a power; NaN (never a fake value) if the power is 0, e.g. a flat channel
        log = {band: np.log10(p) if p > 0 else np.nan for band, p in picked.items()}
        out["eeg_alpha_log"], out["eeg_theta_log"], out["eeg_beta_log"] = log["alpha"], log["theta"], log["beta"]
        out["eeg_alpha_theta_log"] = log["alpha"] - log["theta"]  # log10(alpha / theta)
        out["eeg_beta_alpha_log"] = log["beta"] - log["alpha"]  # log10(beta / alpha)

    ecg = window[names["ECG"]]
    if not np.isnan(ecg).any():
        ecg = downsample(ecg[None, :], TARGET_HZ["ECG"])[0]
        out["ecg_hr"], out["n_beats"] = heart_rate(ecg, TARGET_HZ["ECG"])

    gsr = window[names["GSR"]]
    if not np.isnan(gsr).any():
        out["gsr_flat"] = float(np.ptp(gsr) == 0)  # the sensor gave one value for the whole window
        if not out["gsr_flat"]:
            gsr = downsample(gsr[None, :], TARGET_HZ["GSR"])[0]
            out["gsr_scl_mean"], out["gsr_scl_slope"] = scl_features(gsr, TARGET_HZ["GSR"])

    resp = window[names["Resp"]]
    if not np.isnan(resp).any():
        resp = downsample(resp[None, :], TARGET_HZ["Resp"])[0]
        out["resp_rate"], out["resp_amp"], out["n_breaths"] = breathing_features(resp, TARGET_HZ["Resp"])
    return out


def zscore_within(frame, columns, group="participant_id"):
    """z-score of each column within each participant; NaN ignored, NaN if std is 0."""
    grouped = frame.groupby(group)[columns]
    std = grouped.transform("std")
    z = (frame[columns] - grouped.transform("mean")) / std.where(std > 0)
    return z.add_suffix("_z")


def remove_flat_gsr_sessions(table, skipped=None):
    """Drop every row of a session (one file) whose GSR is flat or nearly constant.

    A session is removed if at least MIN_FLAT_SHARE of its trials have a flat GSR, or
    if the standard deviation of its trial-mean SCL is below MIN_SCL_SPREAD (NaN
    spread, e.g. one trial only, never removes). Prints the GSR summary of each
    session and the removed ones. skipped: optional list that receives one dict
    per removed session.
    """
    inside = table[table["in_file"]]
    summary = inside.groupby("file").agg(
        participant=("participant_id", "first"),
        day=("recording_day", "first"),
        trials=("video", "size"),
        flat_share=("gsr_flat", "mean"),
        scl_mean_of_trials=("gsr_scl_mean", "mean"),
        scl_mean_spread=("gsr_scl_mean", "std"),
    )
    print("\nGSR per session (flat_share = share of trials with no change at all):")
    print(summary.round(3).to_string(index=False))

    flat = summary["flat_share"] >= MIN_FLAT_SHARE
    constant = summary["scl_mean_spread"] < MIN_SCL_SPREAD
    removed = summary.index[flat | constant]
    for file in removed:
        row = summary.loc[file]
        n = int((table["file"] == file).sum())
        reason = (
            "GSR flat" if flat[file] else f"GSR nearly constant (spread {row['scl_mean_spread']:.3f} uS)"
        )
        print(f"REMOVED ({reason}): {row['participant']} day {row['day']}, {n} trials")
        if skipped is not None:
            skipped.append(
                {"participant_id": row["participant"], "day": row["day"], "file": file, "trials": n, "reason": reason}
            )
    return table[~table["file"].isin(removed)].reset_index(drop=True)


def build_table(data_dir, participant_ids, trials=None, skipped=None):
    """Feature table of the trials of participant_ids that have a released recording.

    trials: the result of match_trials(data_dir), when the caller already has it
    (process.py calls this once per participant and reads the metadata only once).
    skipped: optional list; each session that is removed (non-1 kHz channel, GSR flat
    or nearly constant) is appended as a dict (participant_id, day, file, trials, reason).
    """
    trials = match_trials(data_dir) if trials is None else trials.copy()
    trials["arousal_z"] = zscore_within(trials.rename(columns={"rating_arousal": "arousal"}), ["arousal"])[
        "arousal_z"
    ]
    keep = trials["has_recording"] & trials["participant_id"].isin(participant_ids)
    table = trials[keep].reset_index(drop=True)

    for name in FEATURES + QUALITY:
        table[name] = np.nan
    missing_files = set()
    unreadable_files = set()
    for file, group in table[table["in_file"]].groupby("file"):
        path = Path(data_dir) / file
        if not path.is_file():
            missing_files.add(file)
            print(f"WARNING: file not found, its {len(group)} trials stay NaN: {path}", file=sys.stderr)
            continue
        try:
            for index, row in group.iterrows():
                window = cut(path, CHANNELS, row["onset_s"], row["onset_s"] + WINDOW_S)
                for name, value in trial_features(window).items():
                    table.at[index, name] = value
        except ValueError as error:
            if "Hz channel" not in str(error):  # only the sampling-rate refusal of epochs.cut is skipped
                raise
            print(f"SKIPPED (channel not at 1 kHz): {file}: {error}", file=sys.stderr)
            unreadable_files.add(file)
            if skipped is not None:
                skipped.append(
                    {
                        "participant_id": group["participant_id"].iloc[0],
                        "day": group["recording_day"].iloc[0],
                        "file": file,
                        "trials": len(group),
                        "reason": f"channel not at 1 kHz: {error}",
                    }
                )
            continue
        print(f"{file}: {len(group)} trials done")

    table = table[~table["file"].isin(unreadable_files)].reset_index(drop=True)
    table = remove_flat_gsr_sessions(table, skipped)
    table = table.join(zscore_within(table, FEATURES))
    columns = [
        "participant_id",
        "cohort",
        "recording_day",
        "start_marker",
        "video",
        "onset_s",
        "in_file",
        "flagged_outliers",
        "rating_arousal",
        "arousal_z",
        *FEATURES,
        *QUALITY,
        *[f"{name}_z" for name in FEATURES],
    ]
    return table[columns]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=Path("out") / "d6_features.csv")
    parser.add_argument("--participants", nargs="*", help="default: discovery participants found in data/PREPROCESSED")
    args = parser.parse_args()

    present = sorted(p.name for p in (args.data_dir / "PREPROCESSED").iterdir() if p.is_dir())
    discovery = set(participants("discovery"))
    ids = args.participants if args.participants else present
    outside = [p for p in ids if p not in discovery]
    if outside:
        sys.exit(f"Not discovery participants (refused): {outside}")

    table = build_table(args.data_dir, ids)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)

    computed = table["in_file"] & table[FEATURES].notna().any(axis=1)
    print(f"\n{len(table)} trials, {int(computed.sum())} with at least one feature, saved to {args.out}")
    print("Share of NaN per feature (trials inside a file):")
    print(table.loc[table["in_file"], FEATURES].isna().mean().round(3).to_string())
    print("Trials per participant:")
    print(table.groupby("participant_id").size().to_string())


if __name__ == "__main__":
    main()
