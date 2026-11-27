"""The shared feature table (TODO 5 and 10.2): one row per labelled trial.

For every trial of a participant, from PREPROCESSED, with time 0 = video onset:
  - time courses on a grid of 4 points per second from -5 s to +20 s;
  - EEG band power per channel in three windows (pre, early, late);
  - quality values per signal, as columns: nothing is removed here.
No rating is written: join with load_trials() on JOIN_KEY. Column list, units and
methods: reports/feature_table_dictionary.md.

Methods marked PLACEHOLDER wait for the section 4 reports (beat and breath
detection, GSR fast part, EEG thresholds, baseline window).

    run(data_dir, out_dir)   one file per participant, skips those already written
    run(data_dir, out_dir, "confirmation")   the same for confirmation, after the freeze
    python feature_table.py ./data ./data/features   the same, from a terminal
"""

import os
import shutil
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
from scipy.ndimage import median_filter

from epochs import SFREQ, TARGET_HZ, cut, downsample, eeg_channels, sample_rates
from trials import load_events, load_trials

# Expected: windows outside the file or past the next video are all NaN.
warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="All-NaN slice encountered")

JOIN_KEY = ["participant_id", "start_marker", "video"]
ID_COLUMNS = JOIN_KEY + ["cohort", "day", "recording_day", "has_recording", "in_file",
                         "onset_s", "prev_end_rel_s", "next_onset_rel_s"]

GRID_HZ = 4
GRID_START_S, GRID_END_S = -5.0, 20.0
GRID = GRID_START_S + np.arange(round((GRID_END_S - GRID_START_S) * GRID_HZ)) / GRID_HZ  # block starts
PAD_S = 2.0  # read 2 s more on each side, so that filter edges fall outside the grid
CUT_S = (GRID_START_S - PAD_S, GRID_END_S + PAD_S)
# Breathing is read with a longer margin. A grid point gets a rate only between two
# interval middles, so with a 2 s margin the points near both grid edges existed only
# when the breaths there were fast: the rate was biased up over about -5..-1 s and
# +15..+20 s (A1 review, 26 Nov). 15 s holds two slow breaths (8 bpm) on each side.
RESP_PAD_S = 15.0
RESP_CUT_S = (GRID_START_S - RESP_PAD_S, GRID_END_S + RESP_PAD_S)

# Windows in seconds after onset. EEG starts 1 s after onset (onset response, 10.1).
# "pre" is a PLACEHOLDER baseline until the section 4 decision.
WINDOWS = {"pre": (-3.0, 0.0), "early": (1.0, 3.0), "late": (3.0, 10.0)}
BANDS_HZ = {"theta": (4, 7), "alpha": (8, 12), "beta": (13, 30)}
MUSCLE_HZ = (30, 45)  # data are low-passed below 48 Hz
REGIONS = {
    "frontal": ["Fp1", "Fp2", "AF7", "AF3", "AF4", "AF8", "F7", "F5", "F3", "F1", "Fz",
                "F2", "F4", "F6", "F8"],
    "central": ["FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "C5", "C3", "C1", "C2",
                "C4", "C6", "CP5", "CP3", "CP1", "CP2", "CP4", "CP6"],
    "temporal_left": ["F9", "FT7", "T7", "TP7", "P9"],
    "temporal_right": ["F10", "FT8", "T8", "TP8", "P10"],
    "parietal": ["P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8"],
    "occipital": ["PO7", "PO5", "PO3", "POz", "PO4", "PO6", "PO8", "O1", "O2"],
}
OUTER_RING = ["Fp1", "Fp2", "AF7", "AF8", "F9", "F10", "F7", "F8", "FT7", "FT8",
              "T7", "T8", "TP7", "TP8", "P9", "P10"]  # muscle proxy (A6)
FLAT_UV = 0.5  # an EEG channel with a std below this in pre..late is counted as flat
BEAT_MIN_S, BEAT_MAX_S = 0.4, 1.5  # beat intervals outside 40-150 bpm count as bad
BREATH_MIN_S = 2.0  # at most 30 breaths per minute
GSR_TREND_S = 8.0  # PLACEHOLDER: width of the median filter that gives the slow level
FOLDERS = {"discovery": "feature_table", "confirmation": "feature_table_confirmation"}
TIME_BUDGET_S = 50 * 60  # stop starting new participants after this (1-hour jobs)


def sample_times(n_samples, hz, start_s=CUT_S[0]):
    """Time after onset of each sample of a downsampled cut (centre of its block).

    start_s: start of the cut relative to onset (RESP_CUT_S[0] for breathing).
    """
    block = SFREQ // hz
    return start_s + (np.arange(n_samples) * block + (block - 1) / 2) / SFREQ


def mean_between(values, times, start, end):
    """Mean over the last axis of the samples with start <= time < end, NaN ignored."""
    a, b = np.searchsorted(times, [start, end])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN block -> NaN
        return np.nanmean(values[..., a:b], axis=-1)


def to_grid(values, times):
    """Block means on the grid: point t is the mean over [t, t + 0.25 s), NaN ignored.

    Every block holds samples (12 or more at 50 Hz), as the cut covers the grid.
    """
    edges = np.searchsorted(times, np.append(GRID, GRID_END_S))
    values = values[..., : edges[-1]]
    finite = np.isfinite(values)
    sums = np.add.reduceat(np.where(finite, values, 0.0), edges[:-1], axis=-1)
    counts = np.add.reduceat(finite, edges[:-1], axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(counts > 0, sums / counts, np.nan)


def events_to_grid(event_times, event_values):
    """Linear interpolation of values known at event times, at the grid block centres."""
    if len(event_times) < 2:
        return np.full(len(GRID), np.nan)
    return np.interp(GRID + 0.5 / GRID_HZ, event_times, event_values, left=np.nan, right=np.nan)


def filtfilt_nan(sos, x):
    """Zero-phase filter along the last axis; NaN samples stay NaN (filled with the mean first)."""
    missing = np.isnan(x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fill = np.nan_to_num(np.nanmean(x, axis=-1, keepdims=True))
    y = signal.sosfiltfilt(sos, np.where(missing, fill, x), axis=-1)
    y[missing] = np.nan
    return y


def band_power(eeg, band, hz):
    """Instantaneous power (uV^2): squared Hilbert envelope of the band-passed EEG."""
    sos = signal.butter(4, band, btype="bandpass", fs=hz, output="sos")
    filtered = filtfilt_nan(sos, eeg)
    power = np.abs(signal.hilbert(np.nan_to_num(filtered), axis=-1)) ** 2
    power[np.isnan(filtered)] = np.nan
    return power


def eeg_features(eeg_1k, names):
    """Band-power time courses per region, window powers per channel, muscle proxy, flags."""
    hz = TARGET_HZ["EEG"]
    eeg = downsample(eeg_1k, hz)
    times = sample_times(eeg.shape[-1], hz)
    index = {name: i for i, name in enumerate(names)}
    out = {}
    for band, limits in BANDS_HZ.items():
        power = band_power(eeg, limits, hz)
        for region, channels in REGIONS.items():
            rows = [index[c] for c in channels]
            out[f"eeg_{band}_{region}"] = np.log10(to_grid(np.nanmean(power[rows], axis=0), times))
        for window, (start, end) in WINDOWS.items():
            means = np.log10(mean_between(power, times, start, end))
            out.update({f"eeg_{band}_{name}_{window}": means[i] for name, i in index.items()})
    muscle = band_power(eeg[[index[c] for c in OUTER_RING]], MUSCLE_HZ, hz)
    for window, (start, end) in WINDOWS.items():
        out[f"eeg_muscle_{window}"] = np.log10(np.nanmean(mean_between(muscle, times, start, end)))
    times_1k = CUT_S[0] + np.arange(eeg_1k.shape[-1]) / SFREQ
    a, b = np.searchsorted(times_1k, [WINDOWS["pre"][0], WINDOWS["late"][1]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out["eeg_max_abs_uv"] = np.nanmax(np.abs(eeg_1k[:, a:b]))
        out["eeg_n_flat_channels"] = int(np.sum(np.nanstd(eeg_1k[:, a:b], axis=-1) < FLAT_UV))
    return out


def heart_features(ecg_1k):
    """Heart rate time course from R peaks. PLACEHOLDER detection (section 4 ECG is open).

    Band-pass 5-30 Hz, flip the sign if the negative extremes are larger, peaks at
    least 0.33 s apart and above 40 % of the 99th percentile. The rate of an interval
    sits at its middle; intervals outside 40-150 bpm are counted as bad and dropped.
    """
    hz = TARGET_HZ["ECG"]
    ecg = downsample(ecg_1k, hz)
    times = sample_times(len(ecg), hz)
    ecg = filtfilt_nan(signal.butter(2, (5, 30), btype="bandpass", fs=hz, output="sos"), ecg)
    if np.isnan(ecg).all():
        return {"heart_rate": np.full(len(GRID), np.nan), "ecg_n_beats": 0, "ecg_bad_interval_share": np.nan}
    if abs(np.nanpercentile(ecg, 0.5)) > abs(np.nanpercentile(ecg, 99.5)):
        ecg = -ecg
    peaks, _ = signal.find_peaks(np.nan_to_num(ecg, nan=-np.inf), distance=round(0.33 * hz),
                                 height=0.4 * np.nanpercentile(ecg, 99))
    beats = times[peaks]
    intervals = np.diff(beats)
    good = (intervals >= BEAT_MIN_S) & (intervals <= BEAT_MAX_S)
    middles = (beats[1:] + beats[:-1]) / 2
    in_grid = (beats >= GRID_START_S) & (beats < GRID_END_S)
    return {
        "heart_rate": events_to_grid(middles[good], 60 / intervals[good]),
        "ecg_n_beats": int(in_grid.sum()),
        "ecg_bad_interval_share": float(np.mean(~good)) if len(intervals) else np.nan,
    }


def breath_features(resp_1k):
    """Breathing rate and depth from breath peaks. PLACEHOLDER (section 4 respiration is open).

    resp_1k is cut over RESP_CUT_S (longer than the other signals, see RESP_PAD_S).
    Low-pass 1 Hz, peaks at least 2 s apart with a prominence above 0.3 standard
    deviations. Rate sits between two peaks; depth (the peak's prominence, in the
    file's arbitrary units) sits at the peak.
    """
    hz = TARGET_HZ["Resp"]
    resp = downsample(resp_1k, hz)
    times = sample_times(len(resp), hz, RESP_CUT_S[0])
    resp = filtfilt_nan(signal.butter(2, 1.0, btype="lowpass", fs=hz, output="sos"), resp)
    if np.isnan(resp).all():
        empty = np.full(len(GRID), np.nan)
        return {"breath_rate": empty, "breath_depth": empty, "resp_n_breaths": 0}
    peaks, props = signal.find_peaks(np.nan_to_num(resp, nan=np.nanmean(resp)),
                                     distance=round(BREATH_MIN_S * hz), prominence=0.3 * np.nanstd(resp))
    peak_times = times[peaks]
    in_grid = (peak_times >= GRID_START_S) & (peak_times < GRID_END_S)
    return {
        "breath_rate": events_to_grid((peak_times[1:] + peak_times[:-1]) / 2, 60 / np.diff(peak_times)),
        "breath_depth": events_to_grid(peak_times, props["prominences"]),
        "resp_n_breaths": int(in_grid.sum()),
    }


def skin_features(gsr_1k):
    """Skin conductance level and fast part (uS). PLACEHOLDER split (section 4 GSR is open).

    Level = low-pass 1 Hz. Fast part = level minus its 8 s running median (slow trend).
    """
    hz = TARGET_HZ["GSR"]
    gsr = downsample(gsr_1k, hz)
    times = sample_times(len(gsr), hz)
    level = filtfilt_nan(signal.butter(2, 1.0, btype="lowpass", fs=hz, output="sos"), gsr)
    trend = median_filter(np.nan_to_num(level, nan=np.nanmean(level) if np.isfinite(level).any() else 0),
                          size=round(GSR_TREND_S * hz) + 1, mode="nearest")
    a, b = np.searchsorted(times, [GRID_START_S, GRID_END_S])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return {
            "skin_level": to_grid(level, times),
            "skin_fast": to_grid(level - trend, times),
            "gsr_range_us": np.nanmax(level[a:b]) - np.nanmin(level[a:b]),
            "gsr_min_us": np.nanmin(level[a:b]),
        }


CURVES = (["heart_rate", "breath_rate", "breath_depth", "skin_level", "skin_fast"]
          + [f"eeg_{band}_{region}" for band in BANDS_HZ for region in REGIONS])


def trial_features(bdf_path, eeg_names, onset_s, prev_end_rel_s, next_onset_rel_s):
    """All feature columns of one trial, as a flat dict."""
    window = cut(bdf_path, eeg_names + ["ECG", "GSR"], onset_s + CUT_S[0], onset_s + CUT_S[1])
    resp = cut(bdf_path, ["Resp"], onset_s + RESP_CUT_S[0], onset_s + RESP_CUT_S[1])[0]
    n = len(eeg_names)
    out = {**eeg_features(window[:n], eeg_names), **heart_features(window[n]),
           **breath_features(resp), **skin_features(window[n + 1])}
    return to_columns(out, prev_end_rel_s, next_onset_rel_s)


def to_columns(features, prev_end_rel_s, next_onset_rel_s):
    """Flat columns: each curve on the grid (NaN while another video is on screen) and its window means."""
    outside = (GRID < prev_end_rel_s) | (GRID + 1 / GRID_HZ > next_onset_rel_s)  # another video
    row = {}
    for name, value in features.items():
        if name not in CURVES:
            row[name] = value
            continue
        curve = np.where(outside, np.nan, value)
        row.update({f"{name}@{t:+.2f}": v for t, v in zip(GRID, curve)})
        if not name.startswith("eeg_"):  # EEG windows are per channel, above
            for w, (start, end) in WINDOWS.items():
                row[f"{name}_{w}"] = mean_between(curve, GRID + 0.5 / GRID_HZ, start, end)
    return row


def neighbours(data_dir, participant):
    """prev_end_rel_s and next_onset_rel_s of every video event of a participant.

    Relative to the event's onset; from all video events of its file (also unlabelled
    ones). The previous end uses the planned duration (10 s), see trials.py.
    """
    paths = sorted((Path(data_dir) / "PREPROCESSED" / participant).glob("*_metadata.json"))
    columns = ["participant_id", "recording_day", "start_marker", "video", "prev_end_rel_s", "next_onset_rel_s"]
    if not paths:  # no released session
        return pd.DataFrame(columns=columns).astype({"recording_day": "Int64", "start_marker": int})
    events = pd.concat([load_events(p) for p in paths], ignore_index=True)
    events = events.sort_values(["file", "onset_s"])
    by_file = events.groupby("file")
    events["prev_end_rel_s"] = (by_file["offset_s"].shift(1) - events["onset_s"]).fillna(-np.inf)
    events["next_onset_rel_s"] = (by_file["onset_s"].shift(-1) - events["onset_s"]).fillna(np.inf)
    return events[columns]


def participant_table(data_dir, trials):
    """Feature rows of one participant's trials (all of them; NaN features without a recording)."""
    trials = trials.merge(neighbours(data_dir, trials["participant_id"].iloc[0]),
                          on=["participant_id", "recording_day", "start_marker", "video"], how="left")
    rows, off_rate = [], {}  # off_rate: file -> channels not at SFREQ, checked once per file
    for _, trial in trials.iterrows():
        row = {c: trial[c] for c in ID_COLUMNS}
        row["resp_pad_s"] = RESP_PAD_S  # marks files built with the long breathing margin
        bdf = Path(data_dir) / str(trial["file"])
        if trial["has_recording"] and bdf.is_file():
            names = eeg_channels(bdf)
            if bdf not in off_rate:
                rates = sample_rates(bdf, names + ["ECG", "Resp", "GSR"])
                off_rate[bdf] = {c: hz for c, hz in rates.items() if hz != SFREQ}
                if off_rate[bdf]:
                    print(f"NOT {SFREQ} Hz, features left NaN: {bdf.name}: "
                          f"{len(off_rate[bdf])} channels, rates {sorted(set(off_rate[bdf].values()))}", flush=True)
            row["not_1khz"] = bool(off_rate[bdf])
            if not off_rate[bdf]:
                row.update(trial_features(bdf, names, trial["onset_s"],
                                          trial["prev_end_rel_s"], trial["next_onset_rel_s"]))
        rows.append(row)
    return pd.DataFrame(rows)


def results_dir(out_dir, name):
    """Where per-participant files go: $HABS_WORK (kept between GPU jobs) if set, else out_dir."""
    root = Path(os.environ["HABS_WORK"]) if os.environ.get("HABS_WORK") else Path(out_dir)
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def has_all_files(data_dir, trials, participant):
    """True if every emotion-video BDF of this participant's trials is in data_dir.

    Participants without any recording (has_recording False everywhere) count as
    complete: their rows are written with NaN features.
    """
    files = trials.loc[(trials["participant_id"] == participant) & trials["has_recording"], "file"]
    return all((Path(data_dir) / f).is_file() for f in files.unique())


def run(data_dir, out_dir, group="discovery"):
    """Write <FOLDERS[group]>/P###.csv.gz for every participant of the group with files in data_dir.

    group="confirmation" is refused by load_trials until reports/frozen_choices.md
    exists (the freeze commit); its files go to a separate folder.

    One participant at a time; a participant whose file exists is skipped, so a
    killed job loses at most the participant it was writing (the file is written
    under a temporary name and renamed when complete). Errors are logged in
    progress.csv and the loop goes on. At the end, the files kept in $HABS_WORK
    (all jobs so far) are copied to out_dir, where they can be downloaded.
    """
    start = time.time()
    if not (Path(data_dir) / "labels_train.csv").is_file():
        print(f"No labels_train.csv in {data_dir}: nothing to do (sample/ has none).", flush=True)
        return
    trials = load_trials(group, data_dir=data_dir)  # confirmation: PermissionError before the freeze
    folder = results_dir(out_dir, FOLDERS[group])
    present = sorted(p for p in trials["participant_id"].unique() if has_all_files(data_dir, trials, p))
    print(f"{len(present)} {group} participants with all their files in {data_dir}; "
          f"writing to {folder} ({len(list(folder.glob('P*.csv.gz')))} files already there)", flush=True)
    progress = []
    for participant in present:
        target = folder / f"{participant}.csv.gz"
        began = time.time()
        if target.is_file():
            status = "already done"
        elif began - start > TIME_BUDGET_S:
            status = "not started (time budget)"
        else:
            try:
                table = participant_table(data_dir, trials[trials["participant_id"] == participant])
                partial = target.with_name(target.name + ".partial")
                table.to_csv(partial, index=False, float_format="%.6g", compression="gzip")
                os.replace(partial, target)
                status = f"ok, {len(table)} trials"
            except Exception as error:
                traceback.print_exc()
                status = f"error: {type(error).__name__}: {error}"
        seconds = round(time.time() - began, 1)
        progress.append({"participant_id": participant, "status": status, "seconds": seconds})
        print(f"{participant}: {status} ({seconds} s)", flush=True)
    pd.DataFrame(progress).to_csv(Path(out_dir) / f"{folder.name}_progress.csv", index=False)
    copy_to_out(folder, out_dir)


BREATH_PREFIXES = ("breath_rate", "breath_depth", "resp_n_breaths")


def patch_breath(data_dir, out_dir, group="discovery"):
    """Recompute only the breathing columns of the participant files already written (26 Nov fix).

    Files built before RESP_PAD_S existed used a 2 s margin, which biased breath_rate and
    breath_depth near the grid edges. Rebuilding the whole table would mean several 1-hour
    jobs (the EEG), and run() skips files that exist. This reads only the Resp channel,
    replaces the breath_* and resp_n_breaths columns, keeps every other column as it is, and
    adds resp_pad_s. A file that already has resp_pad_s == RESP_PAD_S is skipped, so the
    job resumes like run(). Onsets come from load_trials (the table stores them rounded).
    """
    start = time.time()
    data_dir = Path(data_dir)
    trials = load_trials(group, data_dir=data_dir)[JOIN_KEY + ["file", "onset_s"]]
    trials = trials.rename(columns={"onset_s": "onset_exact_s"})
    trials["start_marker"] = pd.to_numeric(trials["start_marker"], errors="coerce").astype("Int64")
    folder = results_dir(out_dir, FOLDERS[group])
    files = sorted(folder.glob("P*.csv.gz"))
    print(f"breath patch: {len(files)} files in {folder}", flush=True)
    progress = []
    for target in files:
        began = time.time()
        table = pd.read_csv(target)
        if "resp_pad_s" in table and (table["resp_pad_s"] == RESP_PAD_S).all():
            status = "already patched"
        elif began - start > TIME_BUDGET_S:
            status = "not started (time budget)"
        else:
            try:
                status = _patch_file(table, trials, data_dir, target)
            except Exception as error:
                traceback.print_exc()
                status = f"error: {type(error).__name__}: {error}"
        seconds = round(time.time() - began, 1)
        progress.append({"participant_id": target.name.split(".")[0], "status": status, "seconds": seconds})
        print(f"{target.name}: {status} ({seconds} s)", flush=True)
    pd.DataFrame(progress).to_csv(Path(out_dir) / f"{folder.name}_breath_patch_progress.csv", index=False)
    copy_to_out(folder, out_dir)


def _patch_file(table, trials, data_dir, target):
    """Replace the breathing columns of one participant file in place (atomic rename).

    Rows with a 1 kHz recording are recomputed; the others keep their NaN. A missing BDF
    raises, so that a file is never marked as patched with old breathing values in it.
    """
    columns = [c for c in table.columns if c.startswith(BREATH_PREFIXES)]
    key = table[JOIN_KEY].assign(start_marker=pd.to_numeric(table["start_marker"], errors="coerce").astype("Int64"))
    exact = key.merge(trials, on=JOIN_KEY, how="left", validate="one_to_one")
    flag = lambda c: table[c].fillna(False).astype(bool) if c in table else pd.Series(False, index=table.index)
    todo = np.flatnonzero(flag("has_recording") & ~flag("not_1khz"))
    for i in todo:
        bdf = Path(data_dir) / str(exact.at[i, "file"])
        if not bdf.is_file():
            raise FileNotFoundError(f"{bdf} (trial {table.at[i, 'start_marker']})")
        onset = exact.at[i, "onset_exact_s"]
        resp = cut(bdf, ["Resp"], onset + RESP_CUT_S[0], onset + RESP_CUT_S[1])[0]
        new = to_columns(breath_features(resp), table.at[i, "prev_end_rel_s"], table.at[i, "next_onset_rel_s"])
        table.loc[i, columns] = [new[c] for c in columns]
    table = table.assign(resp_pad_s=RESP_PAD_S)  # assign: one copy, no fragmentation warning
    partial = target.with_name(target.name + ".partial")
    table.to_csv(partial, index=False, float_format="%.6g", compression="gzip")
    os.replace(partial, target)
    return f"patched, {len(todo)} of {len(table)} trials recomputed"


def copy_to_out(folder, out_dir):
    """Copy every participant file of the $HABS_WORK folder into the same folder name in out_dir.

    `habs get` and the results link only show a job's out_dir, not $HABS_WORK.
    Nothing to do when the files are already in out_dir (local runs).
    """
    target = Path(out_dir) / folder.name
    if target.resolve() == folder.resolve():
        return
    target.mkdir(parents=True, exist_ok=True)
    files = sorted(folder.glob("P*.csv.gz"))
    for path in files:
        shutil.copy2(path, target / path.name)
    megabytes = sum(p.stat().st_size for p in files) / 1e6
    print(f"copied {len(files)} participant files ({megabytes:.1f} MB) to {target}", flush=True)


def load_feature_table(folder):
    """All per-participant files of a folder, as one table."""
    table = pd.concat([pd.read_csv(p) for p in sorted(Path(folder).glob("P*.csv.gz"))], ignore_index=True)
    if "not_1khz" not in table:  # every file was built before the column existed
        table = table.assign(not_1khz=pd.NA)
    # Files built before 22 Nov evening have no not_1khz column: their recordings were all read at 1 kHz.
    table.loc[table["has_recording"] & table["not_1khz"].isna(), "not_1khz"] = False
    return table


if __name__ == "__main__":  # python feature_table.py <data_dir> <out_dir>
    import sys

    run(Path(sys.argv[1]), Path(sys.argv[2]))
