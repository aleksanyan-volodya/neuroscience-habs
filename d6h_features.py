"""D6 part 5, step 1: heart rate variability (HRV) of the 10 s of each video trial, from the ECG.

Question (plan of 30 Nov 2026): the body block of D6 holds ONE number for the ECG, the mean heart rate
(ecg_hr, d6_01_features.py). Does another representation of the same ECG add something? This file builds two
HRV numbers per trial with numpy and scipy only (no new dependency). The models are in d6h_models.py.

The beats are found exactly as in d6_01_features.heart_rate (band-pass 5-20 Hz, R peaks with find_peaks, the same
limits for an interval, the same tests of regularity), on the same ECG at 250 Hz. The constants are imported, not
copied. Then, from the beat-to-beat intervals (in ms) that passed the tests:

    ecg_lnrmssd   ln of the RMSSD: root mean square of the differences between SUCCESSIVE intervals.
                  Only two neighbouring valid intervals make a pair: an interval that was dropped is not
                  jumped over (its two neighbours are not successive beats). At least 3 pairs, else NaN.
    ecg_lnsdnn    ln of the SDNN: standard deviation (n - 1) of the valid intervals. At least 4 intervals (as for
                  the heart rate), else NaN.

The natural logarithm is the usual scale of these numbers (they are skewed to the right). A value of 0 gives NaN
(never a fake value). RMSSD is the number that the literature supports on a recording of 10 s at rest; SDNN is
less reliable (Munoz et al. 2015, PLoS ONE 10:e0138921; "Reliability of Ultra-Short ECG Indices for Heart Rate
Variability", Ann Noninvasive Electrocardiol 2011, 16:117-122).
Our viewers watch videos and breathe freely: that support is not a proof for this data.

Limits: the R peak is found on a grid of 4 ms (250 Hz), so a difference of two intervals has a noise of the order of
a few ms, small against a typical RMSSD of tens of ms; 10 to 13 intervals in 10 s, so both numbers are noisy;
no frequency-domain number (LF/HF): a window of 10 s is too short for it.

Per trial the file holds 4 numbers (HRV_COLUMNS):

    ecg_lnrmssd, ecg_lnsdnn   the two numbers above
    window_complete           1 if the ECG window of the trial has no NaN, else 0. A window cut by the end of
                              the file has NaN in all channels, the EEG too: this is the rule that d6e_features.py
                              uses to drop a trial, so the models keep the same trials as E1 without reading the EEG.
    hr_again                  mean heart rate from the intervals used here; it must be equal to ecg_hr of
                              d6_features.csv (checked in d6h_models.py).

Nothing is normalised here: d6h_models.py z-scores each number within each participant, as for the 5 body numbers.

Run from the repository root, after d6_01_features.py:

    python d6h_features.py --features out/d6_features.csv --out out/d6h_hrv.npy

Writes d6h_hrv.npy (n_trials, 4) and d6h_index.csv (the trial keys, to check that the array and the table go
together). Row i = row i of the table.
"""

import argparse
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

from d6_01_features import (MIN_REGULAR_SHARE, MIN_RR_INTERVALS, PEAK_DISTANCE_S, RR_MAX_S, RR_MIN_S, RR_TOLERANCE,
                            WINDOW_S)
from d6w_features import session_files
from epochs import TARGET_HZ, cut, downsample
from labels import DATA_DIR
from trials import KEY, match_trials

HRV_COLUMNS = ["ecg_lnrmssd", "ecg_lnsdnn", "window_complete", "hr_again"]
MIN_SUCCESSIVE_PAIRS = 3  # pairs of neighbouring valid intervals needed for the RMSSD


def beat_intervals(ecg, fs):
    """(all beat-to-beat intervals in s, mask of the valid ones), or None when the heart rate would be NaN.

    ecg: the 10 s of the ECG at fs Hz. The steps and the tests are those of d6_01_features.heart_rate; a window
    that gives NaN there gives None here, and the other way round.
    """
    x = ecg - np.median(ecg)
    b, a = signal.butter(2, [5, 20], btype="band", fs=fs)
    y = signal.filtfilt(b, a, x)
    if abs(y.min()) > abs(y.max()):  # R wave stored upside down
        y = -y
    height = 0.5 * np.percentile(y, 99)
    if not np.isfinite(height) or height <= 0:
        return None
    peaks, _ = signal.find_peaks(y, height=height, distance=int(PEAK_DISTANCE_S * fs))
    rr = np.diff(peaks) / fs
    in_range = (rr >= RR_MIN_S) & (rr <= RR_MAX_S)
    if in_range.sum() < MIN_RR_INTERVALS:
        return None
    median = np.median(rr[in_range])
    valid = in_range & (np.abs(rr - median) <= RR_TOLERANCE * median)
    if valid.sum() < MIN_RR_INTERVALS or valid.sum() / in_range.sum() < MIN_REGULAR_SHARE:
        return None
    return rr, valid


def successive_rmssd(ms, valid):
    """RMSSD (ms) of the intervals `ms`, from the pairs of NEIGHBOURING intervals that are both valid; NaN if fewer
    than MIN_SUCCESSIVE_PAIRS pairs. An invalid interval between two valid ones breaks the chain: the two valid
    ones are not successive beats, and their difference is not used."""
    pairs = valid[:-1] & valid[1:]
    diffs = np.diff(ms)[pairs]
    return float(np.sqrt(np.mean(diffs**2))) if len(diffs) >= MIN_SUCCESSIVE_PAIRS else np.nan


def hrv_numbers(ecg, fs):
    """(ln RMSSD, ln SDNN, mean heart rate in bpm) of one window; NaN for a number that cannot be computed.

    The intervals are in ms. The RMSSD uses only pairs of SUCCESSIVE valid intervals.
    """
    found = beat_intervals(ecg, fs)
    if found is None:
        return np.nan, np.nan, np.nan
    rr, valid = found
    ms = rr * 1000.0
    sdnn = float(np.std(ms[valid], ddof=1))
    rmssd = successive_rmssd(ms, valid)
    log = lambda value: float(np.log(value)) if np.isfinite(value) and value > 0 else np.nan  # noqa: E731
    return log(rmssd), log(sdnn), 60.0 / rr[valid].mean()


def trial_hrv(window):
    """The 4 numbers of one trial (HRV_COLUMNS). window: the 10 s of the ECG at 1 kHz, array (n_samples,)."""
    out = np.full(len(HRV_COLUMNS), np.nan)
    out[2] = 0.0
    if np.isnan(window).any():
        return out
    out[2] = 1.0
    ecg = downsample(window[None, :], TARGET_HZ["ECG"])[0]
    out[0], out[1], out[3] = hrv_numbers(ecg, TARGET_HZ["ECG"])
    return out


def build_hrv(data_dir, table, trials):
    """The numbers of each row of `table`: array (n, 4), columns HRV_COLUMNS.

    table: trials with the columns of KEY, onset_s and in_file (as in d6_features.csv). Only the ECG is read.
    A trial outside its file, or in a session where a channel is not at 1 kHz, keeps NaN and window_complete 0.
    """
    table = table.reset_index(drop=True)
    files = session_files(table, trials)
    out = np.full((len(table), len(HRV_COLUMNS)), np.nan)
    out[:, 2] = 0.0
    todo = table[table["in_file"].astype(bool) & files.notna()]
    for file, group in todo.groupby(files[todo.index]):
        path = Path(data_dir) / file
        if not path.is_file():
            print(f"WARNING: file not found, its {len(group)} trials stay NaN: {path}", flush=True)
            continue
        try:
            for index, row in group.iterrows():
                out[index] = trial_hrv(cut(path, ["ECG"], row["onset_s"], row["onset_s"] + WINDOW_S)[0])
        except ValueError as error:
            if "Hz channel" not in str(error):  # only the sampling-rate refusal of epochs.cut is skipped
                raise
            print(f"SKIPPED (channel not at 1 kHz): {file}: {error}", flush=True)
            out[group.index] = np.nan
            out[group.index, 2] = 0.0
    return out


def index_path(hrv_path):
    """d6h_hrv.npy -> d6h_index.csv"""
    hrv_path = Path(hrv_path)
    return hrv_path.with_name(hrv_path.stem.removesuffix("_hrv") + "_index.csv")


def save_participant(data_dir, table, trials, path):
    """process.py, JOB "hrv_models": save the numbers of one participant in `path` (a .npy file).

    An error here must not remove the features of the participant: the numbers stay NaN.
    """
    try:
        values = build_hrv(data_dir, table, trials)
    except Exception:
        traceback.print_exc()
        print(f"WARNING: no HRV number for this participant, {len(table)} trials stay NaN.", flush=True)
        values = np.full((len(table), len(HRV_COLUMNS)), np.nan)
        values[:, 2] = 0.0
    np.save(path, values)


def join(per_participant, ids, tables, out_dir):
    """Put the numbers of all participants in out_dir (d6h_hrv.npy, d6h_index.csv), in the order of d6_features.csv.

    Returns the path of d6h_hrv.npy, or None if part 5 cannot be run (a message says why). The per-participant
    files are deleted once the joint files are written.
    """
    paths = [Path(per_participant) / f"{pid}_hrv.npy" for pid in ids]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        print(f"Part 5 not run: {len(missing)} participant(s) without a file of HRV numbers "
              f"(for example {missing[:3]}).", flush=True)
        return None
    total = sum(len(t) for t in tables)
    values = np.empty((total, len(HRV_COLUMNS)))
    start = 0
    for path, table in zip(paths, tables):
        part = np.load(path)
        if part.shape != (len(table), len(HRV_COLUMNS)):
            print(f"Part 5 not run: {path.name} has shape {part.shape} for {len(table)} trials "
                  f"(expected {(len(table), len(HRV_COLUMNS))}).", flush=True)
            return None
        values[start : start + len(table)] = part
        start += len(table)
    target = Path(out_dir) / "d6h_hrv.npy"
    np.save(target, values)
    pd.concat([t[KEY] for t in tables], ignore_index=True).to_csv(index_path(target), index=False)
    for path in paths:
        path.unlink()
    done = int(np.isfinite(values[:, 0]).sum())
    print(f"HRV numbers: {done} of {total} trials have a RMSSD ({target.name}).", flush=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, default=Path("out") / "d6_features.csv")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=Path("out") / "d6h_hrv.npy")
    args = parser.parse_args()

    table = pd.read_csv(args.features)
    values = build_hrv(args.data_dir, table, match_trials(args.data_dir))
    inside = table["in_file"].to_numpy(dtype=bool)
    print(f"{int((values[:, 2] == 1).sum())} of {len(table)} trials have a complete ECG window.")
    print("Share of NaN among the trials inside a file:")
    print(pd.Series(np.isnan(values[inside]).mean(axis=0), index=HRV_COLUMNS).round(3).to_string())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, values)
    table[KEY].to_csv(index_path(args.out), index=False)
    print(f"Saved: {args.out} {values.shape}, {index_path(args.out)}")


if __name__ == "__main__":
    main()
