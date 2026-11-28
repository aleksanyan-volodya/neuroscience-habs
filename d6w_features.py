"""D6 part 1, step 1: EEG numbers in five time windows and body numbers in two halves, per video trial.

Question of part 1 (plan of 28 Nov 2026): does the EEG react early in the video and the body later (H1)?
Does the flash at the start of the clip change the EEG score (H2)? This file builds the numbers. The
normalisation and the models are in d6w_models.py.

For each labelled trial, the 10 s of the video (onset_s to onset_s + 10 s, as in d6e_features.py).

EEG: the 310 numbers of d6e_features.py (62 channels x 5 bands, log10 power, Welch 2 s segments with
50 % overlap), computed in five windows, in seconds after the onset:

    0_10   the whole video, the flash included. It is the window of E1: its numbers are the same.
    1_10   the video without its first second (rule of the team: no flash)
    1_4, 4_7, 7_10   three windows of 3 s. A 3 s window holds only 2 Welch segments: its numbers are noisier.

Body: 8 numbers, from the same 10 s:

    ecg_hr_h1, ecg_hr_h2             mean heart rate of the first and of the second 5 s
    gsr_scl_mean_h1, gsr_scl_mean_h2     mean skin level of the first and of the second 5 s
    gsr_scl_slope_h1, gsr_scl_slope_h2   slope of the skin level of the first and of the second 5 s
    resp_rate, resp_amp              breathing rate and amplitude over the 10 s (a 5 s piece holds less than 2 breaths)

The 5 body numbers over the 10 s (body_10) are NOT computed here: they are the columns of d6_features.csv.
The functions of d6_01_features.py are used as they are, on 5 s pieces. A feature that cannot be computed
is NaN, never 0. A heart rate needs 4 regular beat intervals: on 5 s it is NaN more often than on 10 s.

Nothing is normalised here: the numbers are raw (log10 power, bpm, uS). d6w_models.py z-scores them within
each participant or within each session, so that the two normalisations use the same numbers.

A trial whose EEG window has a NaN anywhere (cut by the end of the file) has NaN in all windows, as in
d6e_features.py: every window keeps the same trials. The body numbers of that trial are still computed.

Run from the repository root, after d6_01_features.py:

    python d6w_features.py --features out/d6_features.csv --out out/d6w_brain.npy

Writes d6w_brain.npy (n_trials, 5 windows, 310), d6w_halves.npy (n_trials, 8) and d6w_index.csv (the trial
keys and the file of each trial, to check that the arrays and the table go together). Row i = row i of the table.
"""

import argparse
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from d6_01_features import breathing_features, heart_rate, scl_features
from d6e_features import BANDS_HZ, N_CHANNELS, channel_names_read, check_channels, column_names, log_band_powers
from epochs import TARGET_HZ, cut, downsample, eeg_channels
from labels import DATA_DIR
from trials import KEY, match_trials

WINDOW_S = 10.0
BRAIN_WINDOWS = {"0_10": (0.0, 10.0), "1_10": (1.0, 10.0), "1_4": (1.0, 4.0), "4_7": (4.0, 7.0), "7_10": (7.0, 10.0)}
N_NUMBERS = N_CHANNELS * len(BANDS_HZ)  # 310
BODY_CHANNELS = ["ECG", "Resp", "GSR"]  # read after the 62 EEG channels, in this order
HALF_COLUMNS = ["ecg_hr_h1", "ecg_hr_h2", "gsr_scl_mean_h1", "gsr_scl_mean_h2", "gsr_scl_slope_h1",
                "gsr_scl_slope_h2", "resp_rate", "resp_amp"]


def brain_windows(eeg):
    """The 310 numbers of each window: array (5, 310). eeg: array (62, 2500), 10 s at 250 Hz."""
    fs = TARGET_HZ["EEG"]
    out = np.empty((len(BRAIN_WINDOWS), N_NUMBERS))
    for k, (start, end) in enumerate(BRAIN_WINDOWS.values()):
        out[k] = log_band_powers(eeg[:, round(start * fs) : round(end * fs)], fs).reshape(-1)
    return out


def body_halves(ecg, resp, gsr):
    """The 8 body numbers of one trial (HALF_COLUMNS). Each argument: the 10 s of one channel at 1 kHz.

    A channel with a NaN in the window gives NaN for its numbers. A GSR with no change at all in the 10 s
    (a sensor that records nothing) gives NaN, as in d6_01_features.trial_features.
    """
    out = np.full(len(HALF_COLUMNS), np.nan)
    if not np.isnan(ecg).any():
        fs = TARGET_HZ["ECG"]
        ecg = downsample(ecg[None, :], fs)[0]
        half = len(ecg) // 2
        out[0], out[1] = heart_rate(ecg[:half], fs)[0], heart_rate(ecg[half:], fs)[0]
    if not np.isnan(gsr).any() and np.ptp(gsr) != 0:
        fs = TARGET_HZ["GSR"]
        gsr = downsample(gsr[None, :], fs)[0]
        half = len(gsr) // 2
        mean_1, slope_1 = scl_features(gsr[:half], fs)
        mean_2, slope_2 = scl_features(gsr[half:], fs)
        out[2], out[3], out[4], out[5] = mean_1, mean_2, slope_1, slope_2
    if not np.isnan(resp).any():
        fs = TARGET_HZ["Resp"]
        rate, amplitude, _ = breathing_features(downsample(resp[None, :], fs)[0], fs)
        out[6], out[7] = rate, amplitude
    return out


def trial_numbers(window, n_eeg):
    """Numbers of one trial. window: array (n_eeg + 3, n_samples) at 1 kHz, rows = EEG channels, ECG, Resp, GSR.

    Returns (array (5, 310), array (8,)).
    """
    brain = np.full((len(BRAIN_WINDOWS), N_NUMBERS), np.nan)
    eeg = window[:n_eeg]
    if not np.isnan(eeg).any():
        brain = brain_windows(downsample(eeg, TARGET_HZ["EEG"]))
    return brain, body_halves(*window[n_eeg:])


def session_files(table, trials):
    """The file (= the session) of each row of `table`, from the metadata of `trials`. NaN if the trial has none."""
    table = table.reset_index(drop=True)
    return table[KEY].merge(trials[KEY + ["file"]], on=KEY, how="left", validate="many_to_one")["file"]


def build_windows(data_dir, table, trials):
    """The numbers of each row of `table`: (array (n, 5, 310), array (n, 8), the file of each row).

    table: trials with the columns of KEY, onset_s and in_file (as in d6_features.csv).
    A trial that cannot be computed stays NaN. A session where a channel is not at 1 kHz stays NaN
    for all its trials (nothing of it is kept), as in d6e_features.py.
    """
    table = table.reset_index(drop=True)
    files = session_files(table, trials)
    brain = np.full((len(table), len(BRAIN_WINDOWS), N_NUMBERS), np.nan)
    halves = np.full((len(table), len(HALF_COLUMNS)), np.nan)
    todo = table[table["in_file"].astype(bool) & files.notna()]
    for file, group in todo.groupby(files[todo.index]):
        path = Path(data_dir) / file
        if not path.is_file():
            print(f"WARNING: file not found, its {len(group)} trials stay NaN: {path}", flush=True)
            continue
        names = eeg_channels(path)
        check_channels(names, file)
        try:
            for index, row in group.iterrows():
                window = cut(path, names + BODY_CHANNELS, row["onset_s"], row["onset_s"] + WINDOW_S)
                brain[index], halves[index] = trial_numbers(window, len(names))
        except ValueError as error:
            if "Hz channel" not in str(error):  # only the sampling-rate refusal of epochs.cut is skipped
                raise
            print(f"SKIPPED (channel not at 1 kHz): {file}: {error}", flush=True)
            brain[group.index], halves[group.index] = np.nan, np.nan
    return brain, halves, files.to_numpy(dtype=object)


def halves_path(brain_path):
    """d6w_brain.npy -> d6w_halves.npy"""
    brain_path = Path(brain_path)
    return brain_path.with_name(brain_path.stem.removesuffix("_brain") + "_halves.npy")


def index_path(brain_path):
    """d6w_brain.npy -> d6w_index.csv"""
    brain_path = Path(brain_path)
    return brain_path.with_name(brain_path.stem.removesuffix("_brain") + "_index.csv")


def columns_path(brain_path):
    """d6w_brain.npy -> d6w_columns.csv"""
    brain_path = Path(brain_path)
    return brain_path.with_name(brain_path.stem.removesuffix("_brain") + "_columns.csv")


def save_participant(data_dir, table, trials, path):
    """process.py, JOB "windows_models": save the numbers of one participant in `path` (a .npz file).

    An error here must not remove the features of the participant: the numbers stay NaN.
    """
    try:
        brain, halves, files = build_windows(data_dir, table, trials)
    except Exception:
        traceback.print_exc()
        print(f"WARNING: no window numbers for this participant, {len(table)} trials stay NaN.", flush=True)
        brain = np.full((len(table), len(BRAIN_WINDOWS), N_NUMBERS), np.nan)
        halves = np.full((len(table), len(HALF_COLUMNS)), np.nan)
        files = np.full(len(table), "", dtype=object)
    names = np.array([f if isinstance(f, str) else "" for f in files], dtype=str)
    np.savez(path, brain=brain, halves=halves, files=names)


def join(per_participant, ids, tables, out_dir):
    """Put the numbers of all participants in out_dir (d6w_brain.npy, d6w_halves.npy, d6w_index.csv, d6w_columns.csv).

    The order is the one of d6_features.csv. Returns the path of d6w_brain.npy, or None if part 1 cannot be
    run (a message says why). The per-participant files are deleted once the joint files are written.
    """
    paths = [Path(per_participant) / f"{pid}_win.npz" for pid in ids]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        print(f"Part 1 not run: {len(missing)} participant(s) without a file of window numbers "
              f"(for example {missing[:3]}).", flush=True)
        return None
    total = sum(len(t) for t in tables)
    brain = np.empty((total, len(BRAIN_WINDOWS), N_NUMBERS))
    halves = np.empty((total, len(HALF_COLUMNS)))
    files = []
    start = 0
    for path, table in zip(paths, tables):
        part = np.load(path)
        if part["brain"].shape != (len(table), len(BRAIN_WINDOWS), N_NUMBERS) or len(part["halves"]) != len(table):
            print(f"Part 1 not run: {path.name} has shape {part['brain'].shape} for {len(table)} trials "
                  f"(expected {(len(table), len(BRAIN_WINDOWS), N_NUMBERS)}).", flush=True)
            return None
        brain[start : start + len(table)] = part["brain"]
        halves[start : start + len(table)] = part["halves"]
        files.extend(part["files"].tolist())
        start += len(table)
    target = Path(out_dir) / "d6w_brain.npy"
    np.save(target, brain)
    np.save(halves_path(target), halves)
    index = pd.concat([t[KEY] for t in tables], ignore_index=True)
    index["file"] = files
    index.to_csv(index_path(target), index=False)
    channels = channel_names_read()
    if channels:
        pd.Series(column_names(channels), name="column").to_csv(columns_path(target), index=False)
    for path in paths:
        path.unlink()
    done = int(np.isfinite(brain[:, 0]).any(axis=1).sum())
    print(f"Window numbers: {done} of {total} trials have the 310 EEG numbers ({target.name}).", flush=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, default=Path("out") / "d6_features.csv")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=Path("out") / "d6w_brain.npy")
    args = parser.parse_args()

    table = pd.read_csv(args.features)
    brain, halves, files = build_windows(args.data_dir, table, match_trials(args.data_dir))
    if not channel_names_read():
        sys.exit("No EEG channel list was read: no trial inside a file, or no BDF file in the data folder.")
    done = np.isfinite(brain[:, 0]).any(axis=1)
    print(f"{int(done.sum())} of {len(table)} trials have the 310 numbers in the five windows.")
    print("Share of NaN among the trials that have them, per window:")
    for k, name in enumerate(BRAIN_WINDOWS):
        print(f"  {name}: {np.isnan(brain[done, k]).mean():.4f}")
    print("Share of NaN of the body numbers, among the trials inside a file:")
    inside = table["in_file"].to_numpy(dtype=bool)
    print(pd.Series(np.isnan(halves[inside]).mean(axis=0), index=HALF_COLUMNS).round(3).to_string())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, brain)
    np.save(halves_path(args.out), halves)
    index = table[KEY].copy()
    index["file"] = files
    index.to_csv(index_path(args.out), index=False)
    pd.Series(column_names(channel_names_read()), name="column").to_csv(columns_path(args.out), index=False)
    print(f"Saved: {args.out} {brain.shape}, {halves_path(args.out)} {halves.shape}, {index_path(args.out)}")


if __name__ == "__main__":
    main()
