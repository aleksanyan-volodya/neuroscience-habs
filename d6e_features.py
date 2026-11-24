"""D6 experiments E1-E3, step 1: 310 EEG band-power numbers per video trial.

Question of E1-E3: is the low R2 of the EEG due to its representation (5 features) or to the
model (ridge)? This file builds the richer representation. The models are in other files.

For each labelled trial: the 10 s of the video (onset_s to onset_s + 10 s, as in
d6_01_features.py and d6b_01_covariances.py), the 62 EEG channels of PREPROCESSED at 250 Hz,
and for each channel the power in 5 bands: 62 x 5 = 310 numbers.

    delta 0.5-4 Hz, theta 4-8 Hz, alpha 8-13 Hz, beta 13-30 Hz, gamma 30-45 Hz

How a number is computed (same method as d6_01_features.band_power, for 62 channels):
- Welch estimate, 2 s segments, 50 % overlap (bins of 0.5 Hz);
- power of a band = sum of the PSD bins in [low, high[ times the bin width. The upper edge
  is excluded, so a bin on a shared edge (4, 8, 13, 30 Hz) is counted in ONE band only;
- log10 of the power, in the unit stored in PREPROCESSED (the z-score below removes the scale);
- a power equal to 0 (flat channel) gives NaN, never a fake value;
- a trial with a NaN anywhere in its window (cut by the end of the file) has NaN in all 310
  numbers. NaN is not imputed here: the model step replaces it with a training median.

Then each of the 310 columns is z-scored within each participant, over all of his trials
(all sessions together, NaN ignored). It uses no rating and no statistic of another
participant. It does use the trials of the test fold of that participant: this is the same
transductive choice as the 5 features of d6_01_features.py. Write it as a limit in the report.

Column order: channel by channel, the 5 bands of a channel together
(index = channel * 5 + band). column_names() gives the names, for example eeg_O1_alpha_log.

Window and bands are fixed here. The 5 EEG features of d6_01_features.py use other bands
(theta 4-7, alpha 8-12) and 5 channels: the two sets are not the same bands.

Run from the repository root, after d6_01_features.py:

    python d6e_features.py --features out/d6_features.csv --out out/d6e_eeg310.npy

Writes the array (n_trials, 310) with row i = row i of the table, `<out stem>_index.csv`
(the trial keys, to check that the array and the table go together) and
`<out stem>_columns.csv` (the 310 names).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

from d6_01_features import zscore_within
from epochs import TARGET_HZ, cut, downsample, eeg_channels
from labels import DATA_DIR
from trials import KEY, match_trials

WINDOW_S = 10.0
BANDS_HZ = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
WELCH_SEGMENT_S = 2.0
N_CHANNELS = 62

_first_channels = []  # channel list of the first session read; every other session must match it


def check_channels(names, file):
    """The 310 columns only make sense if every session has the same channels in the same order."""
    if len(names) != N_CHANNELS:
        raise ValueError(f"{file}: {len(names)} EEG channels, expected {N_CHANNELS}.")
    if not _first_channels:
        _first_channels.append(list(names))
    elif list(names) != _first_channels[0]:
        raise ValueError(f"{file}: the EEG channels differ (names or order) from the first session read.")


def channel_names_read():
    """The EEG channel names of the sessions read so far (empty list if none was read yet)."""
    return list(_first_channels[0]) if _first_channels else []


def column_names(channels):
    """Names of the numbers, in the order of log_band_powers(...).reshape(-1)."""
    return [f"eeg_{channel}_{band}_log" for channel in channels for band in BANDS_HZ]


def log_band_powers(eeg, fs):
    """log10 of the power of each channel in each band: array (n_channels, n_bands).

    eeg: array (n_channels, n_samples) sampled at fs. NaN where the power is 0.
    """
    nperseg = int(WELCH_SEGMENT_S * fs)
    freqs, psd = signal.welch(eeg, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
    df = freqs[1] - freqs[0]
    out = np.empty((eeg.shape[0], len(BANDS_HZ)))
    for k, (low, high) in enumerate(BANDS_HZ.values()):
        keep = (freqs >= low) & (freqs < high)
        power = psd[:, keep].sum(axis=-1) * df
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:, k] = np.where(power > 0, np.log10(power), np.nan)
    return out


def build_log_powers(data_dir, table, trials):
    """log10 band powers of each row of `table`: array (len(table), 62 * 5), NOT z-scored.

    table: trials with the columns of KEY, onset_s and in_file (as in d6_features.csv).
    trials: the result of match_trials(data_dir); it gives the file of each trial.
    A trial that cannot be computed stays NaN. A session where a channel is not at 1 kHz
    stays NaN for all its trials (nothing of it is kept), as in d6b_01_covariances.py.
    """
    table = table.reset_index(drop=True)
    files = table[KEY].merge(trials[KEY + ["file"]], on=KEY, how="left", validate="many_to_one")["file"]
    out = np.full((len(table), N_CHANNELS * len(BANDS_HZ)), np.nan)
    todo = table[table["in_file"].astype(bool) & files.notna()]
    for file, group in todo.groupby(files[todo.index]):
        path = Path(data_dir) / file
        if not path.is_file():
            print(f"WARNING: file not found, its {len(group)} trials stay NaN: {path}", flush=True)
            continue
        names = eeg_channels(path)
        check_channels(names, file)
        rows, values = [], []
        try:
            for index, row in group.iterrows():
                raw = cut(path, names, row["onset_s"], row["onset_s"] + WINDOW_S)
                eeg = downsample(raw, TARGET_HZ["EEG"])
                if not np.isnan(eeg).any():
                    rows.append(index)
                    values.append(log_band_powers(eeg, TARGET_HZ["EEG"]).reshape(-1))
        except ValueError as error:
            if "Hz channel" not in str(error):  # only the sampling-rate refusal of epochs.cut is skipped
                raise
            print(f"SKIPPED (channel not at 1 kHz): {file}: {error}", flush=True)
            continue
        if rows:
            out[rows] = np.stack(values)
    return out


def zscore_by_participant(values, participants):
    """z-score of each column within each participant (same function as d6_01_features.zscore_within).

    values: array (n_trials, n_columns); participants: the participant id of each row.
    NaN ignored; NaN if the standard deviation is 0 or the participant has one trial.
    """
    names = [f"c{i}" for i in range(values.shape[1])]
    frame = pd.DataFrame(values, columns=names)
    frame["participant_id"] = np.asarray(participants)
    return zscore_within(frame, names).to_numpy()


def build_features(data_dir, table, trials):
    """The 310 z-scored numbers of each row of `table`: array (len(table), 310).

    The z-score is computed within each participant of `table`. Give it all the trials of a
    participant (the table of one participant, or the whole table), never a part of them.
    """
    table = table.reset_index(drop=True)
    return zscore_by_participant(build_log_powers(data_dir, table, trials), table["participant_id"])


def index_path(path):
    path = Path(path)
    return path.with_name(path.stem + "_index.csv")


def columns_path(path):
    path = Path(path)
    return path.with_name(path.stem + "_columns.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, default=Path("out") / "d6_features.csv")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=Path("out") / "d6e_eeg310.npy")
    args = parser.parse_args()

    table = pd.read_csv(args.features)
    values = build_features(args.data_dir, table, match_trials(args.data_dir))
    if not channel_names_read():
        sys.exit("No EEG channel list was read: no trial inside a file, or no BDF file in the data folder.")
    inside = table["in_file"].to_numpy(dtype=bool)
    done = np.isfinite(values).any(axis=1)
    print(f"{int(done.sum())} of {len(table)} trials have the 310 numbers "
          f"({int((inside & ~done).sum())} trials inside a file have none).")
    print(f"Share of NaN among the trials that have them: {np.isnan(values[done]).mean():.4f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, values)
    table[KEY].to_csv(index_path(args.out), index=False)
    pd.Series(column_names(channel_names_read()), name="column").to_csv(columns_path(args.out), index=False)
    print(f"Saved: {args.out} {values.shape}, {index_path(args.out)}, {columns_path(args.out)}")


if __name__ == "__main__":
    main()
