"""D6 experiment B, step 1: one 62-channel EEG covariance matrix per video trial.

Reads the trial table of d6_01_features.py (out/d6_features.csv), cuts the EEG window of
every trial from PREPROCESSED (62 channels, 250 Hz, same code as the rest of the repo),
and saves the covariance matrix of each window. Row i of the saved array is row i of the
table; a trial with no covariance (no file, NaN in the window, channel not at 1 kHz) is NaN.

Settings (experiment B, 23 Nov 2026):
- Estimator: pyriemann "oas" (Oracle Approximating Shrinkage). The plain covariance
  ("scm") fails: nearly every window has directions with no signal, because of the common
  average reference and the ICA components removed in PREPROCESSED (b01_cov_test.py,
  b02_cov_test.py: 2 to 29 such directions per session on the 20 local sessions).
  "oas" makes the matrices valid by filling these directions. What it fills them with is
  not measured: write this in the report.
- Window: START_S to 10 s after the video onset. START_S = 0 is the window of experiment A.
  NOT decided (TODO.md says 1 s, because of the flash effect at the start of a clip).
  Counting the empty directions gives the same result for 0 s and 1 s.
- Whole band as stored in PREPROCESSED (0.5-48 Hz), no band split, no power normalisation.
  NOT decided.

Run from the repository root, after `uv pip install pyriemann==0.12`:

    python d6b_01_covariances.py --features out/d6_features.csv --out out/d6b_covariances.npy

Writes the array (n_trials, 62, 62) and `<out stem>_index.csv` (the trial keys, to check
that the array and the table go together).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pyriemann.estimation import Covariances

from epochs import TARGET_HZ, cut, downsample, eeg_channels
from labels import DATA_DIR
from trials import KEY, match_trials

WINDOW_S = 10.0
START_S = 0.0
ESTIMATOR = "oas"
N_CHANNELS = 62

_first_channels = []  # channel list of the first session read; every other session must match it


def check_channels(names, file):
    """The tangent-space features only make sense if every session has the same channels in the same order."""
    if len(names) != N_CHANNELS:
        raise ValueError(f"{file}: {len(names)} EEG channels, expected {N_CHANNELS}.")
    if not _first_channels:
        _first_channels.append(list(names))
    elif list(names) != _first_channels[0]:
        raise ValueError(f"{file}: the EEG channels differ (names or order) from the first session read.")


def build_covariances(data_dir, table, trials, start_s=START_S):
    """Covariance matrix of the EEG window of each row of `table`: array (len(table), 62, 62).

    table: trials with the columns of KEY, onset_s and in_file (as in d6_features.csv).
    trials: the result of match_trials(data_dir); it gives the file of each trial.
    A trial that cannot be computed stays NaN. A session where a channel is not at
    1 kHz is skipped, as in d6_01_features.py.
    """
    table = table.reset_index(drop=True)
    files = table[KEY].merge(trials[KEY + ["file"]], on=KEY, how="left", validate="many_to_one")["file"]
    covs = np.full((len(table), N_CHANNELS, N_CHANNELS), np.nan)
    todo = table[table["in_file"].astype(bool) & files.notna()]
    for file, group in todo.groupby(files[todo.index]):
        path = Path(data_dir) / file
        if not path.is_file():
            print(f"WARNING: file not found, its {len(group)} trials stay NaN: {path}", flush=True)
            continue
        names = eeg_channels(path)
        check_channels(names, file)
        windows, rows = [], []
        try:
            for index, row in group.iterrows():
                raw = cut(path, names, row["onset_s"] + start_s, row["onset_s"] + WINDOW_S)
                eeg = downsample(raw, TARGET_HZ["EEG"])
                if not np.isnan(eeg).any():
                    windows.append(eeg)
                    rows.append(index)
        except ValueError as error:
            if "Hz channel" not in str(error):  # only the sampling-rate refusal of epochs.cut is skipped
                raise
            print(f"SKIPPED (channel not at 1 kHz): {file}: {error}", flush=True)
            continue
        if windows:
            covs[rows] = Covariances(estimator=ESTIMATOR).fit_transform(np.stack(windows))
    return covs


def index_path(covariances_path):
    covariances_path = Path(covariances_path)
    return covariances_path.with_name(covariances_path.stem + "_index.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, default=Path("out") / "d6_features.csv")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=Path("out") / "d6b_covariances.npy")
    parser.add_argument("--start", type=float, default=START_S, help="window start after onset, seconds")
    args = parser.parse_args()

    table = pd.read_csv(args.features)
    covs = build_covariances(args.data_dir, table, match_trials(args.data_dir), args.start)
    done = np.isfinite(covs).all(axis=(1, 2))
    print(f"{int(done.sum())} of {len(table)} trials have a covariance matrix "
          f"({int((table['in_file'] & ~done).sum())} trials inside a file have none).")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, covs)
    table[KEY].to_csv(index_path(args.out), index=False)
    print(f"Saved: {args.out} {covs.shape}, {index_path(args.out)}")


if __name__ == "__main__":
    main()
