"""Check epochs.cut against load_bdf on one file, and its memory use; save the numbers.

Run from the repo root:  python -m section3.check_epochs
Needs data/PREPROCESSED/P001/P001_day-1_task-emotion-video_multimodal.bdf.
"""

import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

from epochs import cut
from labels import DATA_DIR
from starting_notebooks.bdf_loader import load_bdf
from trials import load_all_events

FILE = "PREPROCESSED/P001/P001_day-1_task-emotion-video_multimodal.bdf"
OUT = Path(__file__).parent.parent / "results" / "check_epochs.csv"
N_TRIALS = 5


def windows(events):
    """(start_s, end_s): one before 0 s, 1 s before to 11 s after a few onsets, one past the end."""
    onsets = events.loc[events["file"] == FILE, "onset_s"].sort_values()
    picked = [(t - 1, t + 11) for t in onsets.iloc[:: len(onsets) // N_TRIALS][:N_TRIALS]]
    length = events.loc[events["file"] == FILE, "file_length_s"].iloc[0]
    return [(-1, 2)] + picked + [(length - 5, length + 1)]


def peak_memory_mb(channels, start_s, end_s):
    """Peak Python memory (tracemalloc) while cutting one window."""
    tracemalloc.start()
    cut(DATA_DIR / FILE, channels, start_s, end_s)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak / 1e6


def main():
    spans = windows(load_all_events())  # onset times only, no labels
    _, data, channels = load_bdf(DATA_DIR / FILE)
    names = channels.loc[channels["modality"] != "Oculometry", "bdf_label"].tolist()
    memory = peak_memory_mb(names, *spans[1])  # one 12 s trial window
    equal = []
    for start_s, end_s in spans:
        mine = cut(DATA_DIR / FILE, names, start_s, end_s)
        start = round(start_s * 1000)
        rows = data.iloc[max(start, 0) : round(end_s * 1000)][names].to_numpy().T
        skip = max(start, 0) - start  # samples before 0 s
        outside = np.concatenate([mine[:, :skip], mine[:, skip + rows.shape[1] :]], axis=1)
        same = np.array_equal(mine[:, skip : skip + rows.shape[1]], rows)
        equal.append(same and np.isnan(outside).all())
    summary = {
        "channels_compared": len(names),
        "windows_compared": len(spans),
        "windows_equal_to_load_bdf": int(sum(equal)),
        "first_window_starts_before_0_s": spans[0][0] < 0,
        "peak_python_memory_one_window_mb": round(memory, 1),
        "load_bdf_dataframe_mb": round(data.memory_usage().sum() / 1e6, 1),
    }
    pd.Series(summary).to_csv(OUT, header=["value"])
    print(pd.Series(summary).to_string())


if __name__ == "__main__":
    main()
