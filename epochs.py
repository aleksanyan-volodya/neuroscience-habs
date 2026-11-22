"""Cut a time window of a few channels out of a BDF, without loading the file.

A full emotion-video file is close to 1 GB in memory with load_bdf; this
reads only the channels and samples asked for.
"""

import json
from pathlib import Path

import numpy as np
import pyedflib

from starting_notebooks.bdf_loader import uV_to_uS

SFREQ = 1000  # Hz, every non-gaze channel of the dataset
# Rates after downsampling (TODO section 3). EEG is already filtered below 48 Hz.
TARGET_HZ = {"EEG": 250, "ECG": 250, "Resp": 50, "GSR": 50}


def eeg_channels(bdf_path):
    """Names of the EEG channels of a BDF, from its record map."""
    record_map = json.loads(Path(bdf_path).with_suffix(".record_map").read_text(encoding="utf-8"))
    groups = [g for stream in record_map["stream_map"].values() for g in stream.values()]
    return [
        channel["name"]
        for group in groups
        if group.get("correction", {}).get("RecordType", "").lower() == "eeg"
        for channel in group["correction"]["Channels"]
    ]


def sample_rates(bdf_path, channels):
    """Sampling rate of each channel, as {name: Hz}. cut() reads only SFREQ channels."""
    with pyedflib.EdfReader(str(bdf_path), annotations_mode=pyedflib.DO_NOT_READ_ANNOTATIONS) as reader:
        labels = reader.getSignalLabels()
        return {name: reader.getSampleFrequency(labels.index(name)) for name in channels}


def cut(bdf_path, channels, start_s, end_s):
    """Signals of `channels` from start_s to end_s (seconds in the file), at 1 kHz.

    Returns an array (n_channels, n_samples), in the BDF header units, with GSR
    converted to µS as load_bdf does. Samples outside the recorded data are NaN:
    before 0 s, and after the record map's TotalSamples (the BDF holds only
    constant padding there). Only 1 kHz channels can be read, which keeps gaze
    and pupil out.
    """
    bdf_path = Path(bdf_path)
    record_map = json.loads(bdf_path.with_suffix(".record_map").read_text(encoding="utf-8"))
    start, stop = round(start_s * SFREQ), round(end_s * SFREQ)
    first, last = max(start, 0), min(stop, record_map["TotalSamples"])
    window = np.full((len(channels), stop - start), np.nan)
    with pyedflib.EdfReader(str(bdf_path), annotations_mode=pyedflib.DO_NOT_READ_ANNOTATIONS) as reader:
        labels = reader.getSignalLabels()
        for row, name in enumerate(channels):
            idx = labels.index(name)
            if reader.getSampleFrequency(idx) != SFREQ:
                raise ValueError(f"{name} is not a {SFREQ} Hz channel (gaze and pupil are not used).")
            if last > first:
                window[row, first - start : last - start] = reader.readSignal(idx, first, last - first)
            if name == "GSR":
                window[row] = uV_to_uS(window[row])
    return window


def downsample(window, sfreq_out):
    """Mean over non-overlapping blocks of SFREQ / sfreq_out samples.

    Output sample k is the mean of input samples [k*n, (k+1)*n), so it stands
    for the time start_s + (k * n + (n - 1) / 2) / SFREQ. A NaN only affects its own
    block. Leftover samples at the end that do not fill a block are dropped.
    """
    n = SFREQ // sfreq_out
    if n * sfreq_out != SFREQ:
        raise ValueError(f"{sfreq_out} Hz does not divide {SFREQ} Hz.")
    blocks = window.shape[-1] // n
    return window[..., : blocks * n].reshape(*window.shape[:-1], blocks, n).mean(axis=-1)
