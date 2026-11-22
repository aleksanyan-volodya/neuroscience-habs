"""epochs.cut gives exactly what load_bdf gives, on the sample artefact recording."""

from pathlib import Path

import numpy as np
import pytest

from epochs import cut, downsample, sample_rates
from starting_notebooks.bdf_loader import load_bdf

BDF = Path(__file__).parent.parent / "sample/PREPROCESSED/P001/P001_day-1_task-artefact_multimodal.bdf"
LENGTH_S = 210.534  # TotalSamples of its record map; the BDF goes on with padding


@pytest.fixture(scope="module")
def reference():
    _, data, channels = load_bdf(BDF)
    names = channels.loc[channels["modality"] != "Oculometry", "bdf_label"].tolist()
    return data, names


@pytest.mark.parametrize("start_s, end_s", [(-1, 2), (100, 112), (LENGTH_S - 2, LENGTH_S + 1)])
def test_cut_equals_load_bdf(reference, start_s, end_s):
    data, names = reference
    window = cut(BDF, names, start_s, end_s)
    start, stop = round(start_s * 1000), round(end_s * 1000)
    inside = data.iloc[max(start, 0) : stop][names].to_numpy().T  # load_bdf stops at the real data
    skip = max(start, 0) - start
    assert window.shape == (len(names), stop - start)
    assert np.array_equal(window[:, skip : skip + inside.shape[1]], inside)
    assert np.isnan(window[:, :skip]).all() and np.isnan(window[:, skip + inside.shape[1] :]).all()


def test_gaze_is_refused():
    with pytest.raises(ValueError):
        cut(BDF, ["gaze_x"], 0, 1)


def test_downsample_takes_block_means():
    window = np.arange(12.0).reshape(1, 12)
    assert np.array_equal(downsample(window, 250), [[1.5, 5.5, 9.5]])


def test_sample_rates():
    rates = sample_rates(BDF, ["Fp1", "ECG", "gaze_x"])
    assert rates["Fp1"] == rates["ECG"] == 1000 and rates["gaze_x"] != 1000
