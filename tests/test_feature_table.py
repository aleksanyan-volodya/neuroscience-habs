"""The feature-table job keeps confirmation closed until the freeze, and writes nothing then.
Breathing rate is defined, and not biased, up to both edges of the grid."""

import numpy as np
import pytest

from epochs import SFREQ
from feature_table import GRID, RESP_CUT_S, breath_features, run
from labels import DATA_DIR
from splits import FROZEN_CHOICES


def test_slow_steady_breathing_is_measured_up_to_the_grid_edges():
    # 10 breaths per minute (one every 6 s), the same all along: every grid point must say 10.
    # With the old 2 s margin, -5 to about -1 s and the end of the grid were NaN.
    t = RESP_CUT_S[0] + np.arange(round((RESP_CUT_S[1] - RESP_CUT_S[0]) * SFREQ)) / SFREQ
    rate = breath_features(np.sin(2 * np.pi * t / 6 + 0.3))["breath_rate"]
    assert rate.shape == GRID.shape
    assert np.isfinite(rate).all()
    assert np.allclose(rate, 10, atol=0.1)


@pytest.mark.skipif(FROZEN_CHOICES.is_file(), reason="choices are frozen: confirmation is open")
@pytest.mark.skipif(not (DATA_DIR / "labels_train.csv").is_file(), reason="needs data/labels_train.csv")
def test_confirmation_table_is_refused_before_the_freeze(tmp_path, monkeypatch):
    monkeypatch.delenv("HABS_WORK", raising=False)
    with pytest.raises(PermissionError):
        run(DATA_DIR, tmp_path, "confirmation")
    assert not any(tmp_path.iterdir())  # no folder, no progress file
