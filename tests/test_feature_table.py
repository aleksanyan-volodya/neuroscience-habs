"""The feature-table job keeps confirmation closed until the freeze, and writes nothing then."""

import pytest

from feature_table import run
from labels import DATA_DIR
from splits import FROZEN_CHOICES


@pytest.mark.skipif(FROZEN_CHOICES.is_file(), reason="choices are frozen: confirmation is open")
@pytest.mark.skipif(not (DATA_DIR / "labels_train.csv").is_file(), reason="needs data/labels_train.csv")
def test_confirmation_table_is_refused_before_the_freeze(tmp_path, monkeypatch):
    monkeypatch.delenv("HABS_WORK", raising=False)
    with pytest.raises(PermissionError):
        run(DATA_DIR, tmp_path, "confirmation")
    assert not any(tmp_path.iterdir())  # no folder, no progress file
