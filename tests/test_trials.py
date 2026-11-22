"""The trial table finds every trial, inside its file, once.

The first test needs only sample/; the second needs data/ (labels and metadata).
"""

from pathlib import Path

import pytest

from labels import DATA_DIR, load_labels
from trials import load_events, load_trials

SAMPLE_METADATA = Path(__file__).parent.parent / "sample/PREPROCESSED/P001/P001_day-1_metadata.json"


def test_sample_session_events():
    events = load_events(SAMPLE_METADATA)
    assert len(events) == 36  # video events of P001 day 1
    assert events["start_marker"].is_unique  # trial key: participant + day + marker
    assert (events["onset_s"] > -0.0015).all()
    assert (events["onset_s"] < events["file_length_s"]).all()
    assert events["in_file"].sum() == 35  # the last video is cut by the end of the file


@pytest.mark.skipif(not (DATA_DIR / "PREPROCESSED").is_dir(), reason="needs data/ with labels and metadata")
def test_every_labelled_trial_of_a_participant_is_matched():
    person = "P159"  # discovery participant with two recorded days
    labelled = load_labels().query("participant_id == @person")
    trials = load_trials().query("participant_id == @person")
    assert len(trials) == len(labelled) == 104
    assert trials["has_recording"].all()
    assert not trials.duplicated(["recording_day", "start_marker"]).any()
