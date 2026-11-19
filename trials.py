"""One row per labelled video trial, with where it sits in the emotion-video file.

Ratings come from labels_train.csv (load_labels); timing comes from the session
metadata JSON. A label is matched to a metadata event by participant, start
marker and video. The day is NOT used to match: for 2,520 trials the day in
labels_train.csv differs from the day of the session that contains the marker
(cohort 4 is labelled day 1 throughout), and 263 trials have no day at all.
"""

import json
from pathlib import Path

import pandas as pd

from labels import DATA_DIR, load_labels
from splits import participants

SEGMENT = "emotion-video"
KEY = ["participant_id", "start_marker", "video"]
# One sample at 1 kHz: the metadata's alignment_max_residual_s. The first video
# of a file starts at 0 s and can come out as -0.001 s.
TOLERANCE_S = 0.0015


def load_events(metadata_path):
    """Video events of one session, timed inside its emotion-video file.

    onset_s = event onset_s - segment metadata_time_origin_s (DATASET.md).
    offset_s uses the event's duration_s, which is the planned 10 s from the
    protocol, not a measured end (see reports/2026-11-19_trials.md).
    in_file is True when the whole onset-offset window is inside the file; it
    is False for some last trials of a file, which the file cuts short.
    """
    meta = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    export = meta["dataset_export"]
    segment = export["segments"][SEGMENT]
    length_s = segment["source_end_s"] - segment["source_start_s"]
    videos = [e for e in meta["events"] if e["trial_type"] == "emotion_video"]
    events = pd.DataFrame(
        {
            "participant_id": export["participant_id"],
            "recording_day": int(export["day"].removeprefix("day")),
            "start_marker": [e["marker_id"] for e in videos],
            "video": [e["media_file"] for e in videos],
            "onset_s": [e["onset_s"] - segment["metadata_time_origin_s"] for e in videos],
            "duration_s": [e["duration_s"] for e in videos],
        }
    )
    events["offset_s"] = events["onset_s"] + events["duration_s"]
    events["file_length_s"] = length_s
    events["file"] = f"PREPROCESSED/{export['participant_id']}/{segment['file']}"
    events["in_file"] = (events["onset_s"] >= -TOLERANCE_S) & (
        events["offset_s"] <= length_s + TOLERANCE_S
    )
    return events


def load_all_events(data_dir=DATA_DIR):
    """Video events of every session that has a metadata file."""
    paths = sorted((Path(data_dir) / "PREPROCESSED").glob("*/*_metadata.json"))
    return pd.concat([load_events(p) for p in paths], ignore_index=True)


def load_trials(group="discovery", data_dir=DATA_DIR):
    """Trials of one participant group (see splits.py); discovery by default.

    Use this for every analysis. group="confirmation" is refused until the
    freeze file exists.
    """
    trials = match_trials(data_dir)
    return trials[trials["participant_id"].isin(participants(group))].reset_index(drop=True)


def match_trials(data_dir=DATA_DIR):
    """Labelled trials of ALL participants with their recording day and onset in the file.

    Includes confirmation participants: only for data checks that use no
    ratings (section3/check_trials.py). Analyses use load_trials().
    Trials whose session was not released have no metadata event: their
    recording_day, file and onset_s are missing (NaN) and has_recording is False.
    """
    labels = load_labels(data_dir)
    events = load_all_events(data_dir)
    trials = labels.merge(events, on=KEY, how="left")
    if len(trials) != len(labels):
        raise ValueError("A labelled trial matches events in several sessions.")
    trials["has_recording"] = trials["file"].notna()
    trials["in_file"] = trials["in_file"].fillna(False).astype(bool)
    trials["recording_day"] = trials["recording_day"].astype("Int64")
    return trials
