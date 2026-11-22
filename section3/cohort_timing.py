"""Per cohort: videos per session, time between video onsets, measured video duration.

Run from the repo root:  python -m section3.cohort_timing
Discovery participants only. Onsets come from the metadata of every discovery
session; durations (end marker - start marker) from the emotion-video BDFs that
are downloaded. The time between a video's end and the first rating cannot be
measured: neither the metadata nor the BDF markers hold rating events.
"""

from pathlib import Path

import pandas as pd

from labels import DATA_DIR
from section3.check_trials import bdf_markers
from splits import participant_table, participants
from trials import load_all_events

OUT = Path(__file__).parent.parent / "results" / "cohort_timing.csv"
GRID_BEFORE_S, GRID_AFTER_S = 5, 20  # the time-course grid of 10.2: -5 s to +20 s
VIDEO_S = 10.25  # median measured duration (reports/2026-11-19_trials.md)


def onset_gaps(events):
    """Each video with the time to the next video's onset in the same file (NaN for the last)."""
    events = events.sort_values(["file", "onset_s"])
    return events.assign(to_next_s=events.groupby("file")["onset_s"].diff(-1).abs())


def measured_durations(events):
    """End marker - start marker, for the videos of every downloaded file."""
    rows = []
    for file, group in events.groupby("file"):
        if (DATA_DIR / file).is_file():
            markers, _ = bdf_markers(DATA_DIR / file)
            for marker in group["start_marker"]:
                if marker in markers and marker + 1 in markers:
                    rows.append({"file": file, "duration_s": markers[marker + 1] - markers[marker]})
    return pd.DataFrame(rows, columns=["file", "duration_s"])


def main():
    events = load_all_events()
    events = events[events["participant_id"].isin(participants())]
    events = onset_gaps(events).merge(participant_table()["cohort"], left_on="participant_id", right_index=True)
    durations = measured_durations(events).merge(events[["file", "cohort"]].drop_duplicates(), on="file")
    gap = events.groupby("cohort")["to_next_s"]
    table = pd.DataFrame(
        {
            "participants": events.groupby("cohort")["participant_id"].nunique(),
            "sessions": events.groupby("cohort")["file"].nunique(),
            "videos_per_session_median": events.groupby(["cohort", "file"]).size().groupby("cohort").median(),
            "onset_to_next_median_s": gap.median(),
            "onset_to_next_p05_s": gap.quantile(0.05),
            "onset_to_next_min_s": gap.min(),
            f"share_next_onset_before_{GRID_AFTER_S}_s": gap.apply(lambda s: (s.dropna() < GRID_AFTER_S).mean()),
            # the next trial's -5 s baseline starts before this video has ended
            "share_baseline_inside_previous_video": gap.apply(
                lambda s: (s.dropna() < VIDEO_S + GRID_BEFORE_S).mean()
            ),
            "duration_files": durations.groupby("cohort")["file"].nunique(),
            "duration_median_s": durations.groupby("cohort")["duration_s"].median(),
            "duration_min_s": durations.groupby("cohort")["duration_s"].min(),
            "duration_max_s": durations.groupby("cohort")["duration_s"].max(),
        }
    ).round(3)
    table.to_csv(OUT)
    print(table.T.to_string())


if __name__ == "__main__":
    main()
