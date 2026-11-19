"""Check the trial table (TODO section 3, trials.py) and save the numbers.

Run from the repo root:  python -m section3.check_trials
Uses every metadata JSON in data/PREPROCESSED, and the emotion-video BDFs that
are downloaded there (their own start/end markers give a timing check that does
not depend on the metadata).
"""

from pathlib import Path

import mne
import pandas as pd

from labels import DATA_DIR
from trials import match_trials

OUT = Path(__file__).parent.parent / "results"


def bdf_markers(bdf_path):
    """Marker code -> onset in seconds, from the BDF's own annotations."""
    raw = mne.io.read_raw_bdf(bdf_path, preload=False, verbose="ERROR")
    markers = pd.Series(raw.annotations.onset, index=raw.annotations.description.astype(int))
    if markers.index.duplicated().any():
        raise ValueError(f"A marker code repeats in {bdf_path}.")
    return markers, raw.n_times / raw.info["sfreq"]


def measured_timing(trials, data_dir=DATA_DIR):
    """Per trial of each downloaded file: BDF onset minus metadata onset, and duration."""
    rows = []
    for file, group in trials[trials["has_recording"]].groupby("file"):
        path = Path(data_dir) / file
        if not path.is_file():
            continue
        markers, bdf_length_s = bdf_markers(path)
        for t in group.itertuples():
            start, end = markers.get(t.start_marker), markers.get(t.end_marker)
            rows.append(
                {
                    "participant_id": t.participant_id,
                    "recording_day": t.recording_day,
                    "start_marker": t.start_marker,
                    "video": t.video,
                    "onset_difference_s": None if start is None else start - t.onset_s,
                    "measured_duration_s": None if start is None or end is None else end - start,
                    "bdf_minus_metadata_length_s": bdf_length_s - t.file_length_s,
                }
            )
    return pd.DataFrame(rows)


def summary(trials, timing):
    """The numbers quoted in reports/2026-11-19_trials.md."""
    rec = trials[trials["has_recording"]]
    per_person = trials.groupby("participant_id")["has_recording"].agg(["size", "sum"])
    repeats = rec[rec.duplicated(["participant_id", "video"], keep=False)]
    no_day = trials[trials["day"].isna()]
    durations = timing["measured_duration_s"].dropna()
    downloaded = {
        f"{p}_{kind}": int(per_person.loc[p, col])
        for p in timing["participant_id"].unique()
        for kind, col in [("labelled", "size"), ("matched", "sum")]
    }
    return downloaded | {
        "labelled_trials": len(trials),
        "trials_with_recording": int(trials["has_recording"].sum()),
        "trials_without_recording": int((~trials["has_recording"]).sum()),
        "participants_all_matched": int((per_person["size"] == per_person["sum"]).sum()),
        "participants_none_matched": int((per_person["sum"] == 0).sum()),
        "onsets_inside_file": int(rec["onset_s"].between(-0.0015, rec["file_length_s"]).sum()),
        "windows_inside_file": int(rec["in_file"].sum()),
        "windows_cut_by_file_end": int((~rec["in_file"]).sum()),
        "duplicate_trial_keys": int(rec.duplicated(["participant_id", "recording_day", "start_marker"]).sum()),
        "repeated_view_rows": len(repeats),
        "repeated_view_rows_same_onset": int(repeats.duplicated(["file", "onset_s"]).sum()),
        "label_day_differs_from_recording_day": int((rec["day"].notna() & (rec["day"] != rec["recording_day"])).sum()),
        "missing_day_trials": len(no_day),
        "missing_day_recovered": int(no_day["has_recording"].sum()),
        "bdf_trials_checked": len(timing),
        "bdf_max_abs_onset_difference_s": timing["onset_difference_s"].abs().max(),
        "bdf_duration_min_s": durations.min(),
        "bdf_duration_median_s": durations.median(),
        "bdf_duration_max_s": durations.max(),
        "bdf_durations_outside_9_11_s": int((~durations.between(9, 11)).sum()),
    }


def main():
    trials = match_trials()
    timing = measured_timing(trials)
    OUT.mkdir(exist_ok=True)
    pd.Series(summary(trials, timing)).to_csv(OUT / "check_trials.csv", header=["value"])
    timing.to_csv(OUT / "measured_video_timing.csv", index=False)
    missing = trials[~trials["has_recording"]]
    missing.groupby(["cohort", "participant_id", "day"], dropna=False).size().rename(
        "trials"
    ).to_csv(OUT / "trials_without_recording.csv")
    print(pd.read_csv(OUT / "check_trials.csv", index_col=0).to_string())


if __name__ == "__main__":
    main()
