"""Check that the labels load as DATASET.md says, and save the counts.

Run from the repo root:  python -m section2.check_load
"""

from pathlib import Path

import pandas as pd

from labels import DATA_DIR, load_labels

OUT = Path(__file__).parent.parent / "results" / "check_load.csv"


def count(raw, labels):
    """The numbers quoted in the report."""
    held_out = raw[raw["final_emotion_label"].isna()]
    no_day = labels[labels["day"].isna()]
    return {
        "rows_in_file": len(raw),
        "held_out_rows": len(held_out),
        "held_out_participants": held_out["participant_id"].nunique(),
        "trials": len(labels),
        "participants": labels["participant_id"].nunique(),
        "trials_missing_day": len(no_day),
        "participants_missing_day": no_day["participant_id"].nunique(),
        "duplicate_trial_keys": labels.duplicated(["participant_id", "day", "start_marker"]).sum(),
    }


def main():
    raw = pd.read_csv(DATA_DIR / "labels_train.csv", na_values=["TESTSUBJECT"])
    counts = count(raw, load_labels())
    OUT.parent.mkdir(exist_ok=True)
    pd.Series(counts, name="value").to_csv(OUT, index_label="quantity")
    print(pd.Series(counts).to_string())
    assert counts["trials"] == 27248 and counts["participants"] == 317, "counts differ from DATASET.md"


if __name__ == "__main__":
    main()
