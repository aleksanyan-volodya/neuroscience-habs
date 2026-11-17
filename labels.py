"""Load the trial labels the same way in every script."""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"


def load_labels(data_dir=DATA_DIR):
    """Labelled trials of labels_train.csv, one row per trial.

    Held-out participants have "TESTSUBJECT" in every label field; it is read as
    missing and their rows are dropped. Expected: 27,248 trials, 317 participants.
    Careful: `day` is missing for 263 trials, and pandas groupby drops missing
    keys by default (use dropna=False).
    """
    labels = pd.read_csv(data_dir / "labels_train.csv", na_values=["TESTSUBJECT"])
    return labels.dropna(subset=["final_emotion_label"]).reset_index(drop=True)
