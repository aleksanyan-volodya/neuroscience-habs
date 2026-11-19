"""Participant-grouped splits, read from the committed files in split_files/.

The discovery/confirmation split and the video folds were drawn once
(section3/make_splits.py); this module only reads them. Folds for
cross-validation inside a group are drawn here from a seed.
"""

from pathlib import Path

import numpy as np
import pandas as pd

SPLIT_DIR = Path(__file__).parent / "split_files"
FROZEN_CHOICES = Path(__file__).parent / "reports" / "frozen_choices.md"
GROUPS = ("discovery", "confirmation")


def participant_table():
    """participant_id (index) -> cohort and group."""
    return pd.read_csv(SPLIT_DIR / "participants.csv", index_col="participant_id")


def participants(group="discovery"):
    """IDs of one group. Confirmation is refused until reports/frozen_choices.md exists."""
    if group not in GROUPS:
        raise ValueError(f"group must be one of {GROUPS}, not {group!r}.")
    if group == "confirmation" and not FROZEN_CHOICES.is_file():
        raise PermissionError("Confirmation participants are locked until reports/frozen_choices.md exists.")
    table = participant_table()
    return sorted(table.index[table["group"] == group])


def video_folds():
    """video filename (index) -> fold 0-4. The 3 clips of a theme share a fold."""
    return pd.read_csv(SPLIT_DIR / "video_folds.csv", index_col="video")["fold"]


def participant_folds(ids, n_folds=5, seed=0):
    """participant_id -> fold, dealt within each cohort so that every fold mixes cohorts."""
    cohorts = participant_table().loc[sorted(ids), "cohort"]
    draw = np.random.default_rng(seed).random(len(cohorts))
    order = cohorts.to_frame().assign(draw=draw).sort_values(["cohort", "draw"])
    return pd.Series(np.arange(len(order)) % n_folds, index=order.index, name="fold").sort_index()


def fold_roles(trials, person_fold, test_fold, unseen_videos=False):
    """'train', 'test' or None for each trial, when `test_fold` is held out.

    Default: a trial is test when its participant is in test_fold, else train.
    unseen_videos=True: test needs the participant AND the video in test_fold,
    train needs neither; trials with only one of the two are dropped (None).
    Video fold k is paired with participant fold k (5 video folds: 0-4).
    """
    unknown = ~trials["participant_id"].isin(person_fold.index)
    if unknown.any():
        raise ValueError(f"{unknown.sum()} trials belong to participants without a fold.")
    test_person = trials["participant_id"].map(person_fold) == test_fold
    test_video = trials["video"].map(video_folds()) == test_fold if unseen_videos else test_person
    roles = pd.Series(None, index=trials.index, dtype=object)
    roles[test_person & test_video] = "test"
    roles[~test_person & ~test_video] = "train"
    return roles
