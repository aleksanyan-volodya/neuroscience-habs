"""Splits leak nothing, are the same on every machine, and protect confirmation.

Run from the repo root:  pytest
"""

import hashlib

import pandas as pd
import pytest

from labels import DATA_DIR
from splits import (
    FROZEN_CHOICES,
    SPLIT_DIR,
    fold_roles,
    participant_folds,
    participant_table,
    participants,
)

# Folds of the discovery participants with seed 0, written down on 19 Nov.
DISCOVERY_FOLDS_SEED_0 = "4d65569dd95466e8d061b90342bd4f9b9dab390472b63583ac6b6c2211819675"
VIDEOS = pd.read_csv(SPLIT_DIR / "video_folds.csv")


def all_pairs(ids):
    """Every participant x every video, as a stand-in trial table, with each video's theme."""
    pairs = pd.MultiIndex.from_product([ids, VIDEOS["video"]], names=["participant_id", "video"])
    return pairs.to_frame(index=False).merge(VIDEOS[["video", "video_theme"]], on="video")


def shared(trials, roles):
    """Participants, videos and themes found on both the train and the test side."""
    train, test = trials[roles == "train"], trials[roles == "test"]
    return {col: set(train[col]) & set(test[col]) for col in ["participant_id", "video", "video_theme"]}


def test_groups_are_disjoint_and_hold_every_cohort():
    table = participant_table()
    assert table.index.is_unique
    assert set(table["group"]) == {"discovery", "confirmation"}
    assert (pd.crosstab(table["cohort"], table["group"]) > 0).all().all()


def test_every_video_in_one_fold_and_every_theme_whole():
    assert VIDEOS["video"].is_unique and len(VIDEOS) == 252
    assert VIDEOS["fold"].between(0, 4).all()
    assert (VIDEOS.groupby("video_theme")["fold"].nunique() == 1).all()


def test_same_seed_gives_the_same_folds():
    folds = participant_folds(participants(), seed=0)
    text = ";".join(f"{person}:{fold}" for person, fold in folds.items())
    assert hashlib.sha256(text.encode()).hexdigest() == DISCOVERY_FOLDS_SEED_0
    assert not folds.equals(participant_folds(participants(), seed=1))


@pytest.mark.parametrize("unseen_videos", [False, True])
def test_no_participant_or_theme_on_both_sides(unseen_videos):
    trials = all_pairs(participants())
    folds = participant_folds(participants())
    for test_fold in range(5):
        roles = fold_roles(trials, folds, test_fold, unseen_videos)
        assert (roles == "train").any() and (roles == "test").any()
        both = shared(trials, roles)
        assert not both["participant_id"]
        if unseen_videos:
            assert not both["video"] and not both["video_theme"]


def test_the_leak_check_catches_sibling_clips():
    """Train on every *_1 clip, test on every *_2 clip: no video is shared, every theme is."""
    trials = all_pairs(participants()[:10])
    roles = pd.Series(None, index=trials.index, dtype=object)
    roles[trials["video"].str.endswith("_1.mp4")] = "train"
    roles[trials["video"].str.endswith("_2.mp4")] = "test"
    both = shared(trials, roles)
    assert not both["video"]  # a check on videos alone would let this through
    assert both["video_theme"] and both["participant_id"]  # the checks used above do not


def test_trials_of_participants_without_a_fold_are_refused():
    folds = participant_folds(participants())
    other = participant_table().index.difference(folds.index)[:3]
    with pytest.raises(ValueError):
        fold_roles(all_pairs(list(other)), folds, 0)


@pytest.mark.skipif(FROZEN_CHOICES.is_file(), reason="choices are frozen: confirmation is open")
def test_confirmation_is_locked_before_the_freeze():
    with pytest.raises(PermissionError):
        participants("confirmation")


@pytest.mark.skipif(not (DATA_DIR / "labels_train.csv").is_file(), reason="needs data/labels_train.csv")
def test_default_loader_returns_no_confirmation_participant():
    from trials import load_trials

    loaded = set(load_trials()["participant_id"])
    table = participant_table()
    assert loaded and loaded <= set(table.index[table["group"] == "discovery"])
