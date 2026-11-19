"""Make the two fixed splits of TODO 10.1, once, and save them as CSV.

Run from the repo root:  python -m section3.make_splits
- split_files/participants.csv: each labelled participant is "discovery" (25%)
  or "confirmation" (75%), drawn at random within each cohort.
- split_files/video_folds.csv: each video gets one of 5 folds. The 3 clips of
  a theme (e.g. chaise_1/2/3) share a fold, so an "unseen video" is unseen
  content; themes are dealt within each default emotion so every fold has a
  mix of emotions.
The files are committed; code reads them (splits.py) and never re-draws.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from labels import load_labels

SEED = 0
DISCOVERY_SHARE = 0.25
N_FOLDS = 5
OUT = Path(__file__).parent.parent / "split_files"


def split_participants(labels, rng):
    """One row per participant: cohort and group, a quarter of each cohort in discovery."""
    people = labels.groupby("participant_id")["cohort"].first().sort_index().reset_index()
    people["group"] = "confirmation"
    for _, cohort in people.groupby("cohort"):
        chosen = rng.permutation(cohort.index.to_numpy())[: round(DISCOVERY_SHARE * len(cohort))]
        people.loc[chosen, "group"] = "discovery"
    return people


def split_videos(labels, rng):
    """One row per video: theme, default emotion and fold (themes kept whole)."""
    videos = labels.drop_duplicates("video")[["video", "video_theme", "default_emotion_label"]]
    themes = videos.drop_duplicates("video_theme").sort_values("video_theme")
    themes = themes.assign(draw=rng.random(len(themes))).sort_values(["default_emotion_label", "draw"])
    themes["fold"] = np.arange(len(themes)) % N_FOLDS
    folds = videos.merge(themes[["video_theme", "fold"]], on="video_theme")
    return folds.sort_values("video").reset_index(drop=True)


def main():
    labels = load_labels()
    rng = np.random.default_rng(SEED)
    people = split_participants(labels, rng)
    videos = split_videos(labels, rng)
    OUT.mkdir(exist_ok=True)
    people.to_csv(OUT / "participants.csv", index=False)
    videos.to_csv(OUT / "video_folds.csv", index=False)
    print(pd.crosstab(people["cohort"], people["group"], margins=True).to_string())
    neutral = videos["default_emotion_label"] == "neutral"
    print(videos.groupby("fold").agg(videos=("video", "size"), themes=("video_theme", "nunique"),
                                     neutral=("default_emotion_label", lambda s: (s == "neutral").sum())).to_string())
    print("neutral folds:", videos.loc[neutral].groupby("video_theme")["fold"].first().to_dict())


if __name__ == "__main__":
    main()
