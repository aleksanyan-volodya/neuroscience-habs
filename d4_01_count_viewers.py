"""D4 - Step 1: how many participants rated each video?

Run from the repository root:
    python d4_01_count_viewers.py data/labels_train.csv

Input:  labels_train.csv (CSV only, no signals).
Output: a summary in the terminal + out/d4_viewers_per_video.csv
"""
import sys
from pathlib import Path

import pandas as pd

THRESHOLDS = [5, 10, 20, 30, 50]


def load_labels(path):
    """Load the CSV as DATASET.md recommends."""
    labels = pd.read_csv(path, na_values=["TESTSUBJECT"])
    labels = labels.dropna(subset=["final_emotion_label"])
    return labels


def check_loading(labels):
    """DATASET.md gives 27,248 trials and 317 participants."""
    n_trials = len(labels)
    n_participants = labels["participant_id"].nunique()
    print(f"Trials: {n_trials} (expected: 27,248)")
    print(f"Participants: {n_participants} (expected: 317)")


def count_per_video(labels):
    """For each video: number of distinct participants and number of trials."""
    rated = labels.dropna(subset=["rating_arousal"])
    counts = rated.groupby("video").agg(
        n_participants=("participant_id", "nunique"),
        n_trials=("participant_id", "size"),
    )
    return counts.sort_values("n_participants", ascending=False)


def print_summary(counts):
    print(f"\nVideos with at least one arousal rating: {len(counts)}")
    print("\nParticipants per video:")
    print(counts["n_participants"].describe().round(1).to_string())
    print("\nNumber of videos rated by at least N participants:")
    for threshold in THRESHOLDS:
        n = (counts["n_participants"] >= threshold).sum()
        print(f"  >= {threshold:>2} participants: {n} videos")
    print("\n5 most-viewed videos:")
    print(counts.head(5).to_string())
    print("\n5 least-viewed videos:")
    print(counts.tail(5).to_string())


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/labels_train.csv")
    labels = load_labels(path)
    check_loading(labels)
    counts = count_per_video(labels)
    print_summary(counts)

    output = Path("out/d4_viewers_per_video.csv")
    output.parent.mkdir(exist_ok=True)
    counts.to_csv(output)
    print(f"\nFull table saved to {output}")


if __name__ == "__main__":
    main()
