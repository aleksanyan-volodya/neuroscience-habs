"""D4 - Step 2: build the three targets for each trial.

For each trial (one participant, one video, one day):
  1. rating      : the rating of the participant
  2. crowd_mean  : the mean rating of the same video by the OTHER participants
                   (one value per other participant, see add_crowd_mean)
  3. gap         : rating - crowd_mean (the personal part)

Run from the repository root:
    python d4_02_targets.py data/labels_train.csv

Output: a summary in the terminal + out/d4_targets_arousal.csv

IMPORTANT: this table is for exploration only. Here, crowd_mean uses all
other participants. For the models (step 4), crowd_mean must be computed
again in each fold, with the training participants only.
"""
import sys
from pathlib import Path

import pandas as pd

RATING = "rating_arousal"
KEY_COLUMNS = ["cohort", "participant_id", "day", "video", "start_marker"]


def load_labels(path):
    """Load the CSV as DATASET.md recommends, keep trials with a rating."""
    labels = pd.read_csv(path, na_values=["TESTSUBJECT"])
    labels = labels.dropna(subset=["final_emotion_label", RATING])
    return labels


def add_crowd_mean(trials):
    """Mean rating of the video by the other participants.

    Each other participant counts one time: if a participant saw the same
    video more than once, his ratings are averaged first. The participant
    never counts in his own crowd (all his views are removed).
    """
    person_mean = (
        trials.groupby(["video", "participant_id"])[RATING].mean().rename("own_mean")
    )
    per_video = person_mean.groupby("video").agg(video_sum="sum", n_viewers="size")

    trials = trials.join(person_mean, on=["video", "participant_id"])
    trials = trials.join(per_video, on="video")

    trials["n_others"] = trials["n_viewers"] - 1
    trials["crowd_mean"] = (trials["video_sum"] - trials["own_mean"]) / trials["n_others"]
    return trials.drop(columns=["own_mean", "video_sum", "n_viewers"])


def build_targets(labels):
    trials = add_crowd_mean(labels[KEY_COLUMNS + [RATING]].copy())
    trials = trials.rename(columns={RATING: "rating"})
    trials["gap"] = trials["rating"] - trials["crowd_mean"]
    return trials


def print_summary(trials):
    print(f"Trials: {len(trials)}")
    print(f"Minimum number of other participants per trial: {trials['n_others'].min()}")

    print("\nSpread (standard deviation) of each target:")
    for column in ["rating", "crowd_mean", "gap"]:
        print(f"  {column:<11} {trials[column].std():.2f}")

    corr = trials["rating"].corr(trials["crowd_mean"])
    print(f"\nCorrelation between rating and crowd_mean: {corr:.2f}")
    print(f"Share of rating variance explained by crowd_mean (r^2): {corr ** 2:.2f}")

    print("\nPer cohort (mean and spread of rating and gap):")
    per_cohort = trials.groupby("cohort").agg(
        n_trials=("rating", "size"),
        rating_mean=("rating", "mean"),
        rating_std=("rating", "std"),
        gap_std=("gap", "std"),
    )
    print(per_cohort.round(2).to_string())


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/labels_train.csv")
    trials = build_targets(load_labels(path))
    print_summary(trials)

    output = Path("out/d4_targets_arousal.csv")
    output.parent.mkdir(exist_ok=True)
    trials.to_csv(output, index=False)
    print(f"\nFull table saved to {output}")


if __name__ == "__main__":
    main()
