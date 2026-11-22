"""Trivial baselines and negative control (d) on the discovery participants.

Arousal z-scored per participant (main) and raw; both test situations
(unseen participant; unseen participant + unseen video). Every cell has both
metrics, participant-resampled intervals and the within-participant shuffle
chance level (= negative control (a)). Rules: reports/evaluation_rules.md.

Trials: discovery, with a released recording (the trials every physiology model
will use) and an arousal rating. Writes results/baselines.csv.
Takes about 45 minutes (control (d) refits a ridge 5,000 times per cell).
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from baselines import overall_mean, own_participant_mean, position_only, trial_position, video_mean  # noqa: E402
from evaluate import evaluate  # noqa: E402
from splits import participant_folds, participants  # noqa: E402
from trials import load_trials  # noqa: E402

PREDICTORS = {"(a) overall mean": overall_mean,
              "(b) own participant mean [ORACLE]": own_participant_mean,
              "(c) video mean (training participants)": video_mean,
              "control (d) trial position only": position_only}
TARGETS = ["arousal_z", "rating_arousal"]
MODES = {"unseen participant": False, "unseen participant + video": True}


def baseline_trials():
    """Discovery trials with a recording and an arousal rating, plus arousal_z and position."""
    trials = load_trials()
    arousal = trials.groupby("participant_id")["rating_arousal"]
    # z over all of the participant's labelled trials, before keeping those with a recording
    trials["arousal_z"] = (trials["rating_arousal"] - arousal.transform("mean")) / arousal.transform("std")
    trials["position"] = trial_position(trials)
    return trials[trials["has_recording"] & trials["rating_arousal"].notna()].reset_index(drop=True)


def main():
    trials = baseline_trials()
    folds = participant_folds(participants(), 5, seed=0)
    rows = []
    for target in TARGETS:
        for mode, unseen_videos in MODES.items():
            for name, predict in PREDICTORS.items():
                row = evaluate(trials, predict, target, folds, unseen_videos)
                rows.append({"target": target, "mode": mode, "predictor": name} | row)
                print(target, mode, name, {k: round(v, 3) for k, v in row.items()
                                           if k in ("r_within", "r2", "mae", "r_within_p")}, flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "baselines.csv", index=False)


if __name__ == "__main__":
    main()
