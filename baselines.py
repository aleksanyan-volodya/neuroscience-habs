"""Predictors that use no physiology: the trivial baselines and negative control (d).

Each has the signature `predict(train, test, target)` used by evaluate.py.
Rules: reports/evaluation_rules.md, sections 5 and 7.
"""

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold

ALPHAS = np.logspace(-3, 3, 7)
INNER_FOLDS = 5


def overall_mean(train, test, target):
    """(a) The mean rating of the training trials."""
    return np.full(len(test), train[target].mean())


def own_participant_mean(train, test, target):
    """(b) ORACLE: each test participant's mean over their own test trials.

    Uses test ratings, so no model could know it for an unseen participant; it is
    a reference row, not a baseline to beat. For a z-scored target it is about 0.
    """
    return test.groupby("participant_id")[target].transform("mean").to_numpy()


def video_mean(train, test, target):
    """(c) The video's mean rating over training participants (repeated views averaged first).

    A video no training participant saw (always the case for unseen videos)
    gets the training mean.
    """
    per_person = train.groupby(["video", "participant_id"])[target].mean()
    means = per_person.groupby("video").mean()
    return test["video"].map(means).fillna(train[target].mean()).to_numpy()


def trial_position(trials):
    """Position of each trial in its recording (0 = first video), from the video onsets.

    Needs a recording (onset_s and recording_day); other trials get NaN. Works
    for cohort 1, which has no video_presentation_order.
    """
    session = trials.groupby(["participant_id", "recording_day"])["onset_s"]
    return session.rank(method="first") - 1


def ridge_predict(train, test, target, features):
    """Ridge regression; penalty chosen by inner cross-validation grouped by participant."""
    search = GridSearchCV(Ridge(), {"alpha": ALPHAS}, cv=GroupKFold(INNER_FOLDS),
                          scoring="neg_mean_squared_error")
    search.fit(train[features], train[target], groups=train["participant_id"])
    return search.predict(test[features])


def position_only(train, test, target):
    """Negative control (d): ridge on trial position alone (column `position`)."""
    return ridge_predict(train, test, target, ["position"])
