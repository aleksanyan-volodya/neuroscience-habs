"""Clarisa's A4 features (step_a4.py) for any participant group: one builder for steps B and C.

Per signal and target, the mean of the curve z-scored within participant-day over the window
that A3 chose on discovery (results/stepA/a3_windows_*.json; EEG = window without the first
second). The functions are Clarisa's; only the loading differs: load_feature_table and
load_trials(group) instead of step_a.load, so that confirmation runs through the same code.
Trials kept as in step_a.load: a recording, at 1 kHz, not ending before onset + 10 s.
Targets as in the evaluation rules: z-scored over all labelled trials of the participant.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

import step_a
import step_a4
from feature_table import FOLDERS, JOIN_KEY, load_feature_table
from section10.models import TARGETS, zscore
from trials import load_trials

ROOT = Path(__file__).resolve().parent.parent
CURVES = dict(zip(["EEG", "ECG", "Resp", "GSR"], step_a4.SIGNALS))  # eeg_alpha_occipital, heart_rate, ...
WINDOW_FILES = {"arousal_z": "a3_windows_rating_arousal.json", "valence_z": "a3_windows_rating_valence.json"}


def a4_data(group="discovery"):
    """Kept trials with targets and features, and {target: {signal: feature column}}.

    A signal without an A3 window for a target has no column for it (never invented).
    features["pre"]: every signal's mean over the pre-video seconds, as step_a4 builds it (control b).
    """
    labels = load_trials(group)
    labels[list(TARGETS)] = zscore(labels[list(TARGETS.values())], labels["participant_id"]).to_numpy()
    table = load_feature_table(ROOT / "data" / "features" / FOLDERS[group])
    trials = table.merge(labels[JOIN_KEY + list(TARGETS)], on=JOIN_KEY, validate="one_to_one")
    keep = trials["has_recording"] & (trials["not_1khz"] == False) & trials["in_file"]  # noqa: E712
    trials = trials[keep.astype(bool)].reset_index(drop=True)

    curves = step_a.curve_columns(trials.columns)
    names = sorted(curves)
    X = np.stack([trials[[c for _, c in curves[n]]].to_numpy(float) for n in names], axis=2)
    pday = trials["participant_id"].astype(str) + "_" + trials["recording_day"].astype(str)
    Xz = step_a4.zscore_features_by_participant_day(X, pd.DataFrame({"pday": pday}))

    values, features = {}, {}
    for target, file in WINDOW_FILES.items():
        windows = json.loads((ROOT / "results" / "stepA" / file).read_text())
        features[target] = {}
        for signal, curve in CURVES.items():
            window = step_a4.get_a3_window(windows, curve)
            if window is not None:
                features[target][signal] = f"{target}|{signal}"
                values[f"{target}|{signal}"] = step_a4.extract_window_feature(Xz, curve, window, names)
    pre = (step_a4.PRE_VIDEO_START, step_a4.PRE_VIDEO_END - 0.001)
    features["pre"] = {signal: f"pre|{signal}" for signal in CURVES}
    for signal, curve in CURVES.items():
        values[f"pre|{signal}"] = step_a4.extract_window_feature(Xz, curve, pre, names)
    ids = trials[JOIN_KEY + ["cohort", "recording_day", "onset_s"] + list(TARGETS)]
    return pd.concat([ids, pd.DataFrame(values)], axis=1), features
