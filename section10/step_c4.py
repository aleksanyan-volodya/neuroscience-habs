"""C4: does respecting each signal's timing help? (Selima)

The all-signals model of C2 (each signal's ridge opinion, then a second ridge on the opinions,
nested, unseen participants) on arousal, with three ways of cutting the curves:
  (1) "same 1-10 s"  : every signal averaged over the same window, 1 to 10 s after onset;
  (2) "own A3 window": each signal's own A3 window (the official A4 features);
  (3) "wrong windows": each signal gets another signal's A3 window (control; EEG gets Resp's,
      Resp gets GSR's, GSR gets EEG's).
Only the windows change: same trials, folds and signals (those with an arousal A3 window).
Within-participant r with 2,000 paired participant resamples; differences (2)-(1) and (2)-(3).
Discovery only: the TODO asks for scores on confirmation, which stays closed until the freeze.
    python -m section10.step_c4
Writes results/step_c4_<group>.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import step_a4
from section10 import a4_features
from section10.combine import resampled_r, stacked_predictions, summary
from splits import participant_folds

ROOT = Path(__file__).resolve().parent.parent
TARGET = "arousal_z"
SAME = (1.0, 10.0)


def scheme_windows(scheme, own):
    """Window per curve for one scheme; `own` = {curve: A3 window} of the signals used."""
    curves = list(own)
    if scheme == "own A3 window":
        return dict(own)
    if scheme == "same 1-10 s":
        return {c: SAME for c in curves}
    rotated = curves[1:] + curves[:1]  # each curve takes the next one's window
    return {c: own[r] for c, r in zip(curves, rotated)}


def data_with_windows(windows, group):
    """a4_data with step_a4.get_a3_window replaced by the given windows (None elsewhere)."""
    original = step_a4.get_a3_window
    step_a4.get_a3_window = lambda window_data, signal: (
        windows.get(signal) if window_data.get(signal, {}).get("target") == "rating_arousal" else original(window_data, signal))
    try:
        return a4_features.a4_data(group)
    finally:
        step_a4.get_a3_window = original


def main(group="discovery"):
    data, features = a4_features.a4_data(group)
    import json
    a3 = json.loads((ROOT / "results" / "stepA" / a4_features.WINDOW_FILES[TARGET]).read_text())
    used = {signal: curve for signal, curve in a4_features.CURVES.items() if signal in features[TARGET]}
    own = {curve: tuple(step_a4.get_a3_window(a3, curve)) for curve in used.values()}
    preds = {}
    for scheme in ["same 1-10 s", "own A3 window", "wrong windows"]:
        windows = scheme_windows(scheme, own)
        data, features = data_with_windows(windows, group)
        trials = data[data[TARGET].notna()].reset_index(drop=True)
        folds = participant_folds(sorted(trials["participant_id"].unique()), 5, seed=0)
        columns = {s: [c] for s, c in features[TARGET].items()}
        pred = stacked_predictions(trials, columns, TARGET, folds)
        preds[scheme] = pred["+".join(columns)].to_numpy()
        base = pred[["participant_id", "y"]].reset_index(drop=True)
        print(scheme, {used_s: windows[c] for used_s, c in used.items()}, flush=True)
    for scheme, values in preds.items():
        base[scheme] = values
    names = list(preds)
    r = resampled_r(base, names)
    rows = [{"comparison": name, "windows": str({s: scheme_windows(name, own)[c] for s, c in used.items()})}
            | summary(r[name]) for name in names]
    for other in ["same 1-10 s", "wrong windows"]:
        difference = r["own A3 window"] - r[other]
        rows.append({"comparison": f"own A3 window - {other}"} | summary(difference)
                    | {"p_one_sided": float((difference.iloc[1:] <= 0).mean())})
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "results" / f"step_c4_{group}.csv", index=False)
    print(table.round(3).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
