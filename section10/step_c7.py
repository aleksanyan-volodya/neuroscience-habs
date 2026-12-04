"""C7: synchronisation between signals as a feature (Selima).

Per trial, how much two signals move together during the video: the Pearson r of their
curves (feature table, 4 points per second, z-scored within participant-day as in A4) from
onset to VIDEO_END, the second curve shifted by the delay of A2 (results/stepA/a2_pairs.csv) when A2 separates the
pair, rounded to the 0.25 s grid; 0 s otherwise.
Signals: the four preregistered curves of A4 (eeg_alpha_occipital, heart_rate, breath_rate,
skin_fast), so 6 pairs.
  null : signal 1 of a trial paired with signal 2 of ANOTHER trial of the same person
         (N_NULL random pairings): the coupling expected from the shared onset response alone.
  (a)  does coupling follow arousal? within-participant r between coupling and arousal_z,
       averaged over participants, 95% CI by participant resamples, p against the same
       statistic on the null pairings.
  (b)  does it improve the model? C2's all-signals model (each signal's opinion, second
       ridge, nested) with and without a 'Coupling' opinion (ridge on the 6 couplings),
       paired participant resamples.
    python -m section10.step_c7
Writes results/step_c7_<group>.csv.
"""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

import step_a
import step_a4
from feature_table import FOLDERS, JOIN_KEY, load_feature_table
from section10.a4_features import a4_data
from section10.combine import resampled_r, stacked_predictions, summary
from section10.models import TARGETS, zscore
from splits import participant_folds
from trials import load_trials

ROOT = Path(__file__).resolve().parent.parent
TARGET = "arousal_z"
CURVES = {"EEG": "eeg_alpha_occipital", "ECG": "heart_rate", "Resp": "breath_rate", "GSR": "skin_fast"}
N_NULL = 200
STEP_S = 0.25


def curves_z(group):
    """Trials (same keep rule as a4_data) and their z-scored curves: dict signal -> (trials, time)."""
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
    return trials, {s: Xz[:, :, names.index(c)] for s, c in CURVES.items()}


def coupling(a, b, lag_bins):
    """Row-wise Pearson r of a[:, video] and b[:, video + lag] (NaN-aware; NaN if < 8 points)."""
    t = step_a.T
    video = np.flatnonzero((t >= 0) & (t <= step_a.VIDEO_END))
    x, y = a[:, video], b[:, video + lag_bins]
    ok = np.isfinite(x) & np.isfinite(y)
    n = ok.sum(axis=1)
    x, y = np.where(ok, x, np.nan), np.where(ok, y, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        xc = x - np.nanmean(x, axis=1, keepdims=True)
        yc = y - np.nanmean(y, axis=1, keepdims=True)
        r = np.nansum(xc * yc, axis=1) / np.sqrt(np.nansum(xc ** 2, axis=1) * np.nansum(yc ** 2, axis=1))
    return np.where(n >= 8, r, np.nan)


def within_r(values, target, people):
    """Mean over participants of the within-participant Pearson r (NaN rows dropped)."""
    df = pd.DataFrame({"p": people, "x": values, "y": target}).dropna()
    rs = df.groupby("p").apply(lambda g: g["x"].corr(g["y"]) if len(g) > 4 else np.nan, include_groups=False)
    return rs


def other_trial(people, rng):
    """For each row, the index of another random row of the same participant."""
    out = np.empty(len(people), dtype=int)
    for idx in pd.Series(np.arange(len(people))).groupby(people).indices.values():
        out[idx] = idx[(np.arange(len(idx)) + rng.integers(1, len(idx), len(idx))) % len(idx)]
    return out


def main(group="discovery"):
    rng = np.random.default_rng(0)
    trials, Z = curves_z(group)
    people = trials["participant_id"].to_numpy()
    y = trials[TARGET].to_numpy(float)
    a2 = pd.read_csv(ROOT / "results" / "stepA" / "a2_pairs.csv").set_index(["a", "b"])
    rows, couplings = [], {}
    for s1, s2 in combinations(CURVES, 2):
        pair = a2.loc[(CURVES[s1], CURVES[s2])]
        lag = int(round(-pair["onset_diff_s"] / STEP_S)) if pair["separated"] else 0  # > 0: s2 starts later
        real = coupling(Z[s1], Z[s2], lag)
        couplings[f"{s1}-{s2}"] = real
        nulls = [coupling(Z[s1], Z[s2][other_trial(people, rng)], lag) for _ in range(N_NULL)]
        rs = within_r(real, y, people)
        ids = rs.index.to_numpy()
        boot = [np.nanmean(rs.to_numpy()[rng.integers(0, len(rs), len(rs))]) for _ in range(2000)]
        null_stat = np.array([np.nanmean(within_r(nv, y, people)) for nv in nulls[:50]])
        rows.append({"pair": f"{s1}-{s2}", "lag_s": lag * STEP_S, "n_trials": int(np.isfinite(real).sum()),
                     "coupling_mean": np.nanmean(real), "null_coupling_mean": np.nanmean([np.nanmean(n) for n in nulls]),
                     "coupling_p_above_null": float(np.mean([np.nanmean(n) >= np.nanmean(real) for n in nulls])),
                     "arousal_r": np.nanmean(rs), "arousal_r_low": np.percentile(boot, 2.5),
                     "arousal_r_high": np.percentile(boot, 97.5),
                     "arousal_p_vs_null": float(np.mean(np.abs(null_stat) >= abs(np.nanmean(rs))))})
        print(rows[-1], flush=True)
    # (b) add a Coupling opinion to the all-signals model of C2
    data, features = a4_data(group)
    data = data.merge(pd.DataFrame(couplings).assign(**{k: trials[k] for k in JOIN_KEY}), on=JOIN_KEY, how="left")
    data = data[data[TARGET].notna()].reset_index(drop=True)
    folds = participant_folds(sorted(data["participant_id"].unique()), 5, seed=0)
    columns = {s: [c] for s, c in features[TARGET].items()}
    plus = columns | {"Coupling": list(couplings)}
    base = stacked_predictions(data, columns, TARGET, folds)
    more = stacked_predictions(data, plus, TARGET, folds)
    pred = base[["participant_id", "y"]].reset_index(drop=True)
    pred["signals"] = base["+".join(columns)].to_numpy()
    pred["signals + coupling"] = more["+".join(plus)].to_numpy()
    r = resampled_r(pred, ["signals", "signals + coupling"])
    difference = r["signals + coupling"] - r["signals"]
    for name in ["signals", "signals + coupling"]:
        rows.append({"pair": f"(b) model: {name}"} | {f"model_{k}": v for k, v in summary(r[name]).items()})
    rows.append({"pair": "(b) gain from coupling"} | {f"model_{k}": v for k, v in summary(difference).items()}
                | {"model_p_one_sided": float((difference.iloc[1:] <= 0).mean())})
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "results" / f"step_c7_{group}.csv", index=False)
    print(table.round(3).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
