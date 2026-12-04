"""
A6: Could the EEG result come from muscles or movement instead of the brain?

Repeats A3 (when does the signal know the rating) and A4 (does it predict ratings on unseen
participants) for EEG band power from different parts of the head, and for the muscle proxy.

EEG groups (from the region curves of the feature table, 3 bands each):
    all        every region
    inner      central + parietal          (the group the TODO asks for)
    outer      frontal + temporal          (closest to face and neck muscles)
    occipital  occipital only              (the main EEG signal of A4)
Muscle proxy: eeg_muscle_early and eeg_muscle_late (30-45 Hz, outer ring), alone.
The proxy only exists as window values, so it has an A4 score but no A3 curve.

Features for A4 are the fixed windows (early 1-3 s, late 3-10 s) of each band, z-scored within
participant-day, no baseline subtraction (the same levels as A4). Fixed windows are used so that no
window is chosen from the data. The folds are the same as in A4, so scores are comparable.

READING RULE, written before any result (arousal is the main target; valence is secondary):
  1. If "all" is not above its own chance band, there is no EEG score to attribute to muscle.
  2. Otherwise the EEG result MAY reflect muscle or movement if any of these holds:
       - "inner" is not above its chance band;
       - the paired difference outer - inner has an interval above 0;
       - the muscle proxy alone is above chance and its difference from "all" has an interval
         that contains 0 or lies above 0.
  3. The result SURVIVES removing the outer ring if "inner" is above chance and the interval of
     all - inner contains 0, and none of the conditions in 2 holds.
  Intervals are participant resamples. Nothing here is a main test: A6 is exploratory.

Run from the repository root:
    python step_a6.py
Quick pipeline test (few shuffles, numbers meaningless):
    python step_a6.py --fast
Test on synthetic data:
    python step_a6.py --demo --fast
"""

import argparse
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline

import step_a
import step_a4
import baselines
from splits import participant_folds

SEED = 0
BANDS = ["theta", "alpha", "beta"]
GROUPS = ["all", "inner", "outer", "occipital"]
EARLY = (1.0, 3.0)
LATE = (3.0, 10.0)
PRE = (-3.0, -0.001)                 # same pre-video interval as the A4 control
TARGETS = ["arousal_z", "valence_z"]          # arousal = main, valence = secondary
EEG_CURVE = re.compile(r"^eeg_(theta|alpha|beta)_(.+)$")


# ---------------------------------------------------------------- which curve belongs to which group
def region_group(region):
    r = region.lower()
    if "occip" in r:
        return "occipital"
    if "pariet" in r or "central" in r:
        return "inner"
    if "front" in r or "temp" in r:
        return "outer"
    return None


def eeg_groups(names):
    """{group: {band: [curve indices]}}. Prints the mapping so it can be checked against the montage."""
    groups = {g: {b: [] for b in BANDS} for g in GROUPS}
    unassigned = []
    for i, n in enumerate(names):
        m = EEG_CURVE.match(n)
        if not m or m.group(2).startswith("muscle"):
            continue
        band, region = m.groups()
        groups["all"][band].append(i)
        g = region_group(region)
        if g is None:
            unassigned.append(n)
        else:
            groups[g][band].append(i)
    print("\nEEG curves used (check that the regions sit in the right group):")
    for g in GROUPS:
        for b in BANDS:
            print(f"  {g:>9} {b:>5}: {[names[i] for i in groups[g][b]]}")
    if unassigned:
        print(f"  in 'all' only (region not recognised): {unassigned}")
    missing = [g for g in GROUPS if any(len(groups[g][b]) == 0 for b in BANDS)]
    for g in missing:
        print(f"WARNING: group '{g}' has no curve for some band and is skipped")
    return {g: v for g, v in groups.items() if g not in missing}


def group_curves(X, groups):
    """Average the region curves of each group and band. Returns (trial, time, curve) and labels (group, band)."""
    labels, cols = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for g, bands in groups.items():
            for b in BANDS:
                cols.append(np.nanmean(X[:, :, bands[b]], axis=2))
                labels.append((g, b))
    return np.stack(cols, axis=2), labels


# ---------------------------------------------------------------- A3 for the groups
def a3_curves(Xc, meta, target, n_shuf, n_boot):
    """Same computation as A3 in step_a.py: within-participant correlation with the rating at every time point,
    averaged over participants, with a shuffled-ratings null band."""
    rng = np.random.default_rng(SEED)
    pids = meta["participant_id"].values
    y_all = meta[target].values.astype(float)
    Rs, null_sum, n_used = [], 0.0, 0
    for p in np.unique(pids):
        idx = np.flatnonzero(pids == p)
        ok = ~np.isnan(y_all[idx])
        xs, ys = Xc[idx][ok], y_all[idx][ok]
        if len(ys) < 10 or ys.std() == 0:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            xs = (xs - np.nanmean(xs, 0)) / np.nanstd(xs, 0)
        xs = np.nan_to_num(xs, nan=0.0, posinf=0.0, neginf=0.0).reshape(len(ys), -1)
        ys = (ys - ys.mean()) / ys.std()
        Rs.append((ys @ xs / len(ys)).reshape(len(step_a.T), -1))
        perms = np.stack([rng.permutation(ys) for _ in range(n_shuf)])
        null_sum = null_sum + perms @ xs / len(ys)
        n_used += 1
    R = np.stack(Rs)
    null = (null_sum / n_used).reshape(n_shuf, len(step_a.T), -1)
    mean_r = R.mean(0)
    boots = np.stack([R[rng.integers(0, len(R), len(R))].mean(0) for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    scan = (step_a.T >= 0) & (step_a.T <= step_a.VIDEO_END)           # the rating zone is never used
    thr = np.percentile(np.abs(null[:, scan, :]).max(1), 95, axis=0)
    return dict(mean_r=mean_r, lo=lo, hi=hi, null=null, thr=thr, scan=scan, n_used=n_used)


def a3_report(res, labels, target, out):
    T = step_a.T
    rows = []
    for c, (g, b) in enumerate(labels):
        row = dict(target=target, group=g, band=b, peak_abs_r=float(np.abs(res["mean_r"][res["scan"], c]).max()),
                   threshold=float(res["thr"][c]))
        for label, t_min in [("window", 0.0), ("window_wo_first_s", 1.0)]:
            m = res["scan"] & (T >= t_min) & (np.abs(res["mean_r"][:, c]) > res["thr"][c])
            r_ = step_a.runs(m)
            best = max(r_, key=lambda ab: ab[1] - ab[0]) if r_ else None
            row[label] = "none" if best is None else f"{T[best[0]]:.2f} to {T[best[1]]:.2f}"
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / f"a6_a3_windows_{target}.csv", index=False)

    fig, axs = plt.subplots(1, len(BANDS), figsize=(4.2 * len(BANDS), 3.2), sharey=True, squeeze=False)
    colours = dict(all="k", inner="tab:blue", outer="tab:orange", occipital="tab:green")
    for ax, b in zip(axs[0], BANDS):
        ref = labels.index(("all", b)) if ("all", b) in labels else None
        if ref is not None:
            ax.fill_between(T, *np.percentile(res["null"][:, :, ref], [2.5, 97.5], axis=0), color="grey", alpha=0.3)
            ax.axhline(res["thr"][ref], c="r", ls=":", lw=0.8)
            ax.axhline(-res["thr"][ref], c="r", ls=":", lw=0.8)
        for c, (g, bb) in enumerate(labels):
            if bb == b:
                ax.plot(T, res["mean_r"][:, c], lw=1.4, c=colours.get(g), label=g)
        ax.axvline(0, c="k", ls="--", lw=0.8)
        ax.axvline(step_a.VIDEO_END, c="k", ls="--", lw=0.8)
        ax.axvspan(step_a.VIDEO_END, T[-1], color="grey", alpha=0.12)
        ax.set(title=f"EEG {b}", xlabel="time from onset (s)")
    axs[0][0].set_ylabel(f"mean r with {target}")
    axs[0][0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / f"a6_a3_{target}.png", dpi=200)
    plt.close(fig)
    print(f"A3 {target}: {res['n_used']} participants used")


# ---------------------------------------------------------------- A4 for the groups and the muscle proxy
def read_muscle(features_dir):
    files = sorted(Path(features_dir).glob("P*.csv.gz"))
    keep = lambda c: c in step_a.JOIN_KEY or c.startswith("eeg_muscle_")
    t = pd.concat((pd.read_csv(f, usecols=keep) for f in files), ignore_index=True)
    if not any(c.startswith("eeg_muscle_") for c in t.columns):
        raise SystemExit("No eeg_muscle_* columns in the feature table.")
    t["start_marker"] = pd.to_numeric(t["start_marker"], errors="coerce").astype("Int64")
    return t


def zscore_within(data, col):
    def z(v):
        sd = v.std(ddof=0)
        return (v - v.mean()) / sd if np.isfinite(sd) and sd > 0 else pd.Series(np.nan, index=v.index)
    return data.groupby("pday")[col].transform(z)


def window_mean(curve, win):
    idx = step_a4.window_indices(*win)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(curve[:, idx], axis=1)


def add_features(data, Xg, labels, meta, muscle):
    Xz = step_a4.zscore_features_by_participant_day(Xg, meta)
    for c, (g, b) in enumerate(labels):
        data[f"{g}_{b}_early"] = window_mean(Xz[:, :, c], EARLY)
        data[f"{g}_{b}_late"] = window_mean(Xz[:, :, c], LATE)
        data[f"{g}_{b}_pre"] = window_mean(Xz[:, :, c], PRE)
    data = data.merge(muscle, on=step_a.JOIN_KEY, how="left", validate="one_to_one")
    for w in ["pre", "early", "late"]:
        data[f"muscle_{w}"] = zscore_within(data, f"eeg_muscle_{w}")
    return data


def ridge_multi(features):
    """Ridge on a list of features: median imputation, penalty chosen by participant-grouped inner folds."""
    def predict(train, test, target):
        pipe = Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                         ("ridge", Ridge())])
        search = GridSearchCV(pipe, {"ridge__alpha": step_a4.ALPHAS},
                              cv=GroupKFold(n_splits=step_a4.N_INNER_FOLDS),
                              scoring="neg_mean_squared_error", n_jobs=-1)
        search.fit(train[features], train[target], groups=train["participant_id"])
        return search.predict(test[features])
    return predict


def model_specs(groups):
    specs = []
    for g in groups:
        specs.append((f"eeg_{g}",
                      [f"{g}_{b}_{w}" for b in BANDS for w in ("early", "late")],
                      [f"{g}_{b}_pre" for b in BANDS]))
    specs.append(("muscle_proxy", ["muscle_early", "muscle_late"], ["muscle_pre"]))
    return specs


def per_participant_r(oof, td, target):
    """Within-participant correlation of each person, taken from the out-of-fold predictions.
    Returns None if the prediction table does not have the columns this needs."""
    pred_col = next((c for c in ("pred", "prediction", "y_pred", "predicted") if c in oof.columns), None)
    if pred_col is None:
        return None
    truth = oof[target] if target in oof.columns else td[target].reindex(oof.index)
    pid = oof["participant_id"] if "participant_id" in oof.columns else td["participant_id"].reindex(oof.index)
    df = pd.DataFrame({"p": pid.values, "y": truth.values, "yhat": oof[pred_col].values})
    r = {}
    for p, g in df.groupby("p"):
        if len(g) > 2 and g["y"].std() > 0 and g["yhat"].std() > 0:
            r[p] = g["y"].corr(g["yhat"])
    return pd.Series(r, dtype=float)


def paired_difference(ra, rb, n_boot):
    both = pd.concat([ra, rb], axis=1, join="inner").dropna()
    d = (both.iloc[:, 0] - both.iloc[:, 1]).values
    rng = np.random.default_rng(SEED)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi), int(len(d))


def above_chance(row):
    return bool(pd.notna(row.get("r_within")) and pd.notna(row.get("r_within_chance_high"))
                and row["r_within"] > row["r_within_chance_high"])


def verdict(rows, diffs):
    """Apply the reading rule written at the top of this file."""
    if not above_chance(rows["eeg_all"]):
        return "EEG from all regions is not above its chance band: there is no EEG score to attribute to muscle."
    flags = []
    if "eeg_inner" in rows and not above_chance(rows["eeg_inner"]):
        flags.append("inner (central + parietal) is not above chance")
    d = diffs.get("outer_minus_inner")
    if d and d[1] > 0:
        flags.append("outer scores above inner (interval above 0)")
    d = diffs.get("muscle_minus_all")
    if above_chance(rows["muscle_proxy"]) and (d is None or d[2] >= 0):
        flags.append("the muscle proxy alone is above chance and matches all-region EEG")
    if flags:
        return "The EEG result MAY reflect muscle or movement: " + "; ".join(flags) + "."
    d = diffs.get("all_minus_inner")
    if "eeg_inner" in rows and above_chance(rows["eeg_inner"]) and (d is None or d[1] <= 0 <= d[2]):
        return "The EEG score SURVIVES removing the outer ring (inner is above chance, all - inner contains 0)."
    return "Inconclusive under the rule: see the numbers."


def run_a6(X, meta, names, muscle, out, n_boot, n_shuf):
    groups = eeg_groups(names)
    if "all" not in groups:
        raise SystemExit("No EEG band-by-region curves found in the feature table.")
    Xg, labels = group_curves(X, groups)

    # ---- A3 on baseline-corrected curves (the A1-A3 convention)
    Xb = step_a.preprocess(Xg, meta)
    for target in ["rating_arousal", "rating_valence"]:
        res = a3_curves(Xb, meta, target, n_shuf, n_boot)
        a3_report(res, labels, target, out)

    # ---- A4 on window levels (the A4 convention)
    data = add_features(meta.copy().reset_index(drop=True), Xg, labels, meta, muscle)
    data = step_a4.add_targets(data)
    step_a4.evaluate.N_RESAMPLES = n_boot
    step_a4.evaluate.N_SHUFFLES = n_shuf
    person_fold = participant_folds(sorted(data["participant_id"].unique()), n_folds=step_a4.N_OUTER_FOLDS, seed=SEED)

    all_rows, summary = [], {}
    specs = model_specs(groups)
    for target in TARGETS:
        print(f"\n========== A6 / A4-style models: {target} ==========")
        td = data[data[target].notna()].copy()
        fold = person_fold.loc[person_fold.index.isin(td["participant_id"].unique())]
        rows, rpp = {}, {}
        for name, feats, ctrl in specs:
            print(f"Fitting {name} ({len(feats)} features)")
            row, oof = step_a4.evaluate_model(td, ridge_multi(feats), target, fold, name, target, run_chance=True)
            row["n_features"] = len(feats)
            rows[name] = row
            rpp[name] = per_participant_r(oof, td, target)
            all_rows.append(row)
            crow, _ = step_a4.evaluate_model(td, ridge_multi(ctrl), target, fold, f"control_pre_video_{name}",
                                             target, run_chance=False)
            all_rows.append(crow)
        brow, _ = step_a4.evaluate_model(td, baselines.video_mean, target, fold, "baseline_video_mean", target,
                                         run_chance=False)
        all_rows.append(brow)

        diffs = {}
        if all(v is not None for v in rpp.values()):
            for key, a, b in [("all_minus_inner", "eeg_all", "eeg_inner"),
                              ("outer_minus_inner", "eeg_outer", "eeg_inner"),
                              ("muscle_minus_all", "muscle_proxy", "eeg_all")]:
                if a in rpp and b in rpp:
                    diffs[key] = paired_difference(rpp[a], rpp[b], n_boot)
            check = {k: (float(v.mean()), rows[k]["r_within"]) for k, v in rpp.items()}
            off = {k: c for k, c in check.items() if abs(c[0] - c[1]) > 0.02}
            if off:
                print("NOTE: my per-participant r differs from evaluate.scores for", off,
                      "(different handling of constant predictions?). The paired intervals use my values.")
        else:
            print("NOTE: the out-of-fold table has no prediction column I recognise "
                  f"({list(oof.columns)}); paired differences are skipped.")

        v = verdict(rows, diffs) if target == "arousal_z" else "(valence is secondary: read the table, no rule applied)"
        summary[target] = dict(verdict=v, paired_differences={k: dict(mean=d[0], low=d[1], high=d[2], n=d[3])
                                                              for k, d in diffs.items()})
        print("\nPaired differences in within-participant r (95% interval over participants):")
        for k, d in diffs.items():
            print(f"  {k:>18}: {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]  (n={d[3]})")
        print("Reading rule:", v)

    results = pd.DataFrame(all_rows)
    results.to_csv(out / "a6_results.csv", index=False)
    json.dump(summary, open(out / "a6_summary.json", "w"), indent=1)
    show = ["target", "model", "r_within", "r_within_low", "r_within_high", "r_within_chance_low",
            "r_within_chance_high", "r_within_p", "r2"]
    print("\n========== A6 RESULTS ==========")
    print(results[[c for c in show if c in results.columns]].to_string(index=False))
    scores_figure(results, out)
    print(f"\nSaved: {out / 'a6_results.csv'}, {out / 'a6_summary.json'}, figures in {out}")


def scores_figure(results, out):
    order = [m for m in ["eeg_all", "eeg_inner", "eeg_outer", "eeg_occipital", "muscle_proxy"]
             if m in set(results["model"])]
    fig, axs = plt.subplots(1, len(TARGETS), figsize=(4.6 * len(TARGETS), 3.4), sharey=True, squeeze=False)
    for ax, target in zip(axs[0], TARGETS):
        sub = results[results["target"] == target].set_index("model")
        for i, m in enumerate(order):
            r = sub.loc[m]
            ax.fill_between([i - 0.3, i + 0.3], r["r_within_chance_low"], r["r_within_chance_high"], color="grey", alpha=0.3)
            ax.errorbar(i, r["r_within"], yerr=[[r["r_within"] - r["r_within_low"]], [r["r_within_high"] - r["r_within"]]],
                        fmt="o", c="k", capsize=3)
            c = f"control_pre_video_{m}"
            if c in sub.index:
                ax.plot(i + 0.15, sub.loc[c, "r_within"], "x", c="tab:red")
        ax.axhline(0, c="k", lw=0.6)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([m.replace("eeg_", "EEG\n").replace("muscle_proxy", "muscle\nproxy") for m in order], fontsize=8)
        ax.set_title(f"{target}  (grey = chance band, red x = pre-video control)", fontsize=8)
    axs[0][0].set_ylabel("within-participant r")
    fig.tight_layout()
    fig.savefig(out / "a6_scores.png", dpi=200)
    fig.savefig(out / "a6_scores.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- synthetic data in the team's format
def make_demo(folder, n_part=30, n_trials=40, seed=1):
    rng = np.random.default_rng(seed)
    regions = ["frontal", "central", "temporal_left", "temporal_right", "parietal", "occipital"]
    names = [f"eeg_{b}_{r}" for b in BANDS for r in regions]
    folder = Path(folder)
    (folder / "feature_table").mkdir(parents=True, exist_ok=True)
    T = step_a.T
    tt = np.clip(T, 0, None)
    labels, split = [], []
    for p in range(n_part):
        pid, frames = f"P{p:03d}", []
        for day in (1, 2):
            n = n_trials
            arousal = rng.integers(1, 10, n)
            a = (arousal - 5) / 4
            level = rng.normal(0, 1, len(names))
            curves = np.zeros((n, len(T), len(names)))
            for ci, nm in enumerate(names):
                outer = any(k in nm for k in ("frontal", "temporal"))
                gain = 0.5 if outer else (0.3 if "occipital" in nm else 0.1)   # outer ring: strongest link to rating
                resp = -0.4 * (1 - np.exp(-tt / 0.5)) * np.exp(-tt / 6)
                curves[:, :, ci] = (level[ci] + resp[None, :] * (1 + gain * a[:, None] * 3)
                                    + rng.normal(0, 0.4, (n, len(T))))
            late = (T >= 3) & (T <= 10)
            df = pd.DataFrame(dict(
                participant_id=pid, start_marker=day * 1000 + np.arange(n), video=[f"v{k % 20}" for k in range(n)],
                cohort=1 + p % 5, day=day, recording_day=day, has_recording=True, in_file=True, not_1khz=False,
                onset_s=30.0 + 25.0 * np.arange(n)))
            for w in ["pre", "early", "late"]:
                df[f"eeg_muscle_{w}"] = 0.5 + (0.4 * a if w != "pre" else 0.0) + rng.normal(0, 0.3, n)
            curve_cols = {f"{nm}@{T[ti] - 0.125:+.2f}": curves[:, ti, ci]
                          for ci, nm in enumerate(names) for ti in range(len(T))}
            frames.append(pd.concat([df, pd.DataFrame(curve_cols)], axis=1))
            for k in range(n):
                labels.append(dict(participant_id=pid, start_marker=day * 1000 + k, video=f"v{k % 20}",
                                   rating_arousal=int(arousal[k]), rating_valence=int(rng.integers(1, 10)),
                                   final_emotion_label="neutral"))
        pd.concat(frames, ignore_index=True).to_csv(folder / "feature_table" / f"{pid}.csv.gz", index=False)
        split.append(dict(participant_id=pid, cohort=1 + p % 5, group="discovery"))
    pd.DataFrame(labels).to_csv(folder / "labels_train.csv", index=False)
    pd.DataFrame(split).to_csv(folder / "participants.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features/feature_table")
    ap.add_argument("--labels", default="data/labels_train.csv")
    ap.add_argument("--split", default="split_files/participants.csv")
    ap.add_argument("--out", default="results/stepA6")
    ap.add_argument("--exclude-sessions", default=None, help="CSV of GSR-failed sessions (participant_id, recording_day), e.g. split_files/gsr_excluded_sessions.csv")
    ap.add_argument("--exclude-scope", choices=["skin", "all"], default="skin", help="skin: only skin curves of those sessions become missing; all: drop all their trials")
    ap.add_argument("--demo", action="store_true", help="run on synthetic data in the same format")
    ap.add_argument("--fast", action="store_true", help="few shuffles and resamples (for testing only)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.demo:
        demo = out / "demo_data"
        make_demo(demo)
        args.features, args.labels, args.split = demo / "feature_table", demo / "labels_train.csv", demo / "participants.csv"
    n_boot, n_shuf = (100, 20) if args.fast else (2000, 1000)

    X, meta, names = step_a.load(args.features, args.labels, args.split, args.exclude_sessions, args.exclude_scope)
    muscle = read_muscle(args.features)
    run_a6(X, meta, names, muscle, out, n_boot, n_shuf)


if __name__ == "__main__":
    main()
