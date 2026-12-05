"""
B5: The cleanest test of "self": double centring (two-way fixed effects).

Question: when a person reacts more than others to this video, and more than their own usual, do they also rate it
higher? For every physiological feature we remove (a) each participant's own level and (b) each video's level, from both the
feature and the rating, and then ask whether what is left of the feature predicts what is left of the rating.
This is the two-way fixed-effects model of panel econometrics (participant effect + video effect).

Unit: one participant on one video. Repeated views of the same video by the same person are averaged first (as in B1), so
every participant counts once per video. Ratings: z-scored per participant (10.1; arousal main, valence secondary).
Features: window means of the four main signals (EEG alpha occipital, heart rate, breathing rate, skin fast) in the
early window (1-3 s) and the late window (3-10 s), z-scored inside each participant-day (no ratings used).
Optional: --windows-json adds the A3 window of each signal (arousal) as extra features.

Three coefficients per feature, to show WHERE a relation comes from (slope of rating on feature, both in SD units):
  participant-centred   only the person's own level removed. Follows the person's ups and downs over trials; it mixes
                        "this video is more arousing" with "this person reacted more".
  video-centred         only the video's level removed. Compares people who watched the same video; it mixes
                        "this person reacts more" with "this person rates higher" (rating style, mood that day).
  double-centred        both removed = the two-way fixed-effects slope. This is B5.
How to read the three: positive participant-centred and zero double-centred = the signal follows the video, not the
person's own deviation; double-centred above chance = the body carries something about the personal experience.
The standard two-way within transformation uses all raters of a video, own included. The own trial's share scales the numerator
and the denominator of the slope alike, so the slope is not biased by it (B4's leave-one-out deviation is a different target).
Unbalanced data (people saw different videos) are handled by alternating projections until the means are zero in both directions.

Which videos count: a video needs at least --min-viewers participants (default 5) and a participant at least
--min-videos videos (default 5) after that, repeated until stable. A video seen by one person tells nothing about the
video's effect. The script prints how many trials survive at 2, 3, 5, 10 and 20 viewers FIRST, and also the double-centred
slope at several limits (b5_sensitivity.csv). On discovery (80 participants, videos chosen from each person's preferences)
the power can be low; the interval width says it, and the report must say it.

Intervals: participants are resampled with replacement (a resampled copy of a participant counts as a new participant).
Chance band and p-value for the double-centred slope: the feature is shuffled among the participants who watched the same video
(the video's physiology distribution and rating distribution stay, only the pairing person-physiology is broken);
the slope is recomputed each time. p is two-sided: share of shuffles with |slope| at least the observed one (+1 in both).

READING RULE, written before any result (per feature):
  - "self": the double-centred interval excludes 0 AND the Holm-corrected shuffled p < 0.05 (Holm over the 8 fixed-window
    features of the target; an extra A3-window feature has no correction and uses its own p).
  - "follows the video, not the person's own deviation": not "self", but the participant-centred interval excludes 0.
  - "none detectable": neither. A clear zero is a result (stated with its interval, which says what size could be missed).
  - The "follows the video" label uses an uncorrected interval; with 8 features and two targets about one such label is
    expected by chance alone, so read it together with the three coefficients, not on its own.
  - B5 is not one of the 7 main tests: it is labelled exploratory in the PDF. Discovery first; confirmation only with the frozen choices.

Run from the repository root:
    python step_b5.py
Quick pipeline test:
    python step_b5.py --demo --fast
"""

import argparse
import json
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scipy.sparse as sp

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import step_a
import step_a5

SEED = 0
EARLY, LATE = (1.0, 3.0), (3.0, 10.0)
TARGETS = [("rating_arousal", "arousal"), ("rating_valence", "valence")]
MODES = [("participant", "participant-centred"), ("video", "video-centred"), ("both", "double-centred")]
VIEWER_LIMITS = [2, 3, 5, 10, 20]
MAX_IT = 500
TOL = 1e-9


# ---------------------------------------------------------------- features and units
def window_indices(start, end):
    idx = np.flatnonzero((step_a.T >= start - 1e-8) & (step_a.T <= end + 1e-8))
    if len(idx) == 0:
        raise ValueError(f"No time bins in [{start}, {end}]")
    return idx


def zscore_by_group(F, groups):
    Z = np.full_like(F, np.nan)
    for g in pd.unique(groups):
        m = groups == g
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mu, sd = np.nanmean(F[m], 0), np.nanstd(F[m], 0)
        Z[m] = (F[m] - mu) / np.where(sd > 0, sd, np.nan)
    return Z


def features(X, meta, names, flat_ids, windows_json=None):
    """Window means per trial for the four main signals, z-scored inside each participant-day. Skin is missing for
    participants with a flat GSR sensor. Returns the trial table, the feature matrix and the feature names."""
    d = meta.reset_index(drop=True).copy()
    specs = []
    for s in step_a.MAIN:
        if s in names:
            specs += [(f"{s}_early", s, EARLY), (f"{s}_late", s, LATE)]
    fixed = [s[0] for s in specs]
    if windows_json:
        wins = json.load(open(windows_json))
        for s in step_a.MAIN:
            w = wins.get(s, {}).get("window")
            if s in names and w:
                specs.append((f"{s}_a3", s, (w[0], w[1])))
            elif s in names:
                print(f"  A3 window: none for {s}, no extra feature")
    cols = []
    for label, s, win in specs:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            v = np.nanmean(X[:, window_indices(*win), names.index(s)], axis=1)
        if s == "skin_fast":
            v = np.where(d["participant_id"].isin(flat_ids), np.nan, v)
        cols.append(v)
    F = zscore_by_group(np.column_stack(cols), d["pday"].to_numpy())
    return d, F, [s[0] for s in specs], fixed


def zrating(d, col):
    g = d.groupby("participant_id")[col]
    sd = g.transform("std")
    return (d[col] - g.transform("mean")) / sd.where(sd > 0)


def build_units(d, F, fnames, col):
    """One row per participant x video: mean of the z-scored rating and of each feature (NaN skipped)."""
    df = pd.DataFrame(F, columns=fnames)
    df["pid"] = d["participant_id"].to_numpy()
    df["video"] = d["video"].astype(str).to_numpy()
    df["y"] = zrating(d, col).to_numpy()
    df = df[df["y"].notna()]
    n_trials = df.groupby(["pid", "video"]).size().rename("n_trials")
    units = df.groupby(["pid", "video"]).mean(numeric_only=True).join(n_trials).reset_index()
    return units


def filter_units(pcode, vcode, min_viewers, min_videos):
    """Drop videos with too few viewers and participants with too few videos, repeated until nothing changes."""
    keep = np.ones(len(pcode), bool)
    P, V = pcode.max() + 1, vcode.max() + 1
    while True:
        nv = np.bincount(vcode[keep], minlength=V)
        k2 = keep & (nv[vcode] >= min_viewers)
        npv = np.bincount(pcode[k2], minlength=P)
        k2 &= npv[pcode] >= min_videos
        if k2.sum() == keep.sum():
            return k2
        keep = k2


# ---------------------------------------------------------------- two-way demeaning
def groupers(pcode, vcode, P, V):
    n = len(pcode)
    Gp = sp.csr_matrix((np.ones(n), (np.arange(n), pcode)), shape=(n, P))
    Gv = sp.csr_matrix((np.ones(n), (np.arange(n), vcode)), shape=(n, V))
    cp = np.maximum(np.asarray(Gp.sum(0)).ravel(), 1.0)
    cv = np.maximum(np.asarray(Gv.sum(0)).ravel(), 1.0)
    return Gp, Gp.T.tocsr(), cp, Gv, Gv.T.tocsr(), cv


def demean(M, g, mode):
    Gp, GpT, cp, Gv, GvT, cv = g
    cen_p = lambda R: R - Gp @ ((GpT @ R) / cp[:, None])
    cen_v = lambda R: R - Gv @ ((GvT @ R) / cv[:, None])
    if mode == "participant":
        return cen_p(M)
    if mode == "video":
        return cen_v(M)
    R = M.copy()
    for _ in range(MAX_IT):
        prev = R
        R = cen_v(cen_p(R))
        if np.abs(R - prev).max() < TOL:
            break
    return R


def slope(xt, yt):
    sxx, syy, sxy = float(xt @ xt), float(yt @ yt), float(xt @ yt)
    if sxx < 1e-12 or syy < 1e-12:
        return np.nan, np.nan
    return sxy / sxx, sxy / np.sqrt(sxx * syy)


def estimates(x, y, g):
    M = np.column_stack([x, y])
    out = {}
    for mode, _ in MODES:
        R = demean(M, g, mode)
        out[mode] = slope(R[:, 0], R[:, 1])
    return out


# ---------------------------------------------------------------- one feature: estimates, interval, shuffled null
def run_feature(units, f, min_viewers, min_videos, n_boot, n_shuf, seed, with_null=True):
    sub = units[units[f].notna() & units["y"].notna()].reset_index(drop=True)
    if sub.empty:
        return None
    keep = filter_units(pd.factorize(sub["pid"])[0], pd.factorize(sub["video"])[0], min_viewers, min_videos)
    sub = sub[keep].reset_index(drop=True)
    if len(sub) < 30:
        return None
    pcode, vcode = pd.factorize(sub["pid"])[0], pd.factorize(sub["video"])[0]
    P, V = pcode.max() + 1, vcode.max() + 1
    x, y = sub[f].to_numpy(float), sub["y"].to_numpy(float)
    g = groupers(pcode, vcode, P, V)
    est = estimates(x, y, g)
    info = dict(n_units=len(sub), n_trials=int(sub["n_trials"].sum()), n_participants=int(P), n_videos=int(V))
    if n_boot == 0:
        return info, est, None, None

    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(pcode == p) for p in range(P)]
    boots = np.full((n_boot, len(MODES)), np.nan)
    for b in range(n_boot):
        pick = rng.integers(0, P, P)
        idx = np.concatenate([members[p] for p in pick])
        newp = np.repeat(np.arange(P), [len(members[p]) for p in pick])
        gb = groupers(newp, vcode[idx], P, V)
        e = estimates(x[idx], y[idx], gb)
        boots[b] = [e[m][0] for m, _ in MODES]
    ci = {m: np.nanpercentile(boots[:, i], [2.5, 97.5]) for i, (m, _) in enumerate(MODES)}

    null = None
    if with_null:
        yt = demean(np.column_stack([x, y]), g, "both")[:, 1]
        sort_idx = np.argsort(vcode, kind="stable")
        null = np.empty(n_shuf)
        for s in range(n_shuf):
            order = np.lexsort((rng.random(len(x)), vcode))        # random order inside each video
            xp = np.empty(len(x))
            xp[sort_idx] = x[order]
            xt = demean(xp[:, None], g, "both")[:, 0]
            null[s] = slope(xt, yt)[0]
    return info, est, ci, null


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def verdict(row_both, row_part):
    excl = lambda r: np.isfinite(r["low"]) and (r["low"] > 0 or r["high"] < 0)
    p = row_both["p_holm"] if np.isfinite(row_both["p_holm"]) else row_both["p_null"]
    if excl(row_both) and p < 0.05:
        return "self"
    if excl(row_part):
        return "follows the video, not the person's own deviation"
    if excl(row_both) or p < 0.05:
        return "unclear (interval and shuffle disagree)"
    return "none detectable"


# ---------------------------------------------------------------- checks printed first
def viewer_check(units, f):
    """How much data is left at each viewer limit, for one feature (the first with data)."""
    rows = []
    sub = units[units[f].notna() & units["y"].notna()].reset_index(drop=True)
    pc, vc = pd.factorize(sub["pid"])[0], pd.factorize(sub["video"])[0]
    for k in VIEWER_LIMITS:
        keep = filter_units(pc, vc, k, 2)
        s = sub[keep]
        rows.append(dict(feature=f, min_viewers=k, n_videos=s["video"].nunique(), n_participants=s["pid"].nunique(),
                         n_units=len(s), n_trials=int(s["n_trials"].sum()), share_of_units=len(s) / max(len(sub), 1)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figure
COL = {"participant": "#257de0", "video": "#f47230", "both": "#00b894"}
MARK = {"participant": "o", "video": "s", "both": "D"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def figure(tables, out):
    n = len(tables)
    fig, axs = plt.subplots(1, n, figsize=(5.6 * n, 4.8), squeeze=False)
    for ax, (tname, tab) in zip(axs[0], tables.items()):
        feats = list(dict.fromkeys(tab["feature"]))
        for i, f in enumerate(feats):
            for j, (mode, label) in enumerate(MODES):
                r = tab[(tab["feature"] == f) & (tab["estimator"] == label)]
                if r.empty or not np.isfinite(r["beta"].iloc[0]):
                    continue
                r = r.iloc[0]
                y = i + (j - 1) * 0.24
                if mode == "both" and np.isfinite(r["null_low"]):
                    ax.plot([r["null_low"], r["null_high"]], [y, y], c="0.82", lw=7, solid_capstyle="butt", zorder=1)
                ax.errorbar(r["beta"], y, xerr=[[r["beta"] - r["low"]], [r["high"] - r["beta"]]], fmt=MARK[mode],
                            ms=5, c=COL[mode], mec="white", mew=0.8, lw=1.4, capsize=0, zorder=3,
                            label=label if i == 0 else None)
        ax.axvline(0, c=INK2, lw=0.8)
        ax.set_yticks(range(len(feats)))
        ax.set_yticklabels([f.replace("_", " ") for f in feats], fontsize=8, color=INK)
        ax.invert_yaxis()
        ax.grid(axis="x", c=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
        ax.set_title(f"B5, {tname}", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("slope of rating on feature, SD units (95% interval over participants)", fontsize=8, color=INK2)
        ax.tick_params(colors=INK2, labelsize=8)
    axs[0][0].legend(loc="lower right", fontsize=7, frameon=False)
    fig.text(0.01, 0.005, "grey band = 95% of slopes after shuffling the feature among participants of the same video "
             "(double-centred only)", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "b5_coefficients.png", dpi=200)
    fig.savefig(out / "b5_coefficients.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- synthetic data in the team's format
def make_demo(folder, n_part=60, n_trials=45, seed=1, slope_sd=0.0, n_videos=30):
    """Planted structure (late window):
       signal 0 follows the person's own deviation from the crowd (a true 'self' signal; its gain varies by person with SD slope_sd),
       signal 1 follows the video's level only, signal 2 follows the person's rating style only, signal 3 follows nothing.
       The early window has no effect."""
    rng = np.random.default_rng(seed)
    names = step_a.MAIN
    T = step_a.T
    late = (T >= 3) & (T <= 10)
    videos = rng.normal(0, 1.2, n_videos)
    folder = Path(folder)
    (folder / "feature_table").mkdir(parents=True, exist_ok=True)
    labels, split = [], []
    for p in range(n_part):
        pid, frames = f"P{p:03d}", []
        style = rng.normal(0, 1.0)
        gain0 = max(rng.normal(0.8, slope_sd), 0.0) if slope_sd > 0 else 0.8
        for day in (1, 2):
            n = n_trials
            vid = rng.integers(0, n_videos, n)
            dev = rng.normal(0, 1, n)
            rating = np.clip(np.round(5 + videos[vid] + style + 0.7 * dev), 1, 9)
            curves = rng.normal(0, 0.6, (n, len(T), len(names))) + rng.normal(0, 1, len(names))
            curves[:, late, 0] += gain0 * dev[:, None] * 0.3
            curves[:, late, 1] += 0.4 * videos[vid][:, None]
            curves[:, late, 2] += 0.4 * style
            df = pd.DataFrame(dict(
                participant_id=pid, start_marker=day * 1000 + np.arange(n), video=[f"v{v}" for v in vid],
                cohort=1 + p % 5, day=day, recording_day=day, has_recording=True, in_file=True, not_1khz=False,
                onset_s=30.0 + 25.0 * np.arange(n), gsr_range_us=0.0 if p < 3 else rng.uniform(0.05, 0.3, n)))
            cols = {f"{nm}@{T[ti] - 0.125:+.2f}": curves[:, ti, ci] for ci, nm in enumerate(names) for ti in range(len(T))}
            frames.append(pd.concat([df, pd.DataFrame(cols)], axis=1))
            for k in range(n):
                labels.append(dict(participant_id=pid, start_marker=day * 1000 + k, video=f"v{vid[k]}",
                                   rating_arousal=int(rating[k]), rating_valence=int(rng.integers(1, 10)),
                                   final_emotion_label="neutral"))
        pd.concat(frames, ignore_index=True).to_csv(folder / "feature_table" / f"{pid}.csv.gz", index=False)
        split.append(dict(participant_id=pid, cohort=1 + p % 5, group="discovery"))
    pd.DataFrame(labels).to_csv(folder / "labels_train.csv", index=False)
    pd.DataFrame(split).to_csv(folder / "participants.csv", index=False)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features/feature_table")
    ap.add_argument("--labels", default="data/labels_train.csv")
    ap.add_argument("--split", default="split_files/participants.csv")
    ap.add_argument("--out", default="results/stepB5")
    ap.add_argument("--min-viewers", type=int, default=5, help="a video needs at least this many participants")
    ap.add_argument("--min-videos", type=int, default=5, help="a participant needs at least this many videos after that")
    ap.add_argument("--windows-json", default=None, help="A3 windows (results/stepA/a3_windows_rating_arousal.json): adds one extra feature per signal")
    ap.add_argument("--flat-gsr-us", type=float, default=0.01, help="skin features missing for participants whose median GSR range is at or below this; 0 = off")
    ap.add_argument("--exclude-sessions", default=None, help="CSV of GSR-failed sessions (participant_id, recording_day), e.g. split_files/gsr_excluded_sessions.csv")
    ap.add_argument("--exclude-scope", choices=["skin", "all"], default="skin", help="skin: only skin curves of those sessions become missing; all: drop all their trials")
    ap.add_argument("--demo", action="store_true", help="run on synthetic data in the same format")
    ap.add_argument("--fast", action="store_true", help="few resamples and shuffles (for testing only)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.demo:
        demo = out / "demo_data"
        make_demo(demo)
        args.features, args.labels, args.split = demo / "feature_table", demo / "labels_train.csv", demo / "participants.csv"
    n_boot, n_shuf = (100, 100) if args.fast else (2000, 1000)

    X, meta, names = step_a.load(args.features, args.labels, args.split, args.exclude_sessions, args.exclude_scope)
    flat_ids = step_a5.flat_gsr_participants(args.features, args.flat_gsr_us) if args.flat_gsr_us > 0 else set()
    d, F, fnames, fixed = features(X, meta, names, flat_ids, args.windows_json)
    print("features:", fnames)
    pd.set_option("display.width", 220)

    tables, summary = {}, {}
    for col, tname in TARGETS:
        print(f"\n========== B5: {tname} ==========")
        units = build_units(d, F, fnames, col)
        print(f"{len(units)} participant x video units from {units['pid'].nunique()} participants and {units['video'].nunique()} videos")
        chk = pd.concat([viewer_check(units, f) for f in fnames[:1]], ignore_index=True)
        print("\nHow much data is left at each viewer limit (first feature):")
        print(chk.drop(columns="feature").round(3).to_string(index=False))
        chk.to_csv(out / f"b5_viewer_check_{tname}.csv", index=False)

        rows, sens = [], []
        for f in fnames:
            res = run_feature(units, f, args.min_viewers, args.min_videos, n_boot, n_shuf, SEED)
            if res is None:
                print(f"  {f}: too little data at {args.min_viewers} viewers")
                continue
            info, est, ci, null = res
            nlo, nhi = np.percentile(null, [2.5, 97.5])
            p_null = (1 + np.sum(np.abs(null) >= abs(est["both"][0]))) / (1 + len(null))
            for mode, label in MODES:
                rows.append(dict(feature=f, fixed_window=f in fixed, estimator=label, beta=est[mode][0], r=est[mode][1],
                                 low=ci[mode][0], high=ci[mode][1],
                                 null_low=nlo if mode == "both" else np.nan, null_high=nhi if mode == "both" else np.nan,
                                 p_null=p_null if mode == "both" else np.nan, **info))
            for k in (3, 5, 10, 20):
                r2 = run_feature(units, f, k, args.min_videos, 0, 0, SEED, with_null=False)
                if r2 is not None:
                    sens.append(dict(feature=f, min_viewers=k, beta_double=r2[1]["both"][0], beta_participant=r2[1]["participant"][0],
                                     beta_video=r2[1]["video"][0], **r2[0]))
        tab = pd.DataFrame(rows)
        both = tab[tab["estimator"] == "double-centred"]
        fx = both["fixed_window"].to_numpy()
        tab["p_holm"] = np.nan
        ph = np.full(len(both), np.nan)
        ph[fx] = holm(both.loc[both.index[fx], "p_null"].to_numpy())
        tab.loc[both.index, "p_holm"] = ph
        v = {}
        for f in tab["feature"].unique():
            rb = tab[(tab["feature"] == f) & (tab["estimator"] == "double-centred")].iloc[0]
            rp = tab[(tab["feature"] == f) & (tab["estimator"] == "participant-centred")].iloc[0]
            v[f] = verdict(rb, rp)
        tab["verdict"] = tab["feature"].map(v)
        tag = tname
        tab.to_csv(out / f"b5_coefficients_{tag}.csv", index=False)
        pd.DataFrame(sens).to_csv(out / f"b5_sensitivity_{tag}.csv", index=False)
        tables[tname] = tab
        summary[tname] = {f: dict(verdict=v[f]) for f in v}

        show = tab.pivot(index="feature", columns="estimator", values="beta").reindex(list(v))
        lows = tab.pivot(index="feature", columns="estimator", values="low").reindex(list(v))
        highs = tab.pivot(index="feature", columns="estimator", values="high").reindex(list(v))
        print(f"\nSlopes (rating SD per feature SD), min viewers = {args.min_viewers}:")
        for f in v:
            b = tab[(tab["feature"] == f) & (tab["estimator"] == "double-centred")].iloc[0]
            line = f"  {f:34s}"
            for _, label in MODES:
                print_ = f"{show.loc[f, label]:+.3f} [{lows.loc[f, label]:+.3f}, {highs.loc[f, label]:+.3f}]"
                line += f" {label[:11]:11s} {print_:26s}"
            print(line)
            holm_txt = "" if np.isnan(b["p_holm"]) else f", Holm {b['p_holm']:.3f}"
            print(f"  {'':34s} shuffled band [{b['null_low']:+.3f}, {b['null_high']:+.3f}], p = {b['p_null']:.3f}{holm_txt}"
                  f" -> {v[f]}  (units {int(b['n_units'])}, participants {int(b['n_participants'])}, videos {int(b['n_videos'])})")
    json.dump(summary, open(out / "b5_summary.json", "w"), indent=1)
    figure(tables, out)
    print(f"\nFiles in {out}")


if __name__ == "__main__":
    main()
