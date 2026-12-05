"""
B9: Do people differ in how their body relates to their ratings?  (version 2, with drift checks)

Question: is the slope between a signal and the rating the same for everyone, or does it vary from person to person? If
slopes do not differ, a person-specific correction cannot help (B6); if they differ and are stable, personalising has
something to learn.

Slope of person i = correlation r_i between the feature and the rating over the person's trials (rating z-scored per
participant, feature z-scored per participant-day, same 8 window features as B5). A person needs at least --min-trials trials
(default 30); both days are pooled for the first two analyses.

WHY VERSION 2. In version 1 the shuffle null broke any slow drift over a session, and odd and even trials (interleaved) share
the same drift, so "slopes differ and are stable" could come from drift alone (ratings and signal levels drifting with a
different sign and size in each person). Version 2 runs every analysis twice and adds two drift-proof checks:
  raw        the features and ratings as they are (version 1).
  detrended  a polynomial of trial position (degree --degree, default 2) is removed inside each participant-day from the
             feature and from the rating (position = order of onsets; the video effect is not touched).
  deviation  the detrended series with the VIDEO'S EFFECT removed as well: from each trial's feature and rating the mean of the
             other participants on the same video is subtracted (leave-one-participant-out crowd, at least 3 other trials).
             What is left is the person's own deviation from the crowd. Why: a signal that follows the video can show
             "slopes differ between people" only because people differ in how closely their ratings follow the crowd,
             which is not physiology (seen in the synthetic test). If the slopes still differ after the video is removed,
             the difference is about the person's own reaction.
and every analysis uses two nulls:
  shuffle    ratings shuffled within each person (version 1; breaks everything, including drift).
  circular   ratings shifted circularly within each participant-day by a random amount (keeps the slow structure of the
             ratings, breaks the alignment with the trial's own signal). Stricter; this is the one the rule uses.

Analyses (per feature):
 1. Heterogeneity. Statistic: weighted variance of Fisher-z of r_i (weights n - 3). p = share of null draws with at least the
    observed value (+1 in both). tau = sqrt(max(observed - mean null variance, 0)) = SD of the TRUE slopes between people
    (r units, about), interval by resampling participants. "detectable_tau" = the spread that would just reach the 95th
    percentile of the circular null: smaller spreads cannot be seen, a rough guide.
 2. Stability within a day-mix: slope on odd trials against slope on even trials (time order, alternating), correlation across
    people of the Fisher-z values, Spearman-Brown also given; interval by resampling participants; chance band and p from the
    same null (with the circular null the band moves up if drift is shared by odd and even trials, which is the point).
 3. Stability across days: each person's slope on their first against their second recorded day (each with at least
    --min-day-trials trials, default 25), correlation across people, interval by resampling participants, chance band from the
    circular null applied to each day separately. Drift of one session does not carry over to the next day, so this is the
    cleanest check, but only people with two days count (about 30), so the interval is wide.

READING RULE, written before any result of version 2. Primary analysis = detrended + circular null:
  - "yes": heterogeneity p < 0.05 AND odd-even reliability interval above 0 AND its circular-null p < 0.05.
  - "no": heterogeneity p >= 0.05 AND the upper end of the odd-even reliability interval below 0.30.
  - "cannot tell": everything else.
  - Across-day reliability is reported next to every sentence and is not part of the rule: an interval above 0 makes a "yes"
    much stronger ("stable across days"); a wide interval including 0 is not evidence against, given about 30 people.
  - If a feature is "yes" in raw/shuffle but not in detrended/circular, the sentence says the apparent differences were drift.
  - If it is "yes" in the detrended analysis but not in the deviation analysis, the sentence says the differences concern how
    closely a person's ratings follow the crowd, not the person's own physiological reaction. Only a "yes" that survives in the
    deviation analysis is read as "people differ in their own body-rating relation".
  Exploratory (B9 is not one of the 7 main tests). Eight features per target: one p below 0.05 on its own is not a finding.

Run from the repository root:
    python step_b9.py --exclude-sessions split_files/gsr_excluded_sessions.csv
Quick pipeline test:
    python step_b9.py --demo --fast                          (people differ in their slope: expect a "yes" for EEG alpha late, also across days)
    python step_b9.py --demo --demo-slope-sd 0 --demo-drift-sd 1 --fast   (only drift: expect "yes" in raw, not in detrended)
Note on the synthetic test: the signals that follow the video can still give "yes" in the detrended analysis (people differ in how
closely their ratings follow the crowd); the deviation analysis is what separates that from the person's own reaction.
"""

import argparse
import json
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import step_a
import step_a5
import step_b5

SEED = 0
MIN_TRIALS = 30
MIN_DAY_TRIALS = 25
MIN_HALF = 10
MIN_DAY_PEOPLE = 8
BOOT_NULL = 300                  # null draws used inside each bootstrap draw
RELIABILITY_NO = 0.30
NULLS = ("shuf", "circ")
TARGETS = [("rating_arousal", "arousal"), ("rating_valence", "valence")]
VARIANTS = ("raw", "detrended", "deviation")


# ---------------------------------------------------------------- small statistics
def rowcorr(A, b):
    """Correlation of each row of A with the vector b (NaN where one of them is constant)."""
    Ac = A - A.mean(1, keepdims=True)
    bc = b - b.mean()
    den = np.sqrt((Ac ** 2).sum(1) * (bc @ bc))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (Ac @ bc) / den, np.nan)


def fisher(r):
    return np.arctanh(np.clip(r, -0.999, 0.999))


def wvar(Z, w):
    m = (Z * w).sum(-1, keepdims=True) / w.sum()
    return (((Z - m) ** 2) * w).sum(-1) / w.sum()


def colcorr(A, B):
    """Correlation across people (columns) between A[s] and B[s], for every null draw s (row)."""
    Ac, Bc = A - A.mean(1, keepdims=True), B - B.mean(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (Ac * Bc).sum(1) / np.sqrt((Ac ** 2).sum(1) * (Bc ** 2).sum(1))


def pearson(a, b):
    if len(a) < 5 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def corr_or_nan(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 3 and np.std(a) > 0 and np.std(b) > 0 else np.nan


# ---------------------------------------------------------------- detrending and nulls
def detrend(v, groups, degree):
    """Remove a polynomial of trial position inside each participant-day. groups = [(indices in time order, position in [-1, 1])]."""
    out = v.copy()
    for idx, t in groups:
        ok = np.isfinite(v[idx])
        if ok.sum() < degree + 5:
            continue
        out[idx] = v[idx] - np.polyval(np.polyfit(t[ok], v[idx][ok], degree), t)
    return out


def circular_draws(yi, dk, n_shuf, rng):
    """Ratings shifted circularly inside each day by a random amount (a different shift per draw and per day)."""
    out = np.empty((n_shuf, len(yi)))
    for day in np.unique(dk):
        m = np.flatnonzero(dk == day)
        L = len(m)
        if L < 8:                                                        # too short for a meaningful shift: plain shuffle
            out[:, m] = yi[m][np.argsort(rng.random((n_shuf, L)), axis=1)]
            continue
        shifts = rng.integers(2, L - 1, n_shuf)
        out[:, m] = yi[m][(np.arange(L)[None, :] + shifts[:, None]) % L]
    return out


def video_remove(v, pid, video, min_other=3):
    """Subtract from each trial's value the mean of the OTHER participants' trials on the same video (leave-one-participant-out
    crowd). Trials whose video has fewer than min_other other trials become missing."""
    df = pd.DataFrame({"pid": pid, "video": video, "v": v})
    ok = df["v"].notna()
    df["s"] = df["v"].where(ok, 0.0)
    df["c"] = ok.astype(float)
    tot = df.groupby("video")[["s", "c"]].transform("sum")
    own = df.groupby(["pid", "video"])[["s", "c"]].transform("sum")
    n_other = tot["c"] - own["c"]
    crowd = (tot["s"] - own["s"]) / n_other.where(n_other >= min_other)
    return (df["v"] - crowd).to_numpy()


# ---------------------------------------------------------------- one feature, one variant
def per_person(x, y, order_groups, day, n_shuf, min_trials, min_day, rng):
    """Observed slopes (all trials, odd, even, first day, second day) and their null draws, for people with enough trials."""
    keys = ["pid", "n", "r", "r_odd", "r_even", "n_odd", "n_even", "r_da", "r_db"]
    cols = {k: [] for k in keys}
    for k in NULLS:
        cols[f"null_{k}"], cols[f"nullodd_{k}"], cols[f"nulleven_{k}"] = [], [], []
    cols["nullda"], cols["nulldb"] = [], []
    for p, idx in order_groups.items():
        xi, yi, dk = x[idx], y[idx], day[idx]
        ok = np.isfinite(xi) & np.isfinite(yi)
        xi, yi, dk = xi[ok], yi[ok], dk[ok]
        n = len(yi)
        if n < min_trials or xi.std() == 0 or yi.std() == 0:
            continue
        draws = {"shuf": yi[np.argsort(rng.random((n_shuf, n)), axis=1)], "circ": circular_draws(yi, dk, n_shuf, rng)}
        odd = np.arange(n) % 2 == 0
        cols["pid"].append(p)
        cols["n"].append(n)
        cols["r"].append(float(np.corrcoef(xi, yi)[0, 1]))
        for k in NULLS:
            cols[f"null_{k}"].append(rowcorr(draws[k], xi))
        for name, m in (("odd", odd), ("even", ~odd)):
            cols[f"n_{name}"].append(int(m.sum()))
            cols[f"r_{name}"].append(corr_or_nan(xi[m], yi[m]))
            for k in NULLS:
                cols[f"null{name}_{k}"].append(rowcorr(draws[k][:, m], xi[m]))
        days = [dv for dv in np.unique(dk) if (dk == dv).sum() >= min_day]
        if len(days) >= 2:
            ma, mb = dk == days[0], dk == days[1]
            cols["r_da"].append(corr_or_nan(xi[ma], yi[ma]))
            cols["r_db"].append(corr_or_nan(xi[mb], yi[mb]))
            cols["nullda"].append(rowcorr(draws["circ"][:, ma], xi[ma]))
            cols["nulldb"].append(rowcorr(draws["circ"][:, mb], xi[mb]))
        else:
            cols["r_da"].append(np.nan)
            cols["r_db"].append(np.nan)
            cols["nullda"].append(np.full(n_shuf, np.nan))
            cols["nulldb"].append(np.full(n_shuf, np.nan))
    if not cols["pid"]:
        return None
    res = {}
    for k, v in cols.items():
        if k == "pid":
            res[k] = v
        elif k.startswith("null"):
            M = np.column_stack(v)
            res[k] = M if k in ("nullda", "nulldb") else np.nan_to_num(M, nan=0.0)
        else:
            res[k] = np.asarray(v, float)
    return res


def p_upper(null, obs):
    null = null[np.isfinite(null)]
    return float((1 + np.sum(null >= obs)) / (1 + len(null))) if np.isfinite(obs) and len(null) else np.nan


def band(null):
    null = null[np.isfinite(null)]
    return (float(np.percentile(null, 2.5)), float(np.percentile(null, 97.5))) if len(null) else (np.nan, np.nan)


def analyse(res, n_boot, seed):
    rng = np.random.default_rng(seed)
    r, n = res["r"], res["n"]
    z, w = fisher(r), res["n"] - 3.0
    P = len(r)
    S_obs = float(wvar(z, w))
    zn = {k: fisher(res[f"null_{k}"]) for k in NULLS}
    S_null = {k: wvar(zn[k], w) for k in NULLS}

    zo, ze = fisher(res["r_odd"]), fisher(res["r_even"])
    ok = np.isfinite(zo) & np.isfinite(ze) & (res["n_odd"] >= MIN_HALF) & (res["n_even"] >= MIN_HALF)
    rel = pearson(zo[ok], ze[ok])
    rel_null = {k: colcorr(fisher(res[f"nullodd_{k}"][:, ok]), fisher(res[f"nulleven_{k}"][:, ok])) for k in NULLS}

    zda, zdb = fisher(res["r_da"]), fisher(res["r_db"])
    okd = np.isfinite(zda) & np.isfinite(zdb)
    rel_day = pearson(zda[okd], zdb[okd]) if okd.sum() >= MIN_DAY_PEOPLE else np.nan
    day_null = colcorr(fisher(res["nullda"][:, okd]), fisher(res["nulldb"][:, okd])) if okd.sum() >= MIN_DAY_PEOPLE else np.full(2, np.nan)

    taus, rels, rels_day, means = np.empty(n_boot), np.empty(n_boot), np.full(n_boot, np.nan), np.empty(n_boot)
    sub = zn["circ"][:BOOT_NULL]
    for b in range(n_boot):
        idx = rng.integers(0, P, P)
        taus[b] = np.sqrt(max(float(wvar(z[idx], w[idx])) - wvar(sub[:, idx], w[idx]).mean(), 0.0))
        means[b] = (z[idx] * w[idx]).sum() / w[idx].sum()
        okb = ok[idx]
        rels[b] = pearson(zo[idx][okb], ze[idx][okb])
        okdb = okd[idx]
        if okdb.sum() >= MIN_DAY_PEOPLE:
            rels_day[b] = pearson(zda[idx][okdb], zdb[idx][okdb])
    zbar = float((z * w).sum() / w.sum())
    row = dict(n_participants=P, mean_trials=float(n.mean()), mean_r=float(np.tanh(zbar)),
               mean_r_low=float(np.tanh(np.percentile(means, 2.5))), mean_r_high=float(np.tanh(np.percentile(means, 97.5))),
               sd_r_observed=float(np.sqrt(S_obs)))
    lo, hi = band(np.sqrt(S_null["circ"]))
    row.update(sd_r_null_circ=float(np.sqrt(S_null["circ"].mean())), sd_r_null_low=lo, sd_r_null_high=hi,
               sd_r_null_shuf=float(np.sqrt(S_null["shuf"].mean())),
               p_het_shuf=p_upper(S_null["shuf"], S_obs), p_het_circ=p_upper(S_null["circ"], S_obs),
               tau=float(np.sqrt(max(S_obs - S_null["circ"].mean(), 0.0))),
               tau_low=float(np.percentile(taus, 2.5)), tau_high=float(np.percentile(taus, 97.5)),
               detectable_tau=float(np.sqrt(max(np.percentile(S_null["circ"], 95) - S_null["circ"].mean(), 0.0))),
               n_odd_even=int(ok.sum()), rel=rel, rel_low=float(np.nanpercentile(rels, 2.5)), rel_high=float(np.nanpercentile(rels, 97.5)),
               rel_sb=float(2 * rel / (1 + rel)) if np.isfinite(rel) and rel > -1 else np.nan)
    lo, hi = band(rel_null["circ"])
    row.update(rel_null_circ_low=lo, rel_null_circ_high=hi, p_rel_shuf=p_upper(rel_null["shuf"], rel), p_rel_circ=p_upper(rel_null["circ"], rel))
    lo, hi = band(day_null)
    row.update(n_day_people=int(okd.sum()), rel_day=rel_day,
               rel_day_low=float(np.nanpercentile(rels_day, 2.5)) if np.isfinite(rels_day).any() else np.nan,
               rel_day_high=float(np.nanpercentile(rels_day, 97.5)) if np.isfinite(rels_day).any() else np.nan,
               rel_day_null_low=lo, rel_day_null_high=hi, p_rel_day=p_upper(day_null, rel_day))
    return row


def verdict(row):
    if row["p_het_circ"] < 0.05 and row["rel_low"] > 0 and row["p_rel_circ"] < 0.05:
        return "yes"
    if row["p_het_circ"] >= 0.05 and row["rel_high"] < RELIABILITY_NO:
        return "no"
    return "cannot tell"


def day_text(r):
    return (f"day 1 vs day 2 {r['rel_day']:.2f} [{r['rel_day_low']:.2f}, {r['rel_day_high']:.2f}] (n = {r['n_day_people']})"
            if np.isfinite(r["rel_day"]) else f"day 1 vs day 2 not computed (only {r['n_day_people']} people with two days)")


def sentence(f, prim, raw, dev):
    v, vr, vd = prim["verdict"], raw["verdict"], dev["verdict"]
    s = (f"{f}: slopes differ between people: {v} (detrended, circular-shift null). SD of the true slopes {prim['tau']:.2f} "
         f"[{prim['tau_low']:.2f}, {prim['tau_high']:.2f}] (observed SD of r {prim['sd_r_observed']:.2f}, null {prim['sd_r_null_circ']:.2f}, "
         f"p = {prim['p_het_circ']:.3f}); odd-even reliability {prim['rel']:.2f} [{prim['rel_low']:.2f}, {prim['rel_high']:.2f}] "
         f"(null band [{prim['rel_null_circ_low']:.2f}, {prim['rel_null_circ_high']:.2f}]); {day_text(prim)}; "
         f"a spread below {prim['detectable_tau']:.2f} could not be seen with {prim['n_participants']} people of {prim['mean_trials']:.0f} trials.")
    if vr != v:
        s += f" Without detrending (shuffle null) the verdict was '{vr}'" + (": the apparent differences were drift." if vr == "yes" else ".")
    s += (f" With the video's effect removed as well (own deviation from the crowd): {vd}, SD of the true slopes {dev['tau']:.2f} "
          f"[{dev['tau_low']:.2f}, {dev['tau_high']:.2f}], odd-even {dev['rel']:.2f} [{dev['rel_low']:.2f}, {dev['rel_high']:.2f}], {day_text(dev)}.")
    if v == "yes" and vd != "yes":
        s += " The differences concern how closely a person's ratings follow the crowd, not the person's own reaction."
    if v == "yes" and vd == "yes":
        s += " The differences survive removing the video: people differ in their own body-rating relation."
    return s


# ---------------------------------------------------------------- figure
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


GREEN = "#00b894"


def figure(tables, out):
    n = len(tables)
    fig, axs = plt.subplots(n, 3, figsize=(15, 3.8 * n), squeeze=False)
    for i, (tname, tab) in enumerate(tables.items()):
        get = lambda v: tab[tab["variant"] == v].reset_index(drop=True)
        raw, prim, dev = get("raw"), get("detrended"), get("deviation")
        feats = list(prim["feature"])
        y = np.arange(len(feats))
        ax = axs[i][0]
        ax.hlines(y, prim["sd_r_null_low"], prim["sd_r_null_high"], color="0.82", lw=7)
        ax.plot(raw["sd_r_observed"], y - 0.2, "D", c=ORANGE, ms=5, mec="white", mew=0.8, zorder=3, label="raw")
        ax.plot(prim["sd_r_observed"], y, "o", c=BLUE, ms=6, mec="white", mew=0.8, zorder=4, label="detrended (rule)")
        ax.plot(dev["sd_r_observed"], y + 0.2, "s", c=GREEN, ms=5, mec="white", mew=0.8, zorder=3, label="video removed too")
        ax.set_title(f"B9 {tname}: spread of slopes", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("SD of person-wise r (grey = circular null, detrended)", fontsize=7, color=INK2)
        if i == 0:
            ax.legend(loc="lower right", fontsize=7, frameon=False)
        for col_i, (key, null_lo, null_hi, title, xl) in enumerate([
                ("rel", "rel_null_circ_low", "rel_null_circ_high", "odd vs even trials", "correlation across people (grey = circular null; dotted = 0.30)"),
                ("rel_day", "rel_day_null_low", "rel_day_null_high", "day 1 vs day 2", "correlation across people (grey = circular null)")], start=1):
            ax = axs[i][col_i]
            ok = np.isfinite(prim[key]).to_numpy()
            ax.hlines(y[ok], prim[null_lo][ok], prim[null_hi][ok], color="0.82", lw=7)
            for tt, off, colr, mk in ((prim, -0.12, BLUE, "o"), (dev, 0.12, GREEN, "s")):
                okk = np.isfinite(tt[key]).to_numpy()
                ax.errorbar(tt[key][okk], y[okk] + off, xerr=[(tt[key] - tt[key + "_low"])[okk], (tt[key + "_high"] - tt[key])[okk]],
                            fmt=mk, c=colr, ms=5, mec="white", mew=0.8, lw=1.4, capsize=0, zorder=3)
            ax.axvline(0, c=INK2, lw=0.8)
            if key == "rel":
                ax.axvline(RELIABILITY_NO, c=INK2, lw=0.8, ls=":")
            ax.set_title(f"B9 {tname}: {title}", fontsize=9, color=INK, loc="left")
            ax.set_xlabel(xl, fontsize=7, color=INK2)
        for ax in axs[i]:
            ax.set_yticks(y)
            ax.set_yticklabels([f.replace("_", " ") for f in feats], fontsize=8, color=INK)
            ax.invert_yaxis()
            ax.grid(axis="x", c=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
            ax.tick_params(colors=INK2, labelsize=8)
    fig.tight_layout()
    fig.savefig(out / "b9_slopes.png", dpi=200)
    fig.savefig(out / "b9_slopes.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features/feature_table")
    ap.add_argument("--labels", default="data/labels_train.csv")
    ap.add_argument("--split", default="split_files/participants.csv")
    ap.add_argument("--out", default="results/stepB9")
    ap.add_argument("--min-trials", type=int, default=MIN_TRIALS, help="trials a participant needs (both days pooled)")
    ap.add_argument("--min-day-trials", type=int, default=MIN_DAY_TRIALS, help="trials a day needs for the day 1 vs day 2 comparison")
    ap.add_argument("--degree", type=int, default=2, help="degree of the polynomial of trial position removed in the detrended analysis")
    ap.add_argument("--windows-json", default=None, help="A3 windows (results/stepA/a3_windows_rating_arousal.json): adds one extra feature per signal")
    ap.add_argument("--flat-gsr-us", type=float, default=0.01, help="skin features missing for participants whose median GSR range is at or below this; 0 = off")
    ap.add_argument("--exclude-sessions", default=None, help="CSV of GSR-failed sessions (participant_id, recording_day), e.g. split_files/gsr_excluded_sessions.csv")
    ap.add_argument("--exclude-scope", choices=["skin", "all"], default="skin", help="skin: only skin curves of those sessions become missing; all: drop all their trials")
    ap.add_argument("--demo", action="store_true", help="run on synthetic data in the same format")
    ap.add_argument("--demo-slope-sd", type=float, default=0.5, help="demo only: SD of the person-to-person gain of the planted EEG relation")
    ap.add_argument("--demo-drift-sd", type=float, default=0.0, help="demo only: SD of a planted session drift in rating and EEG (random sign per person and day)")
    ap.add_argument("--fast", action="store_true", help="few resamples and shuffles (for testing only)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.demo:
        demo = out / "demo_data"
        step_b5.make_demo(demo, n_part=60, n_trials=45, slope_sd=args.demo_slope_sd, drift_sd=args.demo_drift_sd)
        args.features, args.labels, args.split = demo / "feature_table", demo / "labels_train.csv", demo / "participants.csv"
    n_boot, n_shuf = (100, 100) if args.fast else (2000, 1000)

    X, meta, names = step_a.load(args.features, args.labels, args.split, args.exclude_sessions, args.exclude_scope)
    flat_ids = step_a5.flat_gsr_participants(args.features, args.flat_gsr_us) if args.flat_gsr_us > 0 else set()
    d, F, fnames, fixed = step_b5.features(X, meta, names, flat_ids, args.windows_json)
    print("features:", fnames)

    day = pd.to_numeric(d["recording_day"], errors="coerce").fillna(0).to_numpy()
    ordered = d.assign(_day=day).sort_values(["participant_id", "_day", "onset_s"], kind="stable")
    order_groups = {p: g.index.to_numpy() for p, g in ordered.groupby("participant_id", sort=True)}
    pday_groups = []
    for _, g in ordered.groupby(["participant_id", "_day"], sort=True):
        idx = g.index.to_numpy()
        pday_groups.append((idx, np.linspace(-1, 1, len(idx))))
    F_det = np.column_stack([detrend(F[:, j], pday_groups, args.degree) for j in range(F.shape[1])])
    pid_arr, vid_arr = d["participant_id"].to_numpy(), d["video"].astype(str).to_numpy()
    F_dev = np.column_stack([video_remove(F_det[:, j], pid_arr, vid_arr) for j in range(F_det.shape[1])])

    tables, summary, long_rows = {}, {}, []
    for col, tname in TARGETS:
        print(f"\n========== B9: {tname} ==========")
        y_raw = step_b5.zrating(d, col).to_numpy()
        y_det = detrend(y_raw, pday_groups, args.degree)
        y_dev = video_remove(y_det, pid_arr, vid_arr)
        rows = []
        for j, f in enumerate(fnames):
            for vname, xx, yy in (("raw", F[:, j], y_raw), ("detrended", F_det[:, j], y_det), ("deviation", F_dev[:, j], y_dev)):
                rng = np.random.default_rng(SEED + j)
                res = per_person(xx, yy, order_groups, day, n_shuf, args.min_trials, args.min_day_trials, rng)
                if res is None:
                    print(f"  {f} ({vname}): no participant with {args.min_trials} usable trials")
                    continue
                row = analyse(res, n_boot, SEED + j)
                row.update(feature=f, variant=vname, fixed_window=f in fixed)
                row["verdict"] = verdict(row)
                rows.append(row)
                for k, p in enumerate(res["pid"]):
                    long_rows.append(dict(target=tname, variant=vname, feature=f, participant_id=p, n_trials=int(res["n"][k]),
                                          r=res["r"][k], r_odd=res["r_odd"][k], r_even=res["r_even"][k],
                                          r_day_first=res["r_da"][k], r_day_second=res["r_db"][k]))
        tab = pd.DataFrame(rows)
        lead = ["feature", "variant", "fixed_window", "verdict"]
        tab = tab[lead + [c for c in tab.columns if c not in lead]]
        tab.to_csv(out / f"b9_summary_{tname}.csv", index=False)
        tables[tname] = tab
        sentences = {}
        for f in fnames:
            prim = tab[(tab["feature"] == f) & (tab["variant"] == "detrended")]
            raw = tab[(tab["feature"] == f) & (tab["variant"] == "raw")]
            dev = tab[(tab["feature"] == f) & (tab["variant"] == "deviation")]
            if len(prim) and len(raw) and len(dev):
                sentences[f] = sentence(f, prim.iloc[0], raw.iloc[0], dev.iloc[0])
                print("  " + sentences[f])
        summary[tname] = sentences
    pd.DataFrame(long_rows).to_csv(out / "b9_participant_slopes.csv", index=False)
    json.dump(summary, open(out / "b9_summary.json", "w"), indent=1)
    figure(tables, out)
    print(f"\nFiles in {out}")


if __name__ == "__main__":
    main()
