"""
A5: Is a person's response a stable trait?

For each participant and each signal, two numbers are taken from the mean response curve (baseline-corrected,
z-scored per participant-day, as in A1):
  size    how large the response is compared with the group's mean response: the slope of the participant's mean
          curve on the group mean curve over 0-10.25 s (1 = the typical response, 0 = none, negative = reversed)
  timing  the time at which the curve reaches half of its peak (the robust latency of A2)

Reliability = correlation across participants between two independent halves of the same person's trials:
  same day   odd against even trials (trials ordered by onset within each recording day)
  across days  day 1 against day 2, for participants with two days
Intervals come from resampling participants. For odd against even, the Spearman-Brown value (what the full set of
trials would give) is reported next to the raw value.

READING RULE, written before any result. It is applied to the raw correlation between halves (no correction):
  below 0.4   not a trait at this trial count
  above 0.7   usable for personalisation in step B
  in between  partly stable, not usable on its own
If the interval of a reliability crosses 0.4 or 0.7 this is flagged and the label is uncertain.
If same-day reliability is below 0.4, the across-day number is not interpreted.
Lag and size: a weak response tends to look like a late one, so for each signal we report (a) the Spearman
correlation between timing and |size| across participants, and (b) the odd-even reliability of timing after the
part explained by |size| is removed in each half. If (b) is much lower than the raw timing reliability, stable
timing may only reflect stable size.

GSR: participants whose median trial has a GSR range at or below --flat-gsr-us (default 0.01 µS) are treated as
having a flat sensor. skin_fast is reported twice: for everyone ("skin_fast") and without them ("skin_fast_noflat").
Exploratory: A5 is not a main test.

Run from the repository root:
    python step_a5.py
Quick pipeline test (few resamples):
    python step_a5.py --fast
Test on synthetic data:
    python step_a5.py --demo --fast
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import step_a

SEED = 0
MIN_TRIALS = 10                  # trials with data needed in each half
MIN_PARTICIPANTS = 10            # participants needed to report a reliability
LOW, HIGH = 0.4, 0.7
COMPARISONS = [("same day, odd vs even", "odd", "even"), ("across days, day 1 vs day 2", "day1", "day2")]
SUBSETS = ["all", "odd", "even", "day1", "day2"]


# ---------------------------------------------------------------- participant values
def flat_gsr_participants(features_dir, threshold):
    files = sorted(Path(features_dir).glob("P*.csv.gz"))
    keep = lambda c: c in ("participant_id", "gsr_range_us")
    t = pd.concat((pd.read_csv(f, usecols=keep) for f in files), ignore_index=True)
    if "gsr_range_us" not in t.columns:
        print("WARNING: no gsr_range_us column; no participant is treated as flat")
        return set()
    med = t.groupby("participant_id")["gsr_range_us"].median()
    flat = set(med.index[med <= threshold])
    print(f"GSR: {len(flat)} participants have a median trial range <= {threshold} µS (flat sensor)")
    return flat


def curve_of(Xc, idx):
    """Mean curve over the trials idx of one signal (trial x time), or None if too few trials have data."""
    sub = Xc[idx]
    ok = np.isfinite(sub[:, step_a.TEST]).any(axis=1)
    if ok.sum() < MIN_TRIALS:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(sub[ok], axis=0)


def size_of(curve, template):
    m = np.isfinite(curve[step_a.TEST]) & np.isfinite(template[step_a.TEST])
    if m.sum() < 0.5 * step_a.TEST.sum():
        return np.nan
    c, t = curve[step_a.TEST][m], template[step_a.TEST][m]
    return float(c @ t / (t @ t))


def subsets_of(g):
    """Positional row indices of one participant for each subset."""
    g = g.sort_values(["recording_day", "onset_s"])
    pos = g.groupby("recording_day").cumcount().to_numpy()
    idx = g.index.to_numpy()
    sets = {"all": idx, "odd": idx[pos % 2 == 0], "even": idx[pos % 2 == 1]}
    days = sorted(g["recording_day"].dropna().unique())
    if len(days) >= 2:
        sets["day1"] = idx[(g["recording_day"] == days[0]).to_numpy()]
        sets["day2"] = idx[(g["recording_day"] == days[1]).to_numpy()]
    return sets


def participant_values(X, meta, names, signals, templates, flat_ids):
    rows = []
    for p, g in meta.groupby("participant_id"):
        sets = subsets_of(g)
        row = {"participant_id": p, "n_trials": len(g), "n_days": g["recording_day"].nunique(),
               "flat_gsr": p in flat_ids}
        for label, curve_name in signals:
            if label == "skin_fast_noflat" and p in flat_ids:
                continue
            c = names.index(curve_name)
            for sub in SUBSETS:
                curve = curve_of(X[:, :, c], sets[sub]) if sub in sets else None
                ok = curve is not None
                row[f"{label}|size|{sub}"] = size_of(curve, templates[curve_name]) if ok else np.nan
                row[f"{label}|timing|{sub}"] = step_a.latency(curve)[1] if ok and np.isfinite(curve[step_a.TEST]).any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- reliability
def corr(a, b):
    return np.corrcoef(a, b)[0, 1]


def corr_ci(a, b, n_boot, rng):
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = len(a)
    if n < MIN_PARTICIPANTS or a.std() == 0 or b.std() == 0:
        return n, np.nan, np.nan, np.nan
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if a[i].std() > 0 and b[i].std() > 0:
            boots.append(corr(a[i], b[i]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return n, corr(a, b), float(lo), float(hi)


def label_of(r, lo, hi):
    if not np.isfinite(r):
        return "too few participants", False
    text = "not a trait at this trial count" if r < LOW else "usable for personalisation" if r > HIGH else "in between"
    crosses = bool(lo < LOW < hi or lo < HIGH < hi)
    return text, crosses


def reliabilities(vals, labels, n_boot):
    rng = np.random.default_rng(SEED)
    rows = []
    for label in labels:
        for measure in ["size", "timing"]:
            for comp, s1, s2 in COMPARISONS:
                a, b = f"{label}|{measure}|{s1}", f"{label}|{measure}|{s2}"
                if a not in vals or b not in vals:
                    continue
                n, r, lo, hi = corr_ci(vals[a].to_numpy(float), vals[b].to_numpy(float), n_boot, rng)
                text, crosses = label_of(r, lo, hi)
                rows.append(dict(signal=label, measure=measure, comparison=comp, n_participants=n, r=r, low=lo, high=hi,
                                 spearman_brown=(2 * r / (1 + r)) if comp.startswith("same") and np.isfinite(r) else np.nan,
                                 label=text, interval_crosses_threshold=crosses))
    return pd.DataFrame(rows)


def spearman(a, b):
    return corr(pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy())


def residual_reliability(lo_, le_, so_, se_):
    """Odd-even correlation of timing after removing |size| (fitted separately in each half)."""
    def resid(y, x):
        k = np.polyfit(x, y, 1)
        return y - np.polyval(k, x)
    return corr(resid(lo_, np.abs(so_)), resid(le_, np.abs(se_)))


def lag_vs_size(vals, labels, n_boot):
    rng = np.random.default_rng(SEED)
    rows = []
    for label in labels:
        cols = {k: f"{label}|{k}" for k in ["size|all", "timing|all", "timing|odd", "timing|even", "size|odd", "size|even"]}
        if any(c not in vals for c in cols.values()):
            continue
        d = vals[list(cols.values())].astype(float).dropna()
        d.columns = list(cols.keys())
        n = len(d)
        if n < MIN_PARTICIPANTS:
            continue
        sp = spearman(np.abs(d["size|all"].to_numpy()), d["timing|all"].to_numpy())
        raw = corr(d["timing|odd"].to_numpy(), d["timing|even"].to_numpy())
        res = residual_reliability(d["timing|odd"].to_numpy(), d["timing|even"].to_numpy(),
                                   d["size|odd"].to_numpy(), d["size|even"].to_numpy())
        b_sp, b_res = [], []
        for _ in range(n_boot):
            i = rng.integers(0, n, n)
            s = d.iloc[i]
            if s["size|all"].abs().std() > 0 and s["timing|all"].std() > 0:
                b_sp.append(spearman(np.abs(s["size|all"].to_numpy()), s["timing|all"].to_numpy()))
            try:
                b_res.append(residual_reliability(s["timing|odd"].to_numpy(), s["timing|even"].to_numpy(),
                                                  s["size|odd"].to_numpy(), s["size|even"].to_numpy()))
            except (np.linalg.LinAlgError, ValueError):
                pass
        sp_lo, sp_hi = np.percentile(b_sp, [2.5, 97.5])
        r_lo, r_hi = np.percentile(b_res, [2.5, 97.5])
        rows.append(dict(signal=label, n_participants=n, spearman_timing_vs_abs_size=sp, spearman_low=sp_lo, spearman_high=sp_hi,
                         timing_reliability_odd_even=raw, timing_reliability_after_removing_size=res,
                         resid_low=r_lo, resid_high=r_hi))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def figures(vals, rel, labels, out):
    fig, axs = plt.subplots(1, len(labels), figsize=(3.2 * len(labels), 3.2), squeeze=False)
    for ax, label in zip(axs[0], labels):
        a, b = f"{label}|size|odd", f"{label}|size|even"
        if a not in vals:
            continue
        ok = vals[a].notna() & vals[b].notna()
        ax.scatter(vals.loc[ok, a], vals.loc[ok, b], s=10, c="0.3", alpha=0.7)
        lim = np.nanpercentile(np.abs(vals.loc[ok, [a, b]].to_numpy()), 98) * 1.1 if ok.any() else 1
        ax.plot([-lim, lim], [-lim, lim], c="0.7", lw=0.8)
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), title=label, xlabel="size, odd trials", ylabel="size, even trials")
        r = rel[(rel["signal"] == label) & (rel["measure"] == "size") & rel["comparison"].str.startswith("same")]
        if len(r):
            ax.text(0.04, 0.92, f"r = {r['r'].iloc[0]:.2f}", transform=ax.transAxes, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "a5_size_odd_even.png", dpi=200)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, measure in zip(axs, ["size", "timing"]):
        sub = rel[rel["measure"] == measure]
        y = 0
        ticks, texts = [], []
        for label in labels:
            for comp, _, _ in COMPARISONS:
                r = sub[(sub["signal"] == label) & (sub["comparison"] == comp)]
                if len(r) and np.isfinite(r["r"].iloc[0]):
                    r = r.iloc[0]
                    ax.errorbar(r["r"], y, xerr=[[r["r"] - r["low"]], [r["high"] - r["r"]]], fmt="o" if comp.startswith("same") else "s",
                                c="k" if comp.startswith("same") else "tab:blue", capsize=3)
                ticks.append(y)
                texts.append(f"{label}, {'same day' if comp.startswith('same') else 'across days'}")
                y += 1
        for x in (LOW, HIGH):
            ax.axvline(x, c="r", ls=":", lw=0.8)
        ax.axvline(0, c="k", lw=0.6)
        ax.set_yticks(ticks)
        ax.set_yticklabels(texts, fontsize=7)
        ax.invert_yaxis()
        ax.set(title=f"reliability of {measure}", xlabel="correlation between halves (95% interval)", xlim=(-0.6, 1))
    fig.tight_layout()
    fig.savefig(out / "a5_reliability.png", dpi=200)
    fig.savefig(out / "a5_reliability.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- synthetic data in the team's format
def make_demo(folder, n_part=40, n_trials=40, seed=1):
    rng = np.random.default_rng(seed)
    names = step_a.MAIN
    T = step_a.T
    x0 = np.clip(T, 0, None)
    folder = Path(folder)
    (folder / "feature_table").mkdir(parents=True, exist_ok=True)
    labels, split = [], []
    for p in range(n_part):
        pid, frames = f"P{p:03d}", []
        gain = rng.lognormal(0, 0.5, len(names))          # a stable trait: the same on both days
        tau = rng.lognormal(0, 0.3, len(names))
        flat = p < 3                                       # three participants with a dead GSR sensor
        for day in (1, 2):
            n = n_trials
            curves = np.zeros((n, len(T), len(names)))
            for ci in range(len(names)):
                x = x0 / tau[ci]
                shape = [-0.4 * (1 - np.exp(-x / 0.5)) * np.exp(-x / 6), -0.25 * x * np.exp(-x / 2),
                         0.1 * x * np.exp(-x / 4), x ** 2 * np.exp(-x / 3) / 10][ci]
                curves[:, :, ci] = rng.normal(0, 1) + gain[ci] * shape[None, :] + rng.normal(0, 0.6, (n, len(T)))
                if flat and names[ci] == "skin_fast":
                    curves[:, :, ci] = 0.0
            df = pd.DataFrame(dict(
                participant_id=pid, start_marker=day * 1000 + np.arange(n), video=[f"v{k % 20}" for k in range(n)],
                cohort=1 + p % 5, day=day, recording_day=day, has_recording=True, in_file=True, not_1khz=False,
                onset_s=30.0 + 25.0 * np.arange(n),
                gsr_range_us=0.0 if flat else rng.uniform(0.05, 0.3, n)))
            cols = {f"{nm}@{T[ti] - 0.125:+.2f}": curves[:, ti, ci] for ci, nm in enumerate(names) for ti in range(len(T))}
            frames.append(pd.concat([df, pd.DataFrame(cols)], axis=1))
            for k in range(n):
                labels.append(dict(participant_id=pid, start_marker=day * 1000 + k, video=f"v{k % 20}",
                                   rating_arousal=int(rng.integers(1, 10)), rating_valence=int(rng.integers(1, 10)),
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
    ap.add_argument("--out", default="results/stepA5")
    ap.add_argument("--flat-gsr-us", type=float, default=0.01, help="median trial GSR range at or below this = flat sensor")
    ap.add_argument("--exclude-sessions", default=None, help="CSV of GSR-failed sessions (participant_id, recording_day), e.g. split_files/gsr_excluded_sessions.csv")
    ap.add_argument("--exclude-scope", choices=["skin", "all"], default="skin", help="skin: only skin curves of those sessions become missing; all: drop all their trials")
    ap.add_argument("--demo", action="store_true", help="run on synthetic data in the same format")
    ap.add_argument("--fast", action="store_true", help="few resamples (for testing only)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.demo:
        demo = out / "demo_data"
        make_demo(demo)
        args.features, args.labels, args.split = demo / "feature_table", demo / "labels_train.csv", demo / "participants.csv"
    n_boot = 200 if args.fast else 2000

    X, meta, names = step_a.load(args.features, args.labels, args.split, args.exclude_sessions, args.exclude_scope)
    X = step_a.preprocess(X, meta)
    flat_ids = flat_gsr_participants(args.features, args.flat_gsr_us)

    curves = [n for n in step_a.MAIN if n in names]
    signals = [(n, n) for n in curves]
    if "skin_fast" in names:
        signals.append(("skin_fast_noflat", "skin_fast"))
    labels = [s[0] for s in signals]

    ids, M = step_a.participant_means(X, meta)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        templates = {n: np.nanmean(M[:, :, names.index(n)], axis=0) for n in curves}

    vals = participant_values(X, meta, names, signals, templates, flat_ids)
    vals.to_csv(out / "a5_participant_values.csv", index=False)
    rel = reliabilities(vals, labels, n_boot)
    rel.to_csv(out / "a5_reliability.csv", index=False)
    lag = lag_vs_size(vals, labels, n_boot)
    lag.to_csv(out / "a5_lag_vs_size.csv", index=False)
    figures(vals, rel, labels, out)

    pd.set_option("display.width", 200)
    print("\n========== A5 reliability (correlation between halves, 95% interval over participants) ==========")
    show = rel.assign(r=rel["r"].round(2), low=rel["low"].round(2), high=rel["high"].round(2),
                      spearman_brown=rel["spearman_brown"].round(2))
    print(show[["signal", "measure", "comparison", "n_participants", "r", "low", "high", "spearman_brown", "label",
                "interval_crosses_threshold"]].to_string(index=False))
    print("\n========== Timing against size ==========")
    print(lag.round(2).to_string(index=False))
    json.dump(dict(rule=f"below {LOW} not a trait; above {HIGH} usable; applied to the raw correlation",
                   flat_gsr_participants=sorted(flat_ids)), open(out / "a5_summary.json", "w"), indent=1)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
