"""
B9: Do people differ in how their body relates to their ratings?

Question: is the slope between a signal and the rating the same for everyone, or does it vary from person to person? If
slopes do not differ, a person-specific correction cannot help (this is the reason behind B6's result); if they differ and
are stable, personalising has something to learn.

Slope of person i = correlation r_i between the feature and the arousal rating over the person's own trials (both are
standardised, so slope = r). Rating: z-scored per participant (10.1). Feature: window mean of the four main signals in the early
(1-3 s) and late (3-10 s) window, z-scored inside each participant-day, as in B5/B6. A person needs at least
--min-trials trials (default 30); both days of a participant are pooled.

Heterogeneity. Even if everybody had the same slope, the r_i differ by sampling noise (about 1/sqrt(n) with n trials, much larger
than a weak true slope). So the observed spread is compared with the spread after SHUFFLING the ratings within each person
(this breaks the link in everyone, and keeps each person's number of trials). Statistic: weighted variance of Fisher-z of r_i
(weights n - 3). Chance band and p: share of shuffles with at least the observed value (+1 in both).
  tau = sqrt(max(observed variance - mean shuffled variance, 0)): the SD of the TRUE slopes between people, in r units (about);
  interval by resampling participants. "detectable_tau" = the SD of true slopes that would just reach the 95th
  percentile of the shuffled variances: smaller spreads than that cannot be seen with this many trials, a rough guide only.
Stability. If slopes are a property of the person, the slope on odd trials should predict the slope on even trials (trials of
both days in time order, alternating). Reliability = correlation across people between the Fisher-z of r_odd and r_even;
Spearman-Brown 2r/(1+r) gives the reliability of the full-length slope. Chance band: the same after shuffling the ratings
within each person. Interval: resampling participants.

READING RULE, written before any result (per signal and window):
  - "yes": heterogeneity p < 0.05 AND the interval of the odd-even reliability is above 0.
  - "no": heterogeneity p >= 0.05 AND the upper end of the reliability interval is below 0.30 (a moderately stable difference
    between people would have been seen).
  - "cannot tell": everything else (the interval is too wide to exclude a stable difference, or the two criteria disagree).
  Exploratory (B9 is not one of the 7 main tests). Eight features per target: do not read one p below 0.05 on its own.

Run from the repository root:
    python step_b9.py
Quick pipeline test:
    python step_b9.py --demo --fast                  (people differ in their slope: expect "yes" for EEG alpha late)
    python step_b9.py --demo --demo-slope-sd 0 --fast   (everyone has the same slope: expect no "yes")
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
MIN_HALF = 10
BOOT_NULL = 300                  # shuffles used inside each bootstrap draw
RELIABILITY_NO = 0.30
TARGETS = [("rating_arousal", "arousal"), ("rating_valence", "valence")]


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
    """Correlation between the columns-groups A[s] and B[s] across people, for every shuffle s (rows)."""
    Ac, Bc = A - A.mean(1, keepdims=True), B - B.mean(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (Ac * Bc).sum(1) / np.sqrt((Ac ** 2).sum(1) * (Bc ** 2).sum(1))


def pearson(a, b):
    if len(a) < 5 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


# ---------------------------------------------------------------- one feature
def per_person(x, y, order_groups, n_shuf, min_trials, rng):
    """Observed and shuffled slopes (all trials, odd trials, even trials) for every person with enough trials."""
    rows = dict(pid=[], n=[], r=[], r_odd=[], r_even=[], n_odd=[], n_even=[], null=[], null_odd=[], null_even=[])
    for p, idx in order_groups.items():
        xi, yi = x[idx], y[idx]
        ok = np.isfinite(xi) & np.isfinite(yi)
        xi, yi = xi[ok], yi[ok]
        n = len(yi)
        if n < min_trials or xi.std() == 0 or yi.std() == 0:
            continue
        perms = np.stack([rng.permutation(yi) for _ in range(n_shuf)])
        odd = np.arange(n) % 2 == 0
        r = float(np.corrcoef(xi, yi)[0, 1])
        rows["pid"].append(p)
        rows["n"].append(n)
        rows["r"].append(r)
        rows["null"].append(rowcorr(perms, xi))
        for key, m in (("odd", odd), ("even", ~odd)):
            rows[f"n_{key}"].append(int(m.sum()))
            rows[f"r_{key}"].append(float(np.corrcoef(xi[m], yi[m])[0, 1]) if xi[m].std() > 0 and yi[m].std() > 0 else np.nan)
            rows[f"null_{key}"].append(rowcorr(perms[:, m], xi[m]))
    if not rows["pid"]:
        return None
    out = {k: np.asarray(v, float) if k not in ("pid", "null", "null_odd", "null_even") else v for k, v in rows.items()}
    for k in ("null", "null_odd", "null_even"):
        out[k] = np.column_stack(rows[k])                       # (shuffle, person)
    return out


def analyse(res, n_boot, seed):
    rng = np.random.default_rng(seed)
    r, n = res["r"], res["n"]
    z, w = fisher(r), res["n"] - 3.0
    zn = fisher(res["null"])
    S_obs, S_null = float(wvar(z, w)), wvar(zn, w)
    P = len(r)
    p_het = (1 + np.sum(S_null >= S_obs)) / (1 + len(S_null))
    tau = float(np.sqrt(max(S_obs - S_null.mean(), 0.0)))
    detect = float(np.sqrt(max(np.percentile(S_null, 95) - S_null.mean(), 0.0)))

    zo, ze = fisher(res["r_odd"]), fisher(res["r_even"])
    ok = np.isfinite(zo) & np.isfinite(ze) & (res["n_odd"] >= MIN_HALF) & (res["n_even"] >= MIN_HALF)
    rel = pearson(zo[ok], ze[ok])
    zno, zne = fisher(res["null_odd"][:, ok]), fisher(res["null_even"][:, ok])
    rel_null = colcorr(zno, zne)
    p_rel = (1 + np.sum(rel_null >= rel)) / (1 + len(rel_null)) if np.isfinite(rel) else np.nan

    taus, rels, means = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
    sub = zn[:BOOT_NULL]
    for b in range(n_boot):
        idx = rng.integers(0, P, P)
        taus[b] = np.sqrt(max(float(wvar(z[idx], w[idx])) - wvar(sub[:, idx], w[idx]).mean(), 0.0))
        means[b] = (z[idx] * w[idx]).sum() / w[idx].sum()
        okb = ok[idx]
        rels[b] = pearson(zo[idx][okb], ze[idx][okb])
    zbar = float((z * w).sum() / w.sum())
    row = dict(n_participants=P, mean_trials=float(n.mean()), mean_r=float(np.tanh(zbar)),
               mean_r_low=float(np.tanh(np.percentile(means, 2.5))), mean_r_high=float(np.tanh(np.percentile(means, 97.5))),
               sd_r_observed=float(np.sqrt(S_obs)), sd_r_shuffled=float(np.sqrt(S_null.mean())),
               sd_r_shuffled_low=float(np.sqrt(np.percentile(S_null, 2.5))), sd_r_shuffled_high=float(np.sqrt(np.percentile(S_null, 97.5))),
               p_heterogeneity=float(p_het), tau=tau, tau_low=float(np.percentile(taus, 2.5)), tau_high=float(np.percentile(taus, 97.5)),
               detectable_tau=detect, n_reliability=int(ok.sum()), reliability=rel,
               reliability_low=float(np.nanpercentile(rels, 2.5)), reliability_high=float(np.nanpercentile(rels, 97.5)),
               reliability_sb=float(2 * rel / (1 + rel)) if np.isfinite(rel) and rel > -1 else np.nan,
               null_reliability_low=float(np.nanpercentile(rel_null, 2.5)), null_reliability_high=float(np.nanpercentile(rel_null, 97.5)),
               p_reliability=float(p_rel))
    return row


def verdict(row):
    if row["p_heterogeneity"] < 0.05 and row["reliability_low"] > 0:
        return "yes"
    if row["p_heterogeneity"] >= 0.05 and row["reliability_high"] < RELIABILITY_NO:
        return "no"
    return "cannot tell"


def sentence(f, row, v):
    return (f"{f}: slopes differ between people: {v}. SD of the true slopes {row['tau']:.2f} "
            f"[{row['tau_low']:.2f}, {row['tau_high']:.2f}] (observed SD of r {row['sd_r_observed']:.2f}, shuffled "
            f"{row['sd_r_shuffled']:.2f}, p = {row['p_heterogeneity']:.3f}); odd-even reliability {row['reliability']:.2f} "
            f"[{row['reliability_low']:.2f}, {row['reliability_high']:.2f}]; a spread below {row['detectable_tau']:.2f} could not be seen "
            f"with {row['n_participants']} people of {row['mean_trials']:.0f} trials.")


# ---------------------------------------------------------------- figure
BLUE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"


def figure(tables, out):
    n = len(tables)
    fig, axs = plt.subplots(n, 2, figsize=(10, 3.6 * n), squeeze=False)
    for i, (tname, tab) in enumerate(tables.items()):
        feats = list(tab["feature"])
        y = np.arange(len(feats))
        ax = axs[i][0]
        ax.hlines(y, tab["sd_r_shuffled_low"], tab["sd_r_shuffled_high"], color="0.82", lw=7)
        ax.plot(tab["sd_r_observed"], y, "o", c=BLUE, ms=6, mec="white", mew=0.8, zorder=3)
        ax.set_title(f"B9 {tname}: spread of slopes between people", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("SD of person-wise r (grey = 95% after shuffling ratings)", fontsize=7, color=INK2)
        ax = axs[i][1]
        ax.hlines(y, tab["null_reliability_low"], tab["null_reliability_high"], color="0.82", lw=7)
        ax.errorbar(tab["reliability"], y, xerr=[tab["reliability"] - tab["reliability_low"], tab["reliability_high"] - tab["reliability"]],
                    fmt="o", c=BLUE, ms=6, mec="white", mew=0.8, lw=1.4, capsize=0, zorder=3)
        ax.axvline(0, c=INK2, lw=0.8)
        ax.axvline(RELIABILITY_NO, c=INK2, lw=0.8, ls=":")
        ax.set_title(f"B9 {tname}: stability, odd vs even trials", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("odd-even correlation (grey = after shuffling; dotted = 0.30)", fontsize=7, color=INK2)
        for ax in axs[i]:
            ax.set_yticks(y)
            ax.set_yticklabels([f.replace("_", " ") for f in feats], fontsize=8, color=INK)
            ax.invert_yaxis()
            ax.grid(axis="x", c=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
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
    ap.add_argument("--windows-json", default=None, help="A3 windows (results/stepA/a3_windows_rating_arousal.json): adds one extra feature per signal")
    ap.add_argument("--flat-gsr-us", type=float, default=0.01, help="skin features missing for participants whose median GSR range is at or below this; 0 = off")
    ap.add_argument("--exclude-sessions", default=None, help="CSV of GSR-failed sessions (participant_id, recording_day), e.g. split_files/gsr_excluded_sessions.csv")
    ap.add_argument("--exclude-scope", choices=["skin", "all"], default="skin", help="skin: only skin curves of those sessions become missing; all: drop all their trials")
    ap.add_argument("--demo", action="store_true", help="run on synthetic data in the same format")
    ap.add_argument("--demo-slope-sd", type=float, default=0.5, help="demo only: SD of the person-to-person gain of the planted EEG relation")
    ap.add_argument("--fast", action="store_true", help="few resamples and shuffles (for testing only)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.demo:
        demo = out / "demo_data"
        step_b5.make_demo(demo, n_part=60, n_trials=45, slope_sd=args.demo_slope_sd)
        args.features, args.labels, args.split = demo / "feature_table", demo / "labels_train.csv", demo / "participants.csv"
    n_boot, n_shuf = (100, 100) if args.fast else (2000, 1000)

    X, meta, names = step_a.load(args.features, args.labels, args.split, args.exclude_sessions, args.exclude_scope)
    flat_ids = step_a5.flat_gsr_participants(args.features, args.flat_gsr_us) if args.flat_gsr_us > 0 else set()
    d, F, fnames, fixed = step_b5.features(X, meta, names, flat_ids, args.windows_json)
    print("features:", fnames)

    day = pd.to_numeric(d["recording_day"], errors="coerce").fillna(0).to_numpy()
    ordered = d.assign(_day=day).sort_values(["participant_id", "_day", "onset_s"], kind="stable")
    order_groups = {p: g.index.to_numpy() for p, g in ordered.groupby("participant_id", sort=True)}

    tables, summary, long_rows = {}, {}, []
    for col, tname in TARGETS:
        print(f"\n========== B9: {tname} ==========")
        y = step_b5.zrating(d, col).to_numpy()
        rows, sentences = [], {}
        for j, f in enumerate(fnames):
            rng = np.random.default_rng(SEED + j)
            res = per_person(F[:, j], y, order_groups, n_shuf, args.min_trials, rng)
            if res is None:
                print(f"  {f}: no participant with {args.min_trials} usable trials")
                continue
            row = analyse(res, n_boot, SEED + j)
            row.update(feature=f, fixed_window=f in fixed)
            row["verdict"] = verdict(row)
            rows.append(row)
            sentences[f] = sentence(f, row, row["verdict"])
            print("  " + sentences[f])
            for k, p in enumerate(res["pid"]):
                long_rows.append(dict(target=tname, feature=f, participant_id=p, n_trials=int(res["n"][k]), r=res["r"][k],
                                      r_odd=res["r_odd"][k], r_even=res["r_even"][k]))
        tab = pd.DataFrame(rows)
        lead = ["feature", "fixed_window", "verdict"]
        tab = tab[lead + [c for c in tab.columns if c not in lead]]
        tab.to_csv(out / f"b9_summary_{tname}.csv", index=False)
        tables[tname] = tab
        summary[tname] = sentences
    pd.DataFrame(long_rows).to_csv(out / "b9_participant_slopes.csv", index=False)
    json.dump(summary, open(out / "b9_summary.json", "w"), indent=1)
    figure(tables, out)
    print(f"\nFiles in {out}")


if __name__ == "__main__":
    main()
