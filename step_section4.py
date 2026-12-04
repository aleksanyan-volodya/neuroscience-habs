"""Section 4, know each signal: EEG, ECG, respiration, GSR and the baseline window, from the feature table.

Reads   data/features/feature_table/P###.csv.gz   (discovery participants only; no ratings are used anywhere)
Writes  results/section4/*.csv, *.png and section4_summary.json
Run:    python step_section4.py
Test:   python step_section4.py --demo        (synthetic table in the same format; checks that the script runs)

What this does NOT do: it works from the table, not from the raw recordings. The TODO items that need the raw
signal (eyeballing detected beats, the full power spectrum before/during the video) are covered by
  - ecg_trials_to_inspect.csv : the 20 random + 10 worst trials to open in the raw ECG, and
  - eeg_band_change.png / eeg_before_during_bands.png : the same question at band level (theta, alpha, beta, muscle proxy).
Trials without a recording, not at 1 kHz, or whose file ends too early are dropped first (same rule as Step A).
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 0
T_LEFT = np.arange(-5, 20, 0.25)               # left edge of each 0.25 s block, as in the table
T = T_LEFT + 0.125                              # block centres
QUALITY_WINDOW_S = 25.0                         # ecg_n_beats and resp_n_breaths count from -5 to +20 s
VIDEO_END = 10.25
BANDS = ["theta", "alpha", "beta"]
BAND_HZ = {"theta": 5.5, "alpha": 10, "beta": 21.5}
EEG_COL = re.compile(r"^eeg_(theta|alpha|beta)_([A-Za-z0-9]+)_(pre|early|late)$")
EEG_THRESHOLDS_UV = [100, 150, 300, 500, 1000]
GSR_THRESHOLDS_US = [0.01, 0.02, 0.05, 0.1]
HR_RANGE, BREATH_RANGE = (40, 150), (6, 30)     # the TODO's "done when" ranges
CURVES = ["eeg_alpha_occipital", "heart_rate", "breath_rate", "skin_level", "skin_fast"]
ID_COLS = ["participant_id", "start_marker", "video", "cohort", "recording_day", "has_recording", "in_file",
           "not_1khz", "onset_s", "prev_end_rel_s", "next_onset_rel_s"]
QUALITY_COLS = ["eeg_max_abs_uv", "eeg_n_flat_channels", "ecg_n_beats", "ecg_bad_interval_share", "resp_n_breaths",
                "gsr_range_us", "gsr_min_us"]
WINDOW_CURVE_COLS = [f"{c}_{w}" for c in ["heart_rate", "breath_rate", "breath_depth", "skin_level", "skin_fast"]
                     for w in ["pre", "early", "late"]]


# ---------------------------------------------------------------- helpers
def boot_ci(x, rng, n=2000):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan, np.nan, np.nan
    means = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)])
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def pct(x):
    return f"{100 * x:.1f}%"


def wanted(c):
    """Column rule, applied to each file on its own. A participant file may lack the feature columns
    (for example a participant with no released recording), so the rule must not depend on one file's header."""
    return (c in ID_COLS or c in QUALITY_COLS or c in WINDOW_CURVE_COLS or bool(EEG_COL.match(c))
            or c.startswith("eeg_muscle_") or ("@" in c and c.rsplit("@", 1)[0] in CURVES))


def curve_col(name, left):
    return f"{name}@{left:+.2f}"                                           # the table writes signed times: heart_rate@-3.50, skin_fast@+11.25


def load(features_dir):
    files = sorted(Path(features_dir).glob("P*.csv.gz"))
    if not files:
        raise SystemExit(f"No P###.csv.gz files in {features_dir}. Download the discovery table first.")
    t = pd.concat((pd.read_csv(f, usecols=wanted) for f in files), ignore_index=True)
    missing = [c for c in QUALITY_COLS if c not in t.columns]
    if missing:
        raise SystemExit(f"None of the files has the quality columns {missing}: is this the feature table?")
    has = t["has_recording"].fillna(False).astype(bool)
    bad_hz = t["not_1khz"].fillna(False).astype(bool)
    in_file = t["in_file"].fillna(False).astype(bool)
    keep = has & ~bad_hz & in_file
    print(f"{len(t)} trials from {t['participant_id'].nunique()} participants; dropped {int((~has).sum())} without recording, "
          f"{int((has & bad_hz).sum())} not at 1 kHz, {int((has & ~bad_hz & ~in_file).sum())} file ends too early; {int(keep.sum())} kept")
    t = t[keep].reset_index(drop=True).copy()
    return t.assign(pday=t["participant_id"].astype(str) + "_" + t["recording_day"].astype(str))


def pick_participants(t, rng, k=5):
    n = t.groupby("participant_id").size()
    ok = sorted(n[n >= 30].index)
    ids = [str(p) for p in rng.choice(ok, size=min(k, len(ok)), replace=False)]
    print("participants used for the individual plots (fixed seed):", ids)
    return ids


def curve_block(t, name):
    cols = [curve_col(name, x) for x in T_LEFT]
    absent = [c for c in cols if c not in t.columns]
    if absent:
        raise SystemExit(f"Curve columns not found, for example {absent[:3]}. Check the names in the table header.")
    return t[cols].to_numpy(float)


def participant_mean_curves(t, X):
    """Mean over each participant's trials first (as in Step A). Returns ids and (participant, time)."""
    pids = t["participant_id"].values
    ids = np.unique(pids)
    return ids, np.stack([np.nanmean(X[pids == p], axis=0) for p in ids])


# ---------------------------------------------------------------- EEG
def eeg_report(t, plot_ids, rng, out):
    rows = []
    for pid, g in t.groupby("participant_id"):
        x = np.log10(g["eeg_max_abs_uv"].clip(lower=1e-3))
        med = x.median()
        mad = 1.4826 * np.median(np.abs(x - med))
        r = dict(participant_id=pid, n_trials=len(g), median_max_abs_uv=float(g["eeg_max_abs_uv"].median()),
                 share_with_flat_channel=float((g["eeg_n_flat_channels"] > 0).mean()),
                 median_flat_channels=float(g["eeg_n_flat_channels"].median()),
                 share_above_own_robust=float((x > med + 5 * mad).mean()))
        for th in EEG_THRESHOLDS_UV:
            r[f"share_gt_{th}uv"] = float((g["eeg_max_abs_uv"] > th).mean())
        rows.append(r)
    per = pd.DataFrame(rows)
    per.to_csv(out / "eeg_quality_per_participant.csv", index=False)

    summary = {}
    print("\nEEG: largest absolute value per trial (-3 to +10 s, any channel), µV")
    q = t["eeg_max_abs_uv"].quantile([0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    print("  quantiles 5/25/50/75/95/99%:", ", ".join(f"{v:.0f}" for v in q))
    print("  threshold   trials removed   participants losing >20%   >50%   worst participant")
    for th in EEG_THRESHOLDS_UV:
        s = per[f"share_gt_{th}uv"]
        overall = float((t["eeg_max_abs_uv"] > th).mean())
        summary[f"gt_{th}uv"] = dict(trials_removed=overall, participants_over_20pct=int((s > 0.2).sum()),
                                     participants_over_50pct=int((s > 0.5).sum()), worst=float(s.max()))
        print(f"  {th:>6} uV   {pct(overall):>14}   {int((s > 0.2).sum()):>22}   {int((s > 0.5).sum()):>4}   {pct(s.max())}")
    s = per["share_above_own_robust"]
    summary["own_robust"] = dict(median_share=float(s.median()), worst=float(s.max()))
    print(f"  own robust rule (median + 5 MAD of log10 amplitude, per participant): median share removed "
          f"{pct(s.median())}, worst {pct(s.max())}")
    summary["flat_channels"] = dict(trials_with_flat_channel=float((t["eeg_n_flat_channels"] > 0).mean()),
                                    participants_with_flat_channel_in_over_half=int((per["share_with_flat_channel"] > 0.5).sum()))
    print(f"  trials with at least one flat channel: {pct(summary['flat_channels']['trials_with_flat_channel'])}; "
          f"participants where more than half of the trials have one: {summary['flat_channels']['participants_with_flat_channel_in_over_half']}")

    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.hist(np.log10(t["eeg_max_abs_uv"].clip(lower=1)), bins=80, color="tab:blue", alpha=0.8)
    for th in EEG_THRESHOLDS_UV:
        ax.axvline(np.log10(th), c="k", ls=":", lw=0.8)
        ax.text(np.log10(th), ax.get_ylim()[1], f"{th}", ha="center", va="bottom", fontsize=7)
    ax.set(xlabel="log10 of the largest absolute EEG value in the trial (µV)", ylabel="trials")
    fig.tight_layout()
    fig.savefig(out / "eeg_amplitude_hist.png", dpi=200)
    plt.close(fig)

    # before / during at band level, from the per-channel window columns
    by = {}
    for c in t.columns:
        m = EEG_COL.match(c)
        if m:
            by.setdefault((m.group(1), m.group(3)), []).append(c)
    feat = pd.DataFrame({"participant_id": t["participant_id"]})
    for b in BANDS:
        for w in ["pre", "early", "late"]:
            feat[f"{b}_{w}"] = t[by[(b, w)]].mean(axis=1)             # log10 µV², mean over all channels
    for w in ["pre", "early", "late"]:
        feat[f"muscle_{w}"] = t[f"eeg_muscle_{w}"]
    pp = feat.groupby("participant_id").mean()
    names = BANDS + ["muscle"]
    chg = pd.DataFrame({f"{n}_late_minus_pre": pp[f"{n}_late"] - pp[f"{n}_pre"] for n in names})
    chg = pd.concat([pp, chg, pd.DataFrame({f"{n}_early_minus_pre": pp[f"{n}_early"] - pp[f"{n}_pre"] for n in names})], axis=1)
    chg.to_csv(out / "eeg_band_change.csv")
    print("\nEEG: change in log10 band power, 3-10 s minus the pre window (-3 to 0 s), mean over channels, participants resampled")
    summary["band_change"] = {}
    for n in names:
        m, lo, hi = boot_ci(chg[f"{n}_late_minus_pre"].values, rng)
        summary["band_change"][n] = dict(mean=m, low=lo, high=hi, share_negative=float((chg[f"{n}_late_minus_pre"] < 0).mean()))
        print(f"  {n:>7}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}], negative in {pct(summary['band_change'][n]['share_negative'])} of participants")

    fig, ax = plt.subplots(figsize=(6, 3.4))
    for i, n in enumerate(names):
        v = chg[f"{n}_late_minus_pre"].values
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=8, c="0.6", alpha=0.7)
        sel = chg.loc[[p for p in plot_ids if p in chg.index], f"{n}_late_minus_pre"].values
        ax.scatter(np.full(len(sel), i), sel, s=22, c="tab:blue", zorder=3)
        m, lo, hi = summary["band_change"][n]["mean"], summary["band_change"][n]["low"], summary["band_change"][n]["high"]
        ax.errorbar(i + 0.3, m, yerr=[[m - lo], [hi - m]], fmt="_", c="k", capsize=3)
    ax.axhline(0, c="k", lw=0.6)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(["theta\n4-7 Hz", "alpha\n8-12 Hz", "beta\n13-30 Hz", "muscle proxy\n30-45 Hz"])
    ax.set_ylabel("log10 power, during minus before")
    ax.set_title("EEG: which bands change (grey: participants, blue: plotted five)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "eeg_band_change.png", dpi=200)
    plt.close(fig)

    fig, axs = plt.subplots(1, len(plot_ids), figsize=(3 * len(plot_ids), 2.8), sharey=True, squeeze=False)
    for ax, pid in zip(axs[0], plot_ids):
        ax.plot([BAND_HZ[b] for b in BANDS], [pp.loc[pid, f"{b}_pre"] for b in BANDS], "o-", c="0.5", label="before (-3 to 0 s)")
        ax.plot([BAND_HZ[b] for b in BANDS], [pp.loc[pid, f"{b}_late"] for b in BANDS], "o-", c="tab:blue", label="during (3-10 s)")
        ax.set(title=str(pid), xlabel="band centre (Hz)")
    axs[0, 0].set_ylabel("log10 µV², mean over channels")
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "eeg_before_during_bands.png", dpi=200)
    plt.close(fig)
    return summary


# ---------------------------------------------------------------- ECG and respiration
def rate_report(t, rng, out, label, n_col, rng_bpm, window_cols, inspect=False):
    n = t[n_col]
    rate = n * 60.0 / QUALITY_WINDOW_S                                     # implied mean rate over the 25 s
    ok = (rate >= rng_bpm[0]) & (rate <= rng_bpm[1])
    per = pd.DataFrame({"participant_id": t["participant_id"], "ok": ok}).groupby("participant_id")["ok"].agg(["size", "mean"])
    per.columns = ["n_trials", "share_in_range"]
    per.to_csv(out / f"{label}_range_per_participant.csv")
    s = dict(share_in_range=float(ok.mean()), passes_95=bool(ok.mean() > 0.95),
             median_rate=float(rate.median()), rate_q05=float(rate.quantile(0.05)), rate_q95=float(rate.quantile(0.95)),
             participants_with_under_80pct_ok=int((per["share_in_range"] < 0.8).sum()),
             worst_participants=per.sort_values("share_in_range").head(5)["share_in_range"].round(3).to_dict(),
             curve_missing_share={c: float(t[c].isna().mean()) for c in window_cols})
    print(f"\n{label.upper()}: implied mean rate over -5 to +20 s ({n_col} x 60 / {QUALITY_WINDOW_S:.0f}), range {rng_bpm[0]}-{rng_bpm[1]} per min")
    print(f"  in range: {pct(s['share_in_range'])} of trials  ->  {'PASSES' if s['passes_95'] else 'FAILS'} the >95% rule")
    print(f"  median {s['median_rate']:.1f}, 5-95%: {s['rate_q05']:.1f} to {s['rate_q95']:.1f}")
    print(f"  participants with under 80% of trials in range: {s['participants_with_under_80pct_ok']}; worst five: {s['worst_participants']}")
    print("  share of trials with the window feature missing:", {k: pct(v) for k, v in s["curve_missing_share"].items()})
    if inspect:                                                            # ECG only: trials to open in the raw signal
        bad = t["ecg_bad_interval_share"]
        s["bad_interval_share"] = {f"gt_{x}": float((bad > x).mean()) for x in [0, 0.1, 0.3]}
        print("  beat intervals outside 40-150 bpm (dropped by the detector): trials with any " +
              pct(s["bad_interval_share"]["gt_0"]) + ", over 10% of intervals " + pct(s["bad_interval_share"]["gt_0.1"]) +
              ", over 30% " + pct(s["bad_interval_share"]["gt_0.3"]))
        cols = ["participant_id", "recording_day", "start_marker", "video", "onset_s", "ecg_n_beats", "ecg_bad_interval_share"]
        rand = t.sample(n=min(20, len(t)), random_state=SEED)[cols].assign(why="random")
        worst = t.drop(rand.index).sort_values("ecg_bad_interval_share", ascending=False).head(10)[cols].assign(why="worst bad-interval share")
        pd.concat([rand, worst]).to_csv(out / "ecg_trials_to_inspect.csv", index=False)
        print("  ecg_trials_to_inspect.csv: 20 random + 10 worst trials, to check the detected beats by eye in the raw ECG")
    return s


# ---------------------------------------------------------------- GSR
def gsr_report(t, plot_ids, rng, out):
    r = t["gsr_range_us"]
    q = r.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95])
    per = t.groupby("participant_id")["gsr_range_us"].median()
    summary = dict(range_quantiles={str(k): float(v) for k, v in q.items()}, thresholds={})
    print("\nGSR: range of skin_level in the trial (max - min, -5 to +20 s), µS")
    print("  quantiles 1/5/25/50/75/95%:", ", ".join(f"{v:.3f}" for v in q))
    print("  threshold     trials flat   participants whose median trial is flat")
    for th in GSR_THRESHOLDS_US:
        share, npart = float((r < th).mean()), int((per < th).sum())
        summary["thresholds"][str(th)] = dict(trials=share, participants=npart)
        print(f"  < {th:<6} uS   {pct(share):>10}   {npart:>8}")
    summary["min_us_nonpositive_share"] = float((t["gsr_min_us"] <= 0).mean())
    print(f"  skin_level minimum at or below 0 µS in {pct(summary['min_us_nonpositive_share'])} of trials")

    # average response curves, baseline = last second before onset (the team's decision, 26 Nov)
    base = (T >= -1) & (T < 0)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), sharex=True)
    summary["recovery"] = {}
    for ax, name in zip(axs, ["skin_level", "skin_fast"]):
        X = curve_block(t, name)
        ids, M = participant_mean_curves(t, X)
        M = M - np.nanmean(M[:, base], axis=1, keepdims=True)
        mean = np.nanmean(M, axis=0)
        boots = np.stack([np.nanmean(M[rng.integers(0, len(M), len(M))], axis=0) for _ in range(1000)])
        lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
        ax.fill_between(T, lo, hi, alpha=0.25)
        ax.plot(T, mean, lw=1.6, label="all participants")
        for p in plot_ids:
            ax.plot(T, M[list(ids).index(p)], lw=0.7, c="0.5", alpha=0.8)
        ax.axvline(0, c="k", ls="--", lw=0.8)
        ax.axvline(VIDEO_END, c="k", ls="--", lw=0.8)
        ax.axhline(0, c="k", lw=0.5)
        ax.set(title=f"{name}: change from the last second before onset", xlabel="time from onset (s)", ylabel="µS")
        # has the response returned to baseline? compare +14 to +15 s (still has cohort 1) and +18 to +19.75 s with the peak
        peak_i = np.nanargmax(np.abs(np.where((T >= 0) & (T <= VIDEO_END), mean, np.nan)))
        peak = float(mean[peak_i])
        for lab, (a, b) in {"+14..+15 s": (14, 15), "+18..+19.75 s": (18, 19.75)}.items():
            seg = (T >= a) & (T < b)
            val = float(np.nanmean(mean[seg])) if np.isfinite(mean[seg]).any() else np.nan
            summary["recovery"][f"{name} {lab}"] = dict(peak_us=peak, peak_time_s=float(T[peak_i]), value_us=val,
                                                        value_over_peak=val / peak if abs(peak) > 1e-9 else np.nan,
                                                        participants_used=int(np.isfinite(M[:, seg]).any(axis=1).sum()))
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "gsr_response_curves.png", dpi=200)
    plt.close(fig)
    print("  average response (group mean, baseline -1 to 0 s): has it returned towards baseline before the next video?")
    for k, v in summary["recovery"].items():
        print(f"    {k}: peak {v['peak_us']:+.3f} µS at {v['peak_time_s']:.2f} s, later value {v['value_us']:+.3f} µS "
              f"= {v['value_over_peak']:.2f} x peak ({v['participants_used']} participants)")
    nxt = t["next_onset_rel_s"].replace([np.inf, -np.inf], np.nan).dropna()
    summary["next_video_onset_s"] = dict(median=float(nxt.median()), q05=float(nxt.quantile(0.05)), q95=float(nxt.quantile(0.95)))
    print(f"  next video starts at +{nxt.median():.1f} s (5-95%: {nxt.quantile(0.05):.1f} to {nxt.quantile(0.95):.1f}); "
          "the grid ends at +19.75 s, so recovery is only seen up to there, and for cohort 1 only to about +15 s")
    return summary


# ---------------------------------------------------------------- baseline window
def baseline_report(t, rng, out):
    gap = (-t["prev_end_rel_s"]).replace([np.inf, -np.inf], np.nan).dropna()      # previous video end -> this onset
    summary = dict(gap_median_s=float(gap.median()), gap_share_under_3s=float((gap < 3).mean()),
                   gap_share_under_1s=float((gap < 1).mean()), curves={})
    print(f"\nBASELINE: time from the end of the previous video to this onset: median {gap.median():.1f} s, "
          f"under 3 s in {pct(summary['gap_share_under_3s'])}, under 1 s in {pct(summary['gap_share_under_1s'])} of trials")
    print("  (points inside the previous video are already NaN in the table; where the previous rating ends is not in the table)")
    pre = T < 0
    rows = []
    fig, axs = plt.subplots(1, len(CURVES), figsize=(3.3 * len(CURVES), 2.9), squeeze=False)
    for ax, name in zip(axs[0], CURVES):
        X = curve_block(t, name)
        Z = X.copy()
        for idx in t.groupby("pday").indices.values():                        # z-score per participant-day, no baseline subtraction
            mu, sd = np.nanmean(Z[idx]), np.nanstd(Z[idx])
            Z[idx] = (Z[idx] - mu) / sd if np.isfinite(sd) and sd > 0 else np.nan
        ids, M = participant_mean_curves(t, Z)
        mean = np.nanmean(M, axis=0)
        slopes = []
        for row in M:
            ok = pre & np.isfinite(row)
            if ok.sum() >= 10:
                slopes.append(np.polyfit(T[ok], row[ok], 1)[0])
        m, lo, hi = boot_ci(slopes, rng)
        blocks = {f"{a} to {a + 1} s": float(np.nanmean(mean[(T >= a) & (T < a + 1)])) for a in range(-5, 0)}
        summary["curves"][name] = dict(slope_sd_per_s=m, slope_low=lo, slope_high=hi, flat=bool(lo <= 0 <= hi), blocks=blocks)
        rows.append(dict(curve=name, slope_sd_per_s=m, slope_low=lo, slope_high=hi, **blocks))
        ax.plot(T[T < 3], mean[T < 3], lw=1.4)
        ax.axvspan(-3, 0, color="tab:orange", alpha=0.12)
        ax.axvspan(-1, 0, color="tab:green", alpha=0.2)
        ax.axvline(0, c="k", ls="--", lw=0.8)
        ax.set(title=name, xlabel="time from onset (s)")
    axs[0, 0].set_ylabel("z (per participant-day)")
    fig.tight_layout()
    fig.savefig(out / "baseline_check.png", dpi=200)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "baseline_check.csv", index=False)
    print("  slope of the group-mean curve from -5 to 0 s, in SD per second (95% interval over participants); flat = interval contains 0")
    for name, s in summary["curves"].items():
        print(f"    {name:>20}: {s['slope_sd_per_s']:+.4f} [{s['slope_low']:+.4f}, {s['slope_high']:+.4f}]  {'flat' if s['flat'] else 'NOT flat'}")
    return summary


# ---------------------------------------------------------------- synthetic table in the real format, to test the script
def make_demo(folder, n_part=12, n_trials=60, seed=1):
    rng = np.random.default_rng(seed)
    folder = Path(folder) / "feature_table"
    folder.mkdir(parents=True, exist_ok=True)
    chans = ["Fp1", "F3", "C3", "O1", "T7", "Pz"]
    tt = np.clip(T, 0, None)
    for p in range(n_part):
        rows = []
        for k in range(n_trials):
            drift = 0.15 * (T + 5)                                             # a drift before onset, to be detected
            row = dict(participant_id=f"P{p:03d}", start_marker=1000 + k, video=f"v{k % 20}", cohort=1 + p % 5,
                       recording_day=1 + k // 40, has_recording=True, in_file=True, not_1khz=False, onset_s=30.0 + 21 * k,
                       prev_end_rel_s=-10.7 if k else -np.inf, next_onset_rel_s=21.0 if k < n_trials - 1 else np.inf)
            row["eeg_max_abs_uv"] = float(np.exp(rng.normal(np.log(120), 0.6)) * (8 if rng.random() < 0.03 else 1))
            row["eeg_n_flat_channels"] = int(p == 3)
            row["ecg_n_beats"] = int(rng.normal(30, 3)) if p != 5 else int(rng.normal(14, 3))
            row["ecg_bad_interval_share"] = float(rng.choice([0, 0, 0, 0.1, 0.4]))
            row["resp_n_breaths"] = int(rng.normal(7, 1.5))
            gr = float(np.exp(rng.normal(np.log(1.0), 0.5)))
            row["gsr_range_us"] = 0.004 if p == 7 else gr
            row["gsr_min_us"] = 2.0
            for b in BANDS:
                for w, shift in [("pre", 0.0), ("early", 0.0), ("late", -0.15 if b == "alpha" else 0.0)]:
                    for ch in chans:
                        row[f"eeg_{b}_{ch}_{w}"] = 1.0 + shift + rng.normal(0, 0.1)
            for w, shift in [("pre", 0.0), ("early", 0.0), ("late", 0.1)]:
                row[f"eeg_muscle_{w}"] = 0.5 + shift + rng.normal(0, 0.1)
            for c in ["heart_rate", "breath_rate", "breath_depth", "skin_level", "skin_fast"]:
                for w in ["pre", "early", "late"]:
                    row[f"{c}_{w}"] = np.nan if (c == "breath_rate" and rng.random() < 0.05) else 1.0
            gsr = 5 + 0.4 * tt ** 2 * np.exp(-tt / 2.5) / 3 + rng.normal(0, 0.03, len(T))
            curves = {"eeg_alpha_occipital": drift * 0.05 - 0.4 * (1 - np.exp(-tt / 0.5)) * np.exp(-tt / 6),
                      "heart_rate": 70 + drift - 3 * tt * np.exp(-tt / 3), "breath_rate": 15 + rng.normal(0, 1, len(T)),
                      "skin_level": gsr, "skin_fast": gsr - np.median(gsr)}
            for name, vals in curves.items():
                v = vals + rng.normal(0, 0.1, len(T))
                if row["prev_end_rel_s"] > -np.inf:
                    v = np.where(T_LEFT < row["prev_end_rel_s"], np.nan, v)
                for x, val in zip(T_LEFT, v):
                    row[curve_col(name, x)] = val
            rows.append(row)
        pd.DataFrame(rows).to_csv(folder / f"P{p:03d}.csv.gz", index=False)
    # a participant with no released recording: identity columns only (this broke the first version of the loader)
    ident = pd.DataFrame(rows)[ID_COLS].head(5).assign(participant_id="P999", has_recording=False)
    ident.to_csv(folder / "P999.csv.gz", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features/feature_table")
    ap.add_argument("--out", default="results/section4")
    ap.add_argument("--demo", action="store_true", help="run on a synthetic table in the same format")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.demo:
        make_demo(out / "demo_data")
        args.features = out / "demo_data" / "feature_table"

    rng = np.random.default_rng(SEED)
    t = load(args.features)
    plot_ids = pick_participants(t, rng)
    summary = dict(participants=int(t["participant_id"].nunique()), trials=int(len(t)), plot_participants=plot_ids)
    summary["eeg"] = eeg_report(t, plot_ids, rng, out)
    summary["ecg"] = rate_report(t, rng, out, "ecg", "ecg_n_beats", HR_RANGE,
                                 ["heart_rate_pre", "heart_rate_early", "heart_rate_late"], inspect=True)
    summary["respiration"] = rate_report(t, rng, out, "respiration", "resp_n_breaths", BREATH_RANGE,
                                         ["breath_rate_pre", "breath_rate_early", "breath_rate_late"])
    summary["gsr"] = gsr_report(t, plot_ids, rng, out)
    summary["baseline"] = baseline_report(t, rng, out)
    json.dump(summary, open(out / "section4_summary.json", "w"), indent=1, default=float)
    print(f"\nsaved to {out}/ (figures, csv files and section4_summary.json)")


if __name__ == "__main__":
    main()
