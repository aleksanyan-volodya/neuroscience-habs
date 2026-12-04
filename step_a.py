"""Step A, tasks A1-A3: response curves, response timing, and when each signal knows the rating.

Inputs (discovery participants only):
  data/features/feature_table/P###.csv.gz   the shared feature table (reports/feature_table_dictionary.md)
  data/labels_train.csv                     ratings (the table holds none; joined on participant_id, start_marker, video)
  split_files/participants.csv              discovery / confirmation list (used as a guard)

Run:   python step_a.py --out results/stepA
Test:  python step_a.py --demo --fast        (synthetic data in the same format, checks that the pipeline runs)

Time grid: 100 points per trial, column `<curve>@<t>` with t = -5.00 ... +19.75 s, each point the value over [t, t + 0.25 s).
Points before the previous video's end or after the next video's onset are already NaN in the table.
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

warnings.filterwarnings("ignore", category=RuntimeWarning)  # all-NaN slices are expected at the cut

SEED = 0
T = np.arange(-5, 20, 0.25) + 0.125            # centre of each 0.25 s block (100 points)
VIDEO_END = 10.25                              # measured median video length (dictionary); after this the person is rating
BASE = (T >= -1) & (T < 0)                     # baseline = last second before onset (the -3 to 0 s window was not flat: signals already drift before the video)
POST = T >= 0
TEST = (T >= 0) & (T <= VIDEO_END)             # all A1/A2 tests use the video only, never the rating zone
PRE = T < -1                                   # pre-onset points: a placebo test, they must NOT differ from the baseline
JOIN_KEY = ["participant_id", "start_marker", "video"]
# Curves shown in the main figures (names as in the dictionary)
MAIN = ["eeg_alpha_occipital", "heart_rate", "breath_rate", "skin_fast"]


# ---------------------------------------------------------------- loading and preprocessing
def curve_columns(columns):
    """{curve name: [(t, column), ...]} for every column called '<curve>@<t>'."""
    found = {}
    for col in columns:
        if "@" in col:
            name, t = col.rsplit("@", 1)
            found.setdefault(name, []).append((float(t), col))
    return {name: sorted(v) for name, v in found.items()}


def apply_exclusions(X, meta, names, sessions_csv, scope):
    """Remove GSR-failed sessions (one participant on one recording day) listed in a CSV with participant_id and
    recording_day. scope 'skin': only the skin curves of those sessions become missing (the other signals stay);
    scope 'all': all trials of those sessions are dropped (as in D6, where signals are compared on the same trials)."""
    ex = pd.read_csv(sessions_csv)
    key = {(str(p), int(d)) for p, d in zip(ex["participant_id"], ex["recording_day"])}
    days = pd.to_numeric(meta["recording_day"], errors="coerce")
    hit = np.array([(str(p), int(d)) in key if pd.notna(d) else False for p, d in zip(meta["participant_id"], days)])
    found = {(str(p), int(d)) for p, d in zip(meta["participant_id"][hit], days[hit])}
    missing = sorted(key - found)
    print(f"exclusion list: {len(key)} sessions listed, {len(found)} found in the table ({int(hit.sum())} trials); scope = {scope}")
    if missing:
        print(f"  listed but not found (no kept trials, or not a discovery participant): {missing}")
    if scope == "all":
        return X[~hit], meta[~hit].reset_index(drop=True)
    X = X.copy()
    for c, n in enumerate(names):
        if n.startswith("skin_"):
            X[hit, :, c] = np.nan
    return X, meta


def load(features_dir, labels_csv, split_csv, exclude_sessions=None, exclude_scope="skin"):
    files = sorted(Path(features_dir).glob("P*.csv.gz"))
    if not files:
        raise SystemExit(f"No P###.csv.gz files in {features_dir}. Download the discovery table first (see the dictionary).")
    table = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)

    split = pd.read_csv(split_csv)
    outside = set(table["participant_id"]) - set(split.loc[split["group"] == "discovery", "participant_id"])
    if outside:
        raise SystemExit(f"Not discovery participants: {sorted(outside)[:5]}... Step A must use discovery only.")

    labels = pd.read_csv(labels_csv, na_values=["TESTSUBJECT"])
    labels = labels[labels["final_emotion_label"].notna()] if "final_emotion_label" in labels else labels
    for df in (table, labels):
        df["start_marker"] = pd.to_numeric(df["start_marker"], errors="coerce").astype("Int64")
    ratings = labels[JOIN_KEY + ["rating_arousal", "rating_valence"]]
    meta_cols = ["cohort", "recording_day", "has_recording", "in_file", "not_1khz", "onset_s"]
    table = table.merge(ratings, on=JOIN_KEY, how="left", validate="one_to_one")
    print(f"{len(table)} trials from {table['participant_id'].nunique()} discovery participants; "
          f"{table['rating_arousal'].isna().sum()} without an arousal rating")

    # structural drops only (quality thresholds are not decided yet: section 4)
    no_rec = ~table["has_recording"].fillna(False).astype(bool)
    bad_hz = table["not_1khz"].fillna(False).astype(bool) & ~no_rec
    short = ~table["in_file"].fillna(False).astype(bool) & ~no_rec & ~bad_hz
    keep = ~(no_rec | bad_hz | short)
    print(f"dropped: {no_rec.sum()} without recording, {bad_hz.sum()} not at 1 kHz, {short.sum()} file ends too early; "
          f"{keep.sum()} kept")
    table = table[keep].reset_index(drop=True)

    cols = curve_columns(table.columns)
    names = sorted(cols)
    for n in names:
        left = np.array([t for t, _ in cols[n]])
        if left.shape != T.shape or not np.allclose(left, T - 0.125):
            raise SystemExit(f"Time grid of {n} is not -5.00 ... +19.75 in steps of 0.25 s")
    X = np.stack([table[[c for _, c in cols[n]]].to_numpy(float) for n in names], axis=2)  # (trial, time, curve)

    meta = table[JOIN_KEY + meta_cols + ["rating_arousal", "rating_valence"]].copy()
    meta["pday"] = meta["participant_id"].astype(str) + "_" + meta["recording_day"].astype(str)
    if exclude_sessions:
        X, meta = apply_exclusions(X, meta, names, exclude_sessions, exclude_scope)
    return X, meta, names


def preprocess(X, meta):
    """z-score each curve inside each participant-day (uses no labels), then subtract each trial's own baseline."""
    X = X.copy()
    for idx in meta.groupby("pday").indices.values():
        sub = X[idx]
        mu = np.nanmean(sub, axis=(0, 1), keepdims=True)
        sd = np.nanstd(sub, axis=(0, 1), keepdims=True)
        X[idx] = (sub - mu) / np.where(sd > 0, sd, np.nan)
    X = X - np.nanmean(X[:, BASE, :], axis=1, keepdims=True)
    lost = np.isnan(X[:, :, 0]).all(axis=1).sum()
    print(f"after baseline correction: {lost} trials have no usable baseline for {'the first curve'} (all NaN)")
    return X


def participant_means(X, meta):
    """Average over each participant's trials first, so people with more trials do not dominate."""
    pids = meta["participant_id"].values
    ids = np.unique(pids)
    return ids, np.stack([np.nanmean(X[pids == p], axis=0) for p in ids])  # (participant, time, curve)


# ---------------------------------------------------------------- statistics
def signflip_maxt(D, n_perm, rng):
    """One-sample test against 0 at every time point (D: observations x time).
    Observations are sign-flipped; the maximum |t| over time gives a p-value corrected over time."""
    W = ~np.isnan(D)
    D0 = np.where(W, D, 0.0)
    n = W.sum(0)

    def tstat(S):
        mean = S / n
        var = ((D0 ** 2).sum(0) - n * mean ** 2) / (n - 1)
        return mean / np.sqrt(var / n)

    t_obs = tstat(D0.sum(0))
    signs = rng.choice([-1.0, 1.0], size=(n_perm, D.shape[0]))
    max_null = np.nanmax(np.abs(tstat(signs @ D0)), axis=1)
    p = (1 + (max_null[:, None] >= np.abs(t_obs)[None, :]).sum(0)) / (n_perm + 1)
    p[n < 3] = np.nan
    return t_obs, p


def jackknife(D, stat):
    """Leave one participant out. D: participant x time. stat: mean curve -> array of scalars."""
    n = len(D)
    full = stat(np.nanmean(D, 0))
    loo = np.array([stat(np.nanmean(np.delete(D, i, 0), 0)) for i in range(n)])
    se = np.sqrt((n - 1) / n * ((loo - loo.mean(0)) ** 2).sum(0))
    return full, se, loo


def latency(curve):
    """[peak time, half-peak time] of a mean response curve, after onset. Half-peak = first time the curve
    reaches 50% of its peak size (linear interpolation), a more robust 'onset' than the peak itself."""
    c, t = np.abs(curve[TEST]), T[TEST]
    if np.all(np.isnan(c)):
        return np.array([np.nan, np.nan])
    i = np.nanargmax(c)
    j = int(np.argmax(c >= 0.5 * c[i]))
    half = t[0] if j == 0 else t[j - 1] + (0.5 * c[i] - c[j - 1]) / (c[j] - c[j - 1]) * (t[j] - t[j - 1])
    return np.array([t[i], half])


# ---------------------------------------------------------------- A1: response curves
def a1(X, meta, names, out, n_perm, n_boot):
    rng = np.random.default_rng(SEED)
    ids, M = participant_means(X, meta)
    pids = meta["participant_id"].values
    res, rows = {}, []
    for c, name in enumerate(names):
        D = M[:, :, c]
        _, p_grp = signflip_maxt(D[:, TEST], n_perm, rng)
        _, p_pre = signflip_maxt(D[:, PRE], n_perm, rng)      # placebo: points before the baseline window
        boots = np.stack([np.nanmean(D[rng.integers(0, len(D), len(D))], 0) for _ in range(n_boot)])
        lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
        # share of participants whose own response differs from baseline (sign flips over their trials)
        resp = [np.nanmin(signflip_maxt(X[pids == p][:, TEST, c], 500, rng)[1]) < 0.05 for p in ids]
        sig = np.zeros(len(T), bool)
        sig[TEST] = p_grp < 0.05
        res[name] = dict(mean=np.nanmean(D, 0), lo=lo, hi=hi, sig=sig)
        t_sig = T[sig]
        mean_c = np.nanmean(D, 0)
        pre_max, video_max = np.nanmax(np.abs(mean_c[PRE])), np.nanmax(np.abs(mean_c[TEST]))   # in SD units (z-scored)
        rows.append(dict(signal=name, responds=bool(sig.any()), pre_onset_sig=bool((p_pre < 0.05).any()), n_participants=len(ids),
                         pre_onset_max_abs=float(pre_max), video_max_abs=float(video_max), video_to_pre_ratio=float(video_max / pre_max),
                         share_responders=float(np.mean(resp)),
                         first_sig_s=t_sig.min() if len(t_sig) else np.nan,
                         last_sig_s=t_sig.max() if len(t_sig) else np.nan))
    pd.DataFrame(rows).to_csv(out / "a1_summary.csv", index=False)

    shown = [n for n in MAIN if n in names]
    fig, axs = plt.subplots(1, len(shown), figsize=(4 * len(shown), 3), sharex=True, squeeze=False)
    for ax, name in zip(axs[0], shown):
        r = res[name]
        ax.plot(T, r["mean"], lw=1.5)
        ax.fill_between(T, r["lo"], r["hi"], alpha=0.25)
        y0 = ax.get_ylim()[0]
        ax.plot(T[r["sig"]], np.full(r["sig"].sum(), y0), "k_", ms=4)   # significant time points
        ax.axvline(0, c="k", ls="--", lw=0.8)
        ax.axvline(VIDEO_END, c="k", ls="--", lw=0.8)
        ax.axvspan(VIDEO_END, T[-1], color="grey", alpha=0.12)         # rating zone
        ax.set(title=name, xlabel="time from onset (s)")
    fig.tight_layout()
    fig.savefig(out / "a1_curves.png", dpi=200)
    plt.close(fig)

    # six individual participants, chosen with a fixed seed (not by looks)
    pick = np.random.default_rng(SEED).choice(ids, size=min(6, len(ids)), replace=False)
    print("A1 individual participants:", list(pick))
    fig, axs = plt.subplots(len(pick), len(shown), figsize=(4 * len(shown), 1.6 * len(pick)),
                            sharex=True, squeeze=False)
    for i, p in enumerate(pick):
        for j, name in enumerate(shown):
            axs[i, j].plot(T, M[list(ids).index(p), :, names.index(name)], lw=1)
            axs[i, j].axvline(0, c="k", ls="--", lw=0.6)
            axs[i, j].axvline(VIDEO_END, c="k", ls="--", lw=0.6)
            if i == 0:
                axs[i, j].set_title(name)
        axs[i, 0].set_ylabel(str(p), fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "a1_individuals.png", dpi=200)
    plt.close(fig)
    return M, ids


# ---------------------------------------------------------------- A2: when does each signal respond?
def a2(M, names, out):
    rows, lat = [], {}
    for c, name in enumerate(names):
        full, se, loo = jackknife(M[:, :, c], latency)
        lat[name] = loo
        rows.append(dict(signal=name, peak_s=full[0], peak_se=se[0], onset_half_peak_s=full[1], onset_se=se[1]))
    tab = pd.DataFrame(rows)
    tab["onset_lo"] = tab["onset_half_peak_s"] - 1.96 * tab["onset_se"]
    tab["onset_hi"] = tab["onset_half_peak_s"] + 1.96 * tab["onset_se"]
    tab.to_csv(out / "a2_timing.csv", index=False)

    # pairwise differences in onset, paired over participants (same jackknife formula applied to the difference)
    pairs, shown = [], [n for n in MAIN if n in names]
    n_p = M.shape[0]
    onset = tab.set_index("signal")["onset_half_peak_s"]
    for i, a in enumerate(shown):
        for b in shown[i + 1:]:
            d = lat[a][:, 1] - lat[b][:, 1]
            se = np.sqrt((n_p - 1) / n_p * ((d - d.mean()) ** 2).sum())
            pairs.append(dict(a=a, b=b, onset_diff_s=onset[a] - onset[b], se=se,
                              separated=bool(abs(onset[a] - onset[b]) > 1.96 * se)))
    pd.DataFrame(pairs).to_csv(out / "a2_pairs.csv", index=False)
    print("A2 order of onset (earliest first):", tab.sort_values("onset_half_peak_s")["signal"].tolist())


# ---------------------------------------------------------------- A3: when does each signal know the rating?
def runs(mask):
    """Start and end indices of consecutive True stretches."""
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return list(zip(edges[::2], edges[1::2] - 1))


def a3(X, meta, names, target, out, n_shuf, n_boot):
    rng = np.random.default_rng(SEED)
    pids, y_all = meta["participant_id"].values, meta[target].values.astype(float)
    Rs, null_sum, n_used = [], 0.0, 0
    for p in np.unique(pids):
        idx = np.flatnonzero(pids == p)
        ok = ~np.isnan(y_all[idx])
        xs, ys = X[idx][ok], y_all[idx][ok]
        if len(ys) < 10 or ys.std() == 0:
            continue
        xs = (xs - np.nanmean(xs, 0)) / np.nanstd(xs, 0)              # standardise over trials, per time point
        xs = np.nan_to_num(xs).reshape(len(ys), -1)                   # missing / flat -> 0 (no information)
        ys = (ys - ys.mean()) / ys.std()
        Rs.append((ys @ xs / len(ys)).reshape(len(T), -1))            # within-participant r, (time, curve)
        perms = np.stack([rng.permutation(ys) for _ in range(n_shuf)])  # shuffle ratings within participant
        null_sum = null_sum + perms @ xs / len(ys)
        n_used += 1
    R = np.stack(Rs)                                                  # (participant, time, curve)
    null = (null_sum / n_used).reshape(n_shuf, len(T), -1)            # (shuffle, time, curve)
    mean_r = R.mean(0)
    boots = np.stack([R[rng.integers(0, len(R), len(R))].mean(0) for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    scan = (T >= 0) & (T <= VIDEO_END)                                # never use the rating zone for the result
    thr = np.percentile(np.abs(null[:, scan, :]).max(1), 95, axis=0)  # corrected over time, per curve

    windows = {}
    for c, name in enumerate(names):
        for label, t_min in [("window", 0.0), ("window_wo_first_s", 1.0)]:
            m = scan & (T >= t_min) & (np.abs(mean_r[:, c]) > thr[c])
            r_ = runs(m)
            best = max(r_, key=lambda ab: ab[1] - ab[0]) if r_ else None
            windows.setdefault(name, {"target": target})[label] = (
                None if best is None else [float(T[best[0]]), float(T[best[1]])])
        windows[name]["peak_abs_r"] = float(np.abs(mean_r[scan, c]).max())
    json.dump(windows, open(out / f"a3_windows_{target}.json", "w"), indent=1)

    shown = [n for n in MAIN if n in names]
    fig, axs = plt.subplots(1, len(shown), figsize=(4 * len(shown), 3), sharex=True, squeeze=False)
    for ax, name in zip(axs[0], shown):
        c = names.index(name)
        ax.plot(T, mean_r[:, c], lw=1.5)
        ax.fill_between(T, lo[:, c], hi[:, c], alpha=0.25)
        ax.fill_between(T, *np.percentile(null[:, :, c], [2.5, 97.5], axis=0), color="grey", alpha=0.3)
        ax.axhline(thr[c], c="r", ls=":", lw=0.8)
        ax.axhline(-thr[c], c="r", ls=":", lw=0.8)
        ax.axvline(0, c="k", ls="--", lw=0.8)
        ax.axvline(VIDEO_END, c="k", ls="--", lw=0.8)
        ax.axvspan(VIDEO_END, T[-1], color="grey", alpha=0.12)
        ax.set(title=name, xlabel="time from onset (s)", ylabel=f"mean r with {target}")
    fig.tight_layout()
    fig.savefig(out / f"a3_{target}.png", dpi=200)
    plt.close(fig)
    print(f"A3 {target}: {n_used} participants used; windows saved")


# ---------------------------------------------------------------- synthetic data in the team's format, to test the pipeline
def make_demo(folder, n_part=30, n_trials=40, seed=1):
    rng = np.random.default_rng(seed)
    names = MAIN + ["eeg_alpha_frontal"]
    folder = Path(folder)
    (folder / "feature_table").mkdir(parents=True, exist_ok=True)
    labels, split = [], []
    tt = np.clip(T, 0, None)
    for p in range(n_part):
        pid, rows = f"P{p:03d}", []
        for day in (1, 2):
            level = rng.normal(0, 1, len(names))
            for k in range(n_trials):
                arousal = int(rng.integers(1, 10))
                a = (arousal - 5) / 4
                resp = np.zeros((len(T), len(names)))
                resp[:, 0] = -0.4 * (1 - np.exp(-tt / 0.5)) * np.exp(-tt / 6) * (1 + 0.5 * a)
                resp[:, 1] = -0.5 * tt * np.exp(-tt / 2) / 2
                resp[:, 3] = (0.3 + 0.6 * a) * tt ** 2 * np.exp(-tt / 3) / 10
                resp[T < 0] = 0
                curves = level + resp + rng.normal(0, 0.4, resp.shape)
                if rng.random() < 0.3:
                    curves[T >= 15] = np.nan                           # next video on screen
                has_rec = rng.random() > 0.05
                if not has_rec:
                    curves[:] = np.nan
                row = dict(participant_id=pid, start_marker=day * 1000 + k, video=f"v{k % 20}", cohort=1 + p % 5,
                           day=day, recording_day=day, has_recording=has_rec, in_file=has_rec, not_1khz=False,
                           onset_s=30.0 + 25.0 * k)
                for ci, name in enumerate(names):
                    for ti in range(len(T)):
                        row[f"{name}@{T[ti] - 0.125:.2f}"] = curves[ti, ci]
                rows.append(row)
                labels.append(dict(participant_id=pid, start_marker=day * 1000 + k, video=f"v{k % 20}",
                                   rating_arousal=arousal, rating_valence=int(rng.integers(1, 10)),
                                   final_emotion_label="neutral"))
        pd.DataFrame(rows).to_csv(folder / "feature_table" / f"{pid}.csv.gz", index=False)
        split.append(dict(participant_id=pid, cohort=1 + p % 5, group="discovery"))
    pd.DataFrame(labels).to_csv(folder / "labels_train.csv", index=False)
    pd.DataFrame(split).to_csv(folder / "participants.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features/feature_table")
    ap.add_argument("--labels", default="data/labels_train.csv")
    ap.add_argument("--split", default="split_files/participants.csv")
    ap.add_argument("--out", default="results/stepA")
    ap.add_argument("--exclude-sessions", default=None, help="CSV of GSR-failed sessions (participant_id, recording_day), e.g. split_files/gsr_excluded_sessions.csv")
    ap.add_argument("--exclude-scope", choices=["skin", "all"], default="skin", help="skin: only skin curves of those sessions become missing; all: drop all their trials")
    ap.add_argument("--demo", action="store_true", help="run on synthetic data in the same format")
    ap.add_argument("--fast", action="store_true", help="few permutations (for testing only)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.demo:
        demo = out / "demo_data"
        make_demo(demo)
        args.features, args.labels, args.split = demo / "feature_table", demo / "labels_train.csv", demo / "participants.csv"
    n_perm, n_boot, n_shuf = (200, 100, 100) if args.fast else (5000, 2000, 1000)

    X, meta, names = load(args.features, args.labels, args.split, args.exclude_sessions, args.exclude_scope)
    X = preprocess(X, meta)
    M, ids = a1(X, meta, names, out, n_perm, n_boot)
    a2(M, names, out)
    for target in ["rating_arousal", "rating_valence"]:        # arousal = main, valence = secondary
        a3(X, meta, names, target, out, n_shuf, n_boot)


if __name__ == "__main__":
    main()
