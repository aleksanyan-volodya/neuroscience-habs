"""
B6: Personalisation curve.

For an unseen participant, k of their own first trials (k = 0, 5, 10, 20) are used for calibration and the model is
tested on their LATER trials. The unit is a session = one participant on one recording day: calibration is the first k
trials of the day and the test trials are that day's trials from the 21st on, the same for every k so the lines can be
compared. A participant with two days gives two sessions (people's signal levels change between days, so calibrating on one
day and testing on another is B8, not B6). Raw ratings (arousal main, valence secondary).

Three models, all built on the crowd rating of the video (mean raw rating of the training participants who saw it;
a video needs at least 20 training raters, as in B1; trials on other videos are not scored):
  1 style only         crowd rating + this person's mean offset on the k calibration trials. No physiology.
  2 generic physiology crowd rating + the part of the person's deviation that physiology predicts (a ridge trained on
                       other people, target = own rating minus crowd rating, leave-the-person-out crowd) + the offset
                       of this model on the k calibration trials.
  3 personal physiology model 2 + a small person-specific ridge learnt on the k calibration trials, on what model 2
                       still gets wrong (penalty chosen by leave-one-out inside the k trials, allowed to shrink to ~0).
How to read it: gap 1 -> 2 = what physiology adds; gap 2 -> 3 = what personalising the physiology adds. Without
line 1, "personalisation works" would be empty, because the rating style alone already helps a lot.

Physiology features: the four main signals (EEG alpha occipital, heart rate, breathing rate, skin fast), window means
early (1-3 s) and late (3-10 s) = 8 features. Calibration-only standardisation: the test person's features are
z-scored with the mean and SD of their k calibration trials only (never the whole day). Training participants are
z-scored within participant-day, as in A4. The SD is shrunk towards the typical within-person SD of the training participants
(as if 20 more trials), because an SD from 5 trials is too unstable, and z-scores are clipped at +-5. For k = 0 there are no
calibration trials, so the test person is standardised with the pooled mean of the training trials and the typical SD. Skin features are set to missing for participants with
a flat GSR sensor (--flat-gsr-us, as in A5; 0 turns this off).

Folds: the same five participant folds as A4. Metrics: pooled R2 and MAE over all test trials, and the
within-participant correlation. NOTE: adding a constant per person cannot change a within-participant correlation, so
the offset in models 1-3 shows up only in pooled R2 and MAE. The correlation of model 1 does not depend on k.
Chance: the link between physiology and ratings is broken by shuffling the physiology rows within each
participant-day (all participants), and the gains are recomputed (the ridge penalty of each fold is kept from the real run).

READING RULE, written before any result:
  - Physiology adds something if the gain 2 - 1 (pooled R2) has an interval above 0 and is above the shuffled band.
  - Personalising adds something if the gain 3 - 2 has an interval above 0 and is above the shuffled band.
  - Otherwise the result is "no detectable gain". Expected from B4: the deviation is at chance, so gain 2 - 1 near 0.
Intervals are participant resamples. B6 is a Must for step B, not one of the 7 main tests.

Run from the repository root:
    python step_b6.py
Quick pipeline test (few resamples and shuffles):
    python step_b6.py --fast
Test on synthetic data:
    python step_b6.py --demo --fast
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import GridSearchCV, GroupKFold

import step_a
import step_a4
import step_a5
from splits import participant_folds

SEED = 0
KS = [0, 5, 10, 20]
K_MAX = max(KS)
MIN_TEST = 10                 # test trials needed per participant
MIN_RATERS = 20               # training raters needed per video
EARLY, LATE = (1.0, 3.0), (3.0, 10.0)
PERSONAL_ALPHAS = np.logspace(1, 6, 6)       # never below 10: with 5-20 trials a weak penalty overfits
SHRINK_M = 20                 # the calibration SD counts as k trials, shrunk towards the typical SD as if 20 more trials
CLIP = 5.0                    # z-scores are clipped at +-5
MODELS = ["style_only", "generic_physiology", "personal_physiology"]
TARGETS = [("rating_arousal", "arousal (main)"), ("rating_valence", "valence (secondary)")]
COMPARISONS = [("generic_physiology", "style_only"), ("personal_physiology", "generic_physiology")]


# ---------------------------------------------------------------- features
def prepare(X, meta, names, flat_ids):
    """Raw window features (trial x 8) for the four main signals, aligned with meta."""
    d = meta.reset_index(drop=True).copy()
    cols, fnames = [], []
    for s in step_a.MAIN:
        if s not in names:
            continue
        c = names.index(s)
        for w, win in (("early", EARLY), ("late", LATE)):
            idx = step_a4.window_indices(*win)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                v = np.nanmean(X[:, idx, c], axis=1)
            if s == "skin_fast":
                v = np.where(d["participant_id"].isin(flat_ids), np.nan, v)
            cols.append(v)
            fnames.append(f"{s}_{w}")
    return d, np.column_stack(cols), fnames


def zscore_by_group(F, groups):
    Z = np.full_like(F, np.nan)
    for g in pd.unique(groups):
        m = groups == g
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mu, sd = np.nanmean(F[m], 0), np.nanstd(F[m], 0)
        Z[m] = (F[m] - mu) / np.where(sd > 0, sd, np.nan)
    return Z


def standardise(F, mu, sd):
    return np.clip(np.nan_to_num((F - mu) / np.where(sd > 0, sd, np.nan), nan=0.0), -CLIP, CLIP)


def calibration_scale(Fcal, sd_pop, k):
    """SD from k calibration trials, shrunk towards the typical within-person SD of the training participants."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        var = np.nanvar(Fcal, 0)
    var = np.where(np.isfinite(var), var, 0.0)
    return np.sqrt((k * var + SHRINK_M * sd_pop ** 2) / (k + SHRINK_M))


def personal_correction(Zcal, e, Zt):
    """Small person-specific ridge on what model 2 still gets wrong, penalty by leave-one-out inside the k trials."""
    if len(e) < 5 or not np.any(Zcal):
        return np.zeros(len(Zt))
    return RidgeCV(alphas=PERSONAL_ALPHAS, fit_intercept=False).fit(Zcal, e).predict(Zt)


# ---------------------------------------------------------------- the pipeline (one pass over the five folds)
def record(p, k, model, yt, pred):
    r = np.corrcoef(yt, pred)[0, 1] if len(yt) > 2 and yt.std() > 0 and pred.std() > 0 else np.nan
    return dict(participant=p, k=k, model=model, n=len(yt), sse=float(((yt - pred) ** 2).sum()),
                sae=float(np.abs(yt - pred).sum()), sy=float(yt.sum()), syy=float((yt ** 2).sum()), r=r)


def pipeline(d, F, target, fold, alphas=None):
    pids, y, vid = d["participant_id"].to_numpy(), d[target].to_numpy(float), d["video"].to_numpy()
    pos, pday = d["pos"].to_numpy(), d["pday"].to_numpy()
    Zday = np.clip(np.nan_to_num(zscore_by_group(F, pday), nan=0.0), -CLIP, CLIP)
    pv = d.groupby(["participant_id", "video"])[target].mean()                  # each participant counts once per video
    rpv = pv.reindex(pd.MultiIndex.from_arrays([pids, vid])).to_numpy()
    folds = fold.reindex(pids).to_numpy()
    rows, chosen = [], {}
    for f in np.unique(folds):
        test_rows = folds == f
        train = ~test_rows
        train_ids = np.unique(pids[train])
        pv_tr = pv[pv.index.get_level_values(0).isin(train_ids)]
        S, n = pv_tr.groupby(level=1).sum(), pv_tr.groupby(level=1).count()
        Sv, nv = S.reindex(vid).to_numpy(), n.reindex(vid).to_numpy()
        grand = float(np.mean(y[train]))
        has = nv >= MIN_RATERS
        crowd = np.where(has, Sv / nv, grand)                                      # fallback only for calibration trials
        ok = train & ((nv - 1) >= MIN_RATERS)
        dev = y - (Sv - rpv) / (nv - 1)                                            # crowd without the person's own rating
        if alphas is not None and f in alphas:
            alpha = alphas[f]
        else:
            alpha = GridSearchCV(Ridge(), {"alpha": step_a4.ALPHAS}, cv=GroupKFold(n_splits=step_a4.N_INNER_FOLDS),
                                 scoring="neg_mean_squared_error", n_jobs=-1).fit(Zday[ok], dev[ok], groups=pids[ok]
                                                                                   ).best_params_["alpha"]
        chosen[f] = alpha
        model = Ridge(alpha=alpha).fit(Zday[ok], dev[ok])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mu_all = np.nanmean(F[train], 0)
        sds = pd.DataFrame(F[train]).groupby(pday[train]).std(ddof=0)
        sd_pop = np.sqrt((sds ** 2).mean()).to_numpy()                             # typical within-person SD

        for sess in pd.unique(pday[test_rows]):                                   # one participant on one recording day
            idx = np.flatnonzero(pday == sess)
            idx = idx[np.argsort(pos[idx])]
            p = pids[idx[0]]
            test = idx[(pos[idx] >= K_MAX) & has[idx]]
            if len(test) < MIN_TEST:
                continue
            yt, ct, Ft = y[test], crowd[test], F[test]
            rows.append(record(p, -1, "mean_baseline", yt, np.full(len(yt), grand)))
            rows.append(record(p, -1, "participant_mean_oracle", yt, np.full(len(yt), yt.mean())))
            for k in KS:
                cal = idx[:k]
                if k == 0:
                    mu, sd = mu_all, sd_pop
                else:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        mu = np.nanmean(F[cal], 0)
                    sd = calibration_scale(F[cal], sd_pop, k)
                Zt = standardise(Ft, mu, sd)
                dev_t = model.predict(Zt)
                pred1 = ct + (np.mean(y[cal] - crowd[cal]) if k else 0.0)
                if k:
                    Zc = standardise(F[cal], mu, sd)
                    base_c = crowd[cal] + model.predict(Zc)
                    shift2 = float(np.mean(y[cal] - base_c))
                    pred2 = ct + dev_t + shift2
                    pred3 = pred2 + personal_correction(Zc, y[cal] - base_c - shift2, Zt)
                else:
                    pred2 = pred3 = ct + dev_t
                rows.append(record(p, k, "style_only", yt, pred1))
                rows.append(record(p, k, "generic_physiology", yt, pred2))
                rows.append(record(p, k, "personal_physiology", yt, pred3))
    return pd.DataFrame(rows), chosen


# ---------------------------------------------------------------- scores and intervals
def stat_arrays(rec):
    """One row per participant: sessions (days) of the same participant are added up (r: mean over the sessions)."""
    parts = sorted(rec["participant"].unique())
    arrays = {}
    for (k, m), g in rec.groupby(["k", "model"]):
        agg = g.groupby("participant").agg(n=("n", "sum"), sse=("sse", "sum"), sae=("sae", "sum"), sy=("sy", "sum"),
                                           syy=("syy", "sum"), r=("r", "mean"))
        arrays[(k, m)] = agg.reindex(parts).to_numpy(float)
    return parts, arrays


def metrics(a, w):
    n = (w * a[:, 0]).sum()
    sy, syy = (w * a[:, 3]).sum(), (w * a[:, 4]).sum()
    r2 = 1 - (w * a[:, 1]).sum() / (syy - sy ** 2 / n)
    ok = np.isfinite(a[:, 5]) & (w > 0)
    return np.array([r2, (w[ok] * a[ok, 5]).sum() / w[ok].sum(), (w * a[:, 2]).sum() / n])     # R2, r_within, MAE


def scores_table(arrays, n_boot):
    rng = np.random.default_rng(SEED)
    P = next(iter(arrays.values())).shape[0]
    W = [np.bincount(rng.integers(0, P, P), minlength=P).astype(float) for _ in range(n_boot)]
    ones = np.ones(P)
    rows, diffs = [], []
    for (k, m), a in arrays.items():
        point = metrics(a, ones)
        boots = np.array([metrics(a, w) for w in W])
        lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
        rows.append(dict(k=k, model=m, n_participants=P, n_test_trials=int(a[:, 0].sum()),
                         r2=point[0], r2_low=lo[0], r2_high=hi[0], r_within=point[1], r_within_low=lo[1], r_within_high=hi[1],
                         mae=point[2], mae_low=lo[2], mae_high=hi[2]))
    for k in KS:
        for top, bottom in COMPARISONS:
            a, b = arrays[(k, top)], arrays[(k, bottom)]
            point = metrics(a, ones) - metrics(b, ones)
            boots = np.array([metrics(a, w) - metrics(b, w) for w in W])
            lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
            diffs.append(dict(k=k, comparison=f"{top} - {bottom}", r2_gain=point[0], r2_low=lo[0], r2_high=hi[0],
                              r_within_gain=point[1], r_within_low=lo[1], r_within_high=hi[1]))
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def shuffled_gains(d, F, target, fold, alphas, n_shuf):
    """Break the physiology-rating link by shuffling feature rows within each participant-day, recompute the gains."""
    groups = [np.flatnonzero(d["pday"].to_numpy() == g) for g in pd.unique(d["pday"])]
    rows = []
    for s in range(n_shuf):
        rng = np.random.default_rng(SEED + 1 + s)
        Fs = F.copy()
        for idx in groups:
            Fs[idx] = F[rng.permutation(idx)]
        rec, _ = pipeline(d, Fs, target, fold, alphas)
        _, arrays = stat_arrays(rec)
        ones = np.ones(next(iter(arrays.values())).shape[0])
        for k in KS:
            m = {name: metrics(arrays[(k, name)], ones) for name in MODELS}
            for top, bottom in COMPARISONS:
                g = m[top] - m[bottom]
                rows.append(dict(shuffle=s, k=k, comparison=f"{top} - {bottom}", r2_gain=g[0], r_within_gain=g[1]))
    return pd.DataFrame(rows)


def add_null(diffs, null):
    out = diffs.copy()
    lo, hi, p = [], [], []
    for _, r in out.iterrows():
        v = null[(null["k"] == r["k"]) & (null["comparison"] == r["comparison"])]["r2_gain"].to_numpy()
        lo.append(np.percentile(v, 2.5))
        hi.append(np.percentile(v, 97.5))
        p.append((1 + (v >= r["r2_gain"]).sum()) / (1 + len(v)))
    out["r2_null_low"], out["r2_null_high"], out["r2_p"] = lo, hi, p
    return out


# ---------------------------------------------------------------- figures
def figures(tables, out):
    colours = dict(style_only="tab:gray", generic_physiology="tab:blue", personal_physiology="tab:red")
    fig, axs = plt.subplots(len(tables), 2, figsize=(9, 3.4 * len(tables)), squeeze=False)
    for row, (tname, (scores, diffs)) in zip(axs, tables.items()):
        for ax, (col, label) in zip(row, [("r2", "pooled R2"), ("r_within", "within-participant r")]):
            for i, m in enumerate(MODELS):
                s = scores[(scores["model"] == m) & (scores["k"] >= 0)].sort_values("k")
                x = np.arange(len(KS)) + (i - 1) * 0.08
                ax.errorbar(x, s[col], yerr=[s[col] - s[f"{col}_low"], s[f"{col}_high"] - s[col]], fmt="o-", ms=4,
                            c=colours[m], capsize=2, lw=1, label=m.replace("_", " "))
            if col == "r2":
                ora = scores[scores["model"] == "participant_mean_oracle"]
                if len(ora):
                    ax.axhline(ora["r2"].iloc[0], c="k", ls=":", lw=0.8)
                    ax.text(0.02, ora["r2"].iloc[0], " oracle: person's own mean", fontsize=7, va="bottom", transform=ax.get_yaxis_transform())
            ax.set_xticks(range(len(KS)))
            ax.set_xticklabels(KS)
            ax.set(xlabel="k calibration trials", ylabel=label, title=f"{tname}: {label}")
        row[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "b6_curves.png", dpi=200)
    fig.savefig(out / "b6_curves.pdf")
    plt.close(fig)

    fig, axs = plt.subplots(len(tables), 1, figsize=(6.5, 3.2 * len(tables)), squeeze=False)
    for ax, (tname, (scores, diffs)) in zip(axs[:, 0], tables.items()):
        for i, (top, bottom) in enumerate(COMPARISONS):
            s = diffs[diffs["comparison"] == f"{top} - {bottom}"].sort_values("k")
            x = np.arange(len(KS)) + (i - 0.5) * 0.25
            for xi, (_, r) in zip(x, s.iterrows()):
                ax.fill_between([xi - 0.1, xi + 0.1], r["r2_null_low"], r["r2_null_high"], color="grey", alpha=0.3)
            ax.errorbar(x, s["r2_gain"], yerr=[s["r2_gain"] - s["r2_low"], s["r2_high"] - s["r2_gain"]], fmt="o", capsize=3,
                        c=["tab:blue", "tab:red"][i], label=f"{top.replace('_', ' ')} minus {bottom.replace('_', ' ')}")
        ax.axhline(0, c="k", lw=0.6)
        ax.set_xticks(range(len(KS)))
        ax.set_xticklabels(KS)
        ax.set(xlabel="k calibration trials", ylabel="gain in pooled R2", title=f"{tname}: gain (grey = shuffled physiology)")
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "b6_gains.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- synthetic data
def make_demo(folder, n_part=40, n_trials=45, seed=1):
    rng = np.random.default_rng(seed)
    names = step_a.MAIN
    T = step_a.T
    late = (T >= 3) & (T <= 10)
    videos = rng.normal(0, 1.2, 30)
    folder = Path(folder)
    (folder / "feature_table").mkdir(parents=True, exist_ok=True)
    labels, split = [], []
    for p in range(n_part):
        pid, frames = f"P{p:03d}", []
        style = rng.normal(0, 1.0)
        gain = rng.normal(0.8, 0.3, len(names))
        for day in (1, 2):
            n = n_trials
            vid = rng.integers(0, 30, n)
            dev = rng.normal(0, 1, n)
            rating = np.clip(np.round(5 + videos[vid] + style + 0.7 * dev), 1, 9)
            curves = rng.normal(0, 0.6, (n, len(T), len(names))) + rng.normal(0, 1, len(names))
            for ci in range(len(names)):
                curves[:, late, ci] += gain[ci] * dev[:, None] * 0.3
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features/feature_table")
    ap.add_argument("--labels", default="data/labels_train.csv")
    ap.add_argument("--split", default="split_files/participants.csv")
    ap.add_argument("--out", default="results/stepB6")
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
    n_boot, n_shuf = (200, 5) if args.fast else (2000, 100)

    X, meta, names = step_a.load(args.features, args.labels, args.split, args.exclude_sessions, args.exclude_scope)
    flat_ids = step_a5.flat_gsr_participants(args.features, args.flat_gsr_us) if args.flat_gsr_us > 0 else set()
    d_all, F_all, fnames = prepare(X, meta, names, flat_ids)
    print("features:", fnames)
    fold = participant_folds(sorted(d_all["participant_id"].unique()), n_folds=step_a4.N_OUTER_FOLDS, seed=SEED)

    tables = {}
    pd.set_option("display.width", 220)
    for target, tname in TARGETS:
        print(f"\n========== B6: {tname} ==========")
        keep = d_all[target].notna().to_numpy()
        d, F = d_all[keep].reset_index(drop=True), F_all[keep]
        order = d.sort_values(["participant_id", "recording_day", "onset_s"], kind="stable")
        d["pos"] = np.nan                                                          # position within the recording day
        d.loc[order.index, "pos"] = order.groupby(["participant_id", "recording_day"], dropna=False).cumcount().to_numpy()

        rec, alphas = pipeline(d, F, target, fold)
        parts, arrays = stat_arrays(rec)
        print(f"{len(parts)} participants with at least one day of {K_MAX + MIN_TEST} usable trials; ridge penalties per fold: {alphas}")
        scores, diffs = scores_table(arrays, n_boot)
        null = shuffled_gains(d, F, target, fold, alphas, n_shuf)
        diffs = add_null(diffs, null)
        tag = target.replace("rating_", "")
        scores.to_csv(out / f"b6_scores_{tag}.csv", index=False)
        diffs.to_csv(out / f"b6_gains_{tag}.csv", index=False)
        null.to_csv(out / f"b6_shuffled_gains_{tag}.csv", index=False)
        tables[tname] = (scores, diffs)

        print("\nScores (95% interval over participants):")
        print(scores.round(3)[["k", "model", "n_participants", "n_test_trials", "r2", "r2_low", "r2_high", "r_within",
                               "r_within_low", "r_within_high", "mae"]].to_string(index=False))
        print("\nGains, pooled R2 and within-participant r (null = shuffled physiology):")
        print(diffs.round(3).to_string(index=False))

    figures(tables, out)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
