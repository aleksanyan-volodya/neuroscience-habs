"""
B7: do people report what the video is supposed to make them feel? (discovery participants, exploratory)

Labels part (no physiology). Agreement between the first self-reported emotion (self_reported_emotion_1) and
  - expected_emotion_label (personalised for expected_emotion_source == "emotinder", the default label otherwise),
  - default_emotion_label (the predefined emotion of the video).
Reported: overall, per emotion (share of trials with that label where the person reports it), and for personalised (emotinder)
against default videos. Intervals: participants resampled (2,000), because trials of one person are not independent.
"Chance" = the agreement expected if the person's reports were unrelated to the labels of their own trials (reports shuffled
within the person, which keeps each person's habits of choosing some emotions more often; computed exactly, no shuffling).
This chance is conservative: people choose videos they like and report what they usually feel.
Cohorts without self-reports are listed (cohort 1 has none) and left out of this part.

Physiology part (uses the ratings only, here "the deviation"): on trials where the self-report disagrees with the expected label,
is the person's deviation from the crowd larger?
  deviation = own z-scored rating minus the mean z-scored rating of the OTHER participants of the same video (at least 3 others).
  Statistics (arousal and valence): mean |deviation| on disagreeing minus agreeing trials, and the same for the signed deviation.
  Both are computed after removing the participant's mean and the mean of the expected emotion (so that emotion mix and
  rating style do not produce the difference). Null: the agree/disagree flag shuffled among the trials of the same participant and
  expected emotion (1,000). Because that centring is additive, the shuffled differences are not centred at 0; the reported
  difference is the observed one minus the mean of the shuffles (difference_raw is kept), the p value compares it with the centred
  shuffles, and the interval (participants resampled) is shifted by the same amount. (Version 1 of this script compared the raw
  difference with the uncentred shuffles; one result changed.)
  "Better predicted" (the second half of the TODO line) is not computed: the B4 deviation prediction is at chance (G2), so there is
  nothing to compare.

READING RULE, written before the run
  Labels: agreement is "above chance" if the interval of (agreement - chance) is above 0. Report the number, not a verdict.
  Personalised against default: difference in agreement (expected label, emotinder minus default) with its interval; if the
  interval includes 0, "no difference detectable". The two kinds of videos differ in
  how they were chosen, so a difference is reported, not attributed to personalisation (see the report). The expected label of
  default-source trials is not always the default label (agreement with the report differs slightly), so both references are given.
  Deviation: "larger on disagreeing trials" if the interval of the |deviation| difference excludes 0 AND the shuffled p < 0.05;
  otherwise "none detectable", stating the interval. Four contrasts (2 targets x 2 statistics), exploratory,
  discovery only.

Run from the repository root:
    python step_b7.py                      # labels and split files only
    python step_b7.py --reference default  # same, with default_emotion_label as the reference
    python step_b7.py --demo               # synthetic test
Output: results/stepB7/ b7_agreement_overall.csv, b7_agreement_by_emotion.csv, b7_agreement_by_source.csv,
        b7_deviation.csv, b7_cohorts.csv, b7_summary.json, b7_agreement.png/.pdf
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 0
MIN_OTHER = 3
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def norm(s):
    return s.astype("string").str.strip().str.lower()


# ---------------------------------------------------------------- data
def load(labels_csv, split_csv):
    lab = pd.read_csv(labels_csv, na_values=["TESTSUBJECT"])
    split = pd.read_csv(split_csv)
    disc = set(split.loc[split["group"] == "discovery", "participant_id"])
    lab = lab[lab["participant_id"].isin(disc)].copy()
    if "cohort" not in lab.columns:
        lab = lab.merge(split[["participant_id", "cohort"]], on="participant_id", how="left")
    for c in ("self_reported_emotion_1", "default_emotion_label", "expected_emotion_label", "expected_emotion_source"):
        lab[c] = norm(lab[c])
    return lab


def cohort_table(lab):
    g = lab.groupby("cohort")
    t = pd.DataFrame({"participants": g["participant_id"].nunique(), "trials": g.size(),
                      "with_self_report": g["self_reported_emotion_1"].apply(lambda s: int(s.notna().sum()))})
    t["share_with_self_report"] = t["with_self_report"] / t["trials"]
    return t.reset_index()


# ---------------------------------------------------------------- agreement
def per_person_counts(df, ref, ids):
    """For each participant in ids: n trials, matches, and the exact expected matches if reports were shuffled within the person."""
    n, k, c = [], [], []
    groups = {p: g for p, g in df.groupby("participant_id")}
    for p in ids:
        g = groups.get(p)
        if g is None or len(g) == 0:
            n.append(0); k.append(0); c.append(0.0)
            continue
        a, b = g[ref].to_numpy(), g["self_reported_emotion_1"].to_numpy()
        n.append(len(g))
        k.append(int((a == b).sum()))
        la = pd.Series(a).value_counts()
        sb = pd.Series(b).value_counts()
        c.append(float(sum(la[e] * sb.get(e, 0) for e in la.index) / len(g)))
    return np.array(n), np.array(k), np.array(c)


def boot_rates(n, k, c, n_boot, rng):
    m = len(n)
    out = []
    for _ in range(n_boot):
        i = rng.integers(0, m, m)
        N = n[i].sum()
        out.append((k[i].sum() / N, c[i].sum() / N) if N > 0 else (np.nan, np.nan))
    return np.array(out)


def agreement_row(df, ref, n_boot, rng, label):
    ids = np.array(sorted(df["participant_id"].unique()))
    n, k, c = per_person_counts(df, ref, ids)
    N = n.sum()
    if N == 0:
        return None
    boots = boot_rates(n, k, c, n_boot, rng)
    obs, ch = k.sum() / N, c.sum() / N
    ex = boots[:, 0] - boots[:, 1]
    return dict(group=label, reference=ref, n_trials=int(N), n_participants=int((n > 0).sum()), agreement=obs,
                agreement_low=float(np.nanpercentile(boots[:, 0], 2.5)), agreement_high=float(np.nanpercentile(boots[:, 0], 97.5)),
                chance=ch, excess=obs - ch, excess_low=float(np.nanpercentile(ex, 2.5)), excess_high=float(np.nanpercentile(ex, 97.5)))


def by_emotion(df, ref, n_boot, rng, min_trials=30):
    rows = []
    base = df["self_reported_emotion_1"].value_counts(normalize=True)
    for e in sorted(df[ref].dropna().unique()):
        sub = df[df[ref] == e]
        if len(sub) < min_trials:
            continue
        ids = np.array(sorted(sub["participant_id"].unique()))
        hit = sub.assign(h=(sub["self_reported_emotion_1"] == e).astype(float)).groupby("participant_id")["h"].agg(["sum", "count"])
        s, nn = hit.loc[ids, "sum"].to_numpy(), hit.loc[ids, "count"].to_numpy()
        boots = []
        for _ in range(n_boot):
            i = rng.integers(0, len(ids), len(ids))
            boots.append(s[i].sum() / nn[i].sum())
        rows.append(dict(emotion=e, reference=ref, n_trials=int(len(sub)), n_participants=len(ids), share_reported=s.sum() / nn.sum(),
                         low=float(np.percentile(boots, 2.5)), high=float(np.percentile(boots, 97.5)),
                         base_rate_of_reporting_it=float(base.get(e, 0.0))))
    return pd.DataFrame(rows).sort_values("share_reported", ascending=False)


def source_difference(df, ref, n_boot, rng):
    """Agreement of the reference with the report: emotinder minus default videos (all participants resampled together)."""
    ids = np.array(sorted(df["participant_id"].unique()))
    parts = {}
    for s in ("emotinder", "default"):
        sub = df[df["expected_emotion_source"] == s]
        n, k, _ = per_person_counts(sub, ref, ids)
        parts[s] = (n, k)
    if min(parts["emotinder"][0].sum(), parts["default"][0].sum()) == 0:
        return None
    def stat(i):
        r = []
        for s in ("emotinder", "default"):
            n, k = parts[s]
            r.append(k[i].sum() / n[i].sum() if n[i].sum() > 0 else np.nan)
        return r[0] - r[1]
    obs = stat(np.arange(len(ids)))
    boots = np.array([stat(rng.integers(0, len(ids), len(ids))) for _ in range(n_boot)])
    return dict(reference=ref, difference=obs, low=float(np.nanpercentile(boots, 2.5)), high=float(np.nanpercentile(boots, 97.5)))


# ---------------------------------------------------------------- deviation on disagreeing trials
def zscore(d, col):
    g = d.groupby("participant_id")[col]
    sd = g.transform("std")
    return (d[col] - g.transform("mean")) / sd.where(sd > 0)


def deviation(d, col):
    """Own z-scored rating minus the mean of the other participants on the same video (NaN if fewer than MIN_OTHER others)."""
    z = zscore(d, col)
    df = pd.DataFrame({"pid": d["participant_id"].to_numpy(), "video": d["video"].astype(str).to_numpy(), "v": z.to_numpy()})
    ok = df["v"].notna()
    df["s"] = df["v"].where(ok, 0.0)
    df["c"] = ok.astype(float)
    tot = df.groupby("video")[["s", "c"]].transform("sum")
    own = df.groupby(["pid", "video"])[["s", "c"]].transform("sum")
    n_other = tot["c"] - own["c"]
    crowd = (tot["s"] - own["s"]) / n_other.where(n_other >= MIN_OTHER)
    return (df["v"] - crowd).to_numpy()


def residualise(y, pid, emo, iters=20):
    """Remove participant means and expected-emotion means (alternating projections, additive)."""
    r = y.copy()
    ok = np.isfinite(r)
    for _ in range(iters):
        for g in (pid, emo):
            m = pd.Series(np.where(ok, r, np.nan)).groupby(g).transform("mean").to_numpy()
            r = r - np.nan_to_num(m)
    return np.where(ok, r, np.nan)


def contrast_rows(d, flag, n_boot, n_null, rng):
    """flag: 1 = disagrees with the reference, 0 = agrees. Returns one row per (target, statistic)."""
    pid = d["participant_id"].to_numpy()
    emo = d["_ref"].astype(str).to_numpy()
    rows = []
    ids = np.array(sorted(set(pid)))
    idx_by = {p: np.where(pid == p)[0] for p in ids}
    for col, tname in (("rating_arousal", "arousal"), ("rating_valence", "valence")):
        dev = deviation(d, col)
        for sname, y in (("abs_deviation", np.abs(dev)), ("signed_deviation", dev)):
            ok = np.isfinite(y)
            r = residualise(np.where(ok, y, np.nan), pid, emo)
            ok = np.isfinite(r)

            def stat(sel):
                a, b = sel & ok & (flag == 1), sel & ok & (flag == 0)
                return r[a].mean() - r[b].mean() if a.any() and b.any() else np.nan

            allsel = np.ones(len(r), bool)
            obs = stat(allsel)
            boots = []
            for _ in range(n_boot):
                pick = rng.integers(0, len(ids), len(ids))
                ii = np.concatenate([idx_by[ids[j]] for j in pick])
                a, b = ok[ii] & (flag[ii] == 1), ok[ii] & (flag[ii] == 0)
                boots.append(r[ii][a].mean() - r[ii][b].mean() if a.any() and b.any() else np.nan)
            # null: shuffle the flag among trials of the same participant and expected emotion
            keys = pd.Series(pid.astype(str) + "|" + emo)
            cells = [np.asarray(v) for v in keys.groupby(keys).indices.values()]
            nulls = []
            for _ in range(n_null):
                f2 = flag.copy()
                for c_ in cells:
                    if len(c_) > 1:
                        f2[c_] = rng.permutation(flag[c_])
                a, b = ok & (f2 == 1), ok & (f2 == 0)
                nulls.append(r[a].mean() - r[b].mean())
            nulls = np.array(nulls)
            # The additive centring leaves cell means (participant x emotion) that are not zero, so the shuffled difference is
            # not centred at 0. Report the difference adjusted by the mean of the shuffles, and test it against the centred null.
            nm = float(np.mean(nulls))
            adj = obs - nm
            p = (1 + np.sum(np.abs(nulls - nm) >= abs(adj))) / (1 + len(nulls))
            low, high = np.nanpercentile(boots, [2.5, 97.5]) - nm
            larger = "larger on disagreeing trials" if (low > 0 and p < 0.05) else ("smaller on disagreeing trials" if (high < 0 and p < 0.05) else "none detectable")
            rows.append(dict(target=tname, statistic=sname, n_disagree=int((ok & (flag == 1)).sum()), n_agree=int((ok & (flag == 0)).sum()),
                             n_participants=len(ids), difference_raw=obs, shuffle_mean=nm, difference=adj, low=float(low), high=float(high),
                             null_low=float(np.percentile(nulls, 2.5)) - nm, null_high=float(np.percentile(nulls, 97.5)) - nm, p=float(p),
                             verdict=larger))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figure
def figure(emo, ov, dev, out, ref):
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axs[0]
    if len(emo):
        y = np.arange(len(emo))
        ax.errorbar(emo["share_reported"], y, xerr=[emo["share_reported"] - emo["low"], emo["high"] - emo["share_reported"]], fmt="o", c=BLUE,
                    ms=5, mec="white", mew=0.8, lw=1.4, label=f"reported when the {ref} label is this emotion")
        ax.plot(emo["base_rate_of_reporting_it"], y, "s", c=ORANGE, ms=5, mec="white", mew=0.8, label="reported on any trial (base rate)")
        ax.set_yticks(y)
        ax.set_yticklabels([f"{e} (n = {n})" for e, n in zip(emo["emotion"], emo["n_trials"])], fontsize=8, color=INK)
        ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of trials where the first self-report is that emotion (95% interval over participants)", fontsize=7, color=INK2)
    ax.set_title(f"B7, agreement with the {ref} label by emotion" + (f"; overall {ov['agreement']:.2f}, chance {ov['chance']:.2f}" if ov is not None else ""),
                 fontsize=9, color=INK, loc="left")
    ax = axs[1]
    y = np.arange(len(dev))
    ax.errorbar(dev["difference"], y, xerr=[dev["difference"] - dev["low"], dev["high"] - dev["difference"]], fmt="o", c=BLUE, ms=5, mec="white",
                mew=0.8, lw=1.4)
    ax.axvline(0, c=INK2, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{t}, {s.replace('_', ' ')}" for t, s in zip(dev["target"], dev["statistic"])], fontsize=8, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("difference: disagreeing minus agreeing trials (SD of rating; 95% interval over participants)", fontsize=7, color=INK2)
    ax.set_title("deviation from the crowd when the report disagrees with the label", fontsize=9, color=INK, loc="left")
    for a in axs:
        a.grid(axis="x", c=GRID, lw=0.6)
        a.set_axisbelow(True)
        for s_ in ("top", "right"):
            a.spines[s_].set_visible(False)
        a.tick_params(colors=INK2, labelsize=8)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "b7_agreement.png", dpi=200)
    fig.savefig(out / "b7_agreement.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- demo
def make_demo(folder, n_part=70, n_trials=50, dev_effect=0.0, seed=1):
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    emos = ["joy", "sadness", "fear", "anger", "calm", "disgust"]
    n_videos = 60
    video_emo = rng.choice(emos, n_videos)
    video_ar = rng.normal(0, 1, n_videos)
    rows, split = [], []
    for p in range(n_part):
        pid = f"P{p:03d}"
        cohort = 1 if p < 10 else 2 + p % 2
        split.append(dict(participant_id=pid, cohort=cohort, group="discovery"))
        style = rng.normal(0, 0.5)
        for k in range(n_trials):
            v = rng.integers(0, n_videos)
            src = "emotinder" if rng.random() < 0.5 else "default"
            default = video_emo[v]
            expected = default if src == "default" else (default if rng.random() < 0.6 else rng.choice(emos))
            agree = rng.random() < (0.55 if src == "emotinder" else 0.45)
            sr = expected if agree else rng.choice(emos)
            agree_flag = sr == expected
            dev = rng.normal(0, 0.8) * (1 if agree_flag else 1 + dev_effect)
            rows.append(dict(participant_id=pid, start_marker=k, video=f"v{v}", cohort=cohort,
                             rating_arousal=5 + style + video_ar[v] + dev, rating_valence=5 + rng.normal(0, 1) + 0.5 * dev,
                             self_reported_emotion_1=(np.nan if cohort == 1 else sr), default_emotion_label=default,
                             expected_emotion_label=expected, expected_emotion_source=src))
    pd.DataFrame(rows).to_csv(folder / "labels_train.csv", index=False)
    pd.DataFrame(split).to_csv(folder / "participants.csv", index=False)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/labels_train.csv")
    ap.add_argument("--split", default="split_files/participants.csv")
    ap.add_argument("--out", default="results/stepB7")
    ap.add_argument("--reference", choices=["expected", "default"], default="expected",
                    help="label compared with the first self-report in the deviation part and the figure")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--demo-dev-effect", type=float, default=0.0, help="demo only: relative increase of the deviation on disagreeing trials")
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.demo:
        demo = out / "demo_data"
        make_demo(demo, dev_effect=args.demo_dev_effect)
        args.labels, args.split = demo / "labels_train.csv", demo / "participants.csv"
    n_boot, n_null = (200, 200) if args.fast else (2000, 1000)
    rng = np.random.default_rng(SEED)
    pd.set_option("display.width", 220)

    lab = load(args.labels, args.split)
    coh = cohort_table(lab)
    coh.to_csv(out / "b7_cohorts.csv", index=False)
    print("\nSelf-reports per cohort (discovery):")
    print(coh.to_string(index=False))
    has = lab[lab["self_reported_emotion_1"].notna() & lab["expected_emotion_label"].notna() & lab["default_emotion_label"].notna()].copy()
    print(f"\n{len(has)} trials from {has['participant_id'].nunique()} participants with a self-report and both labels "
          f"(of {len(lab)} trials, {lab['participant_id'].nunique()} participants)")
    missing = sorted(set(has["default_emotion_label"].dropna()) - set(has["self_reported_emotion_1"].dropna()))
    if missing:
        print("labels never reported (check the vocabulary):", missing)

    # labels part
    ov_rows = []
    for ref in ("expected_emotion_label", "default_emotion_label"):
        for name, sub in (("all", has), ("emotinder", has[has["expected_emotion_source"] == "emotinder"]),
                          ("default", has[has["expected_emotion_source"] == "default"])):
            row = agreement_row(sub, ref, n_boot, rng, name) if len(sub) else None
            if row:
                ov_rows.append(row)
    ov = pd.DataFrame(ov_rows)
    ov.to_csv(out / "b7_agreement_overall.csv", index=False)
    print("\nAgreement with the first self-report:")
    print(ov[["reference", "group", "n_trials", "n_participants", "agreement", "agreement_low", "agreement_high", "chance", "excess",
              "excess_low", "excess_high"]].round(3).to_string(index=False))

    ref_col = "expected_emotion_label" if args.reference == "expected" else "default_emotion_label"
    emo_tab = by_emotion(has, ref_col, n_boot, rng)
    emo_tab.to_csv(out / "b7_agreement_by_emotion.csv", index=False)
    print(f"\nPer emotion ({args.reference} label):")
    print(emo_tab.round(3).to_string(index=False))

    src_rows = [r for r in (source_difference(has, ref, n_boot, rng) for ref in ("expected_emotion_label", "default_emotion_label")) if r]
    src = pd.DataFrame(src_rows)
    src.to_csv(out / "b7_agreement_by_source.csv", index=False)
    print("\nAgreement, emotinder minus default videos:")
    print(src.round(3).to_string(index=False))

    # physiology part (ratings only)
    d = has.copy()
    d["_ref"] = d[ref_col]
    flag = (d["self_reported_emotion_1"] != d[ref_col]).astype(int).to_numpy()
    d = d.reset_index(drop=True)
    dev = contrast_rows(d, flag, n_boot, n_null, rng)
    dev.to_csv(out / "b7_deviation.csv", index=False)
    print(f"\nDeviation from the crowd, disagreeing minus agreeing trials (reference: {args.reference} label):")
    print(dev.round(3).to_string(index=False))

    ov_ref = ov[(ov["reference"] == ref_col) & (ov["group"] == "all")]
    figure(emo_tab, ov_ref.iloc[0] if len(ov_ref) else None, dev, out, args.reference)
    summary = dict(reference=args.reference,
                   agreement=ov.round(4).to_dict("records"), source_difference=src.round(4).to_dict("records"),
                   deviation=dev.round(4).to_dict("records"))
    json.dump(summary, open(out / "b7_summary.json", "w"), indent=1, default=str)
    print(f"\nFiles in {out}")


if __name__ == "__main__":
    main()
