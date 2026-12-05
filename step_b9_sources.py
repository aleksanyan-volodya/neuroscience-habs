"""
B9, follow-up: what are the between-person differences in slope made of?

B9 version 2 found that the slope between a signal and the rating differs between people (detrended, circular null), but not any
more once the video's effect is removed. A slope that is about the video-driven part can differ between people for two reasons:
  response size    the person's body responds more (or less) to videos than the group does (the trait of A5);
  rating agreement the person's ratings follow the crowd's ratings of the same video more (or less) closely.
This script asks which of the two goes with the person's slope. Per signal and window:
  slope_i      the detrended slope r_i of B9 (feature-rating correlation of person i), turned so that the group direction is
               positive (multiplied by the sign of the mean slope).
  size_i       A5: the slope of the person's mean response curve on the group template (positive = responds like the group),
               from a5_participant_values.csv (column <signal>|size|all). Skin uses the version without flat-GSR participants.
  agreement_i  correlation, over the person's trials, between their own z-scored rating and the mean z-scored rating of the OTHER
               participants on the same video (at least 3 other trials, at least 20 trials of the person).
Reported: correlation of the slope with each, the correlation between the two (if they are close to each other they cannot be
told apart), the joint standardised regression (slope ~ size + agreement) with intervals from resampling participants, and R2.
Because r_i is noisy, R2 cannot exceed the reliability of the slope (rel_sb in B9's summary); "share" = R2 / rel_sb is a rough
share of the STABLE slope variation that the two explain.
Cross-half check, to keep the noise of size and slope apart: size from odd trials against the slope from even trials, and size from
even trials against the slope from odd trials (average of the two correlations).

READING RULE, written before running:
  - "response size": the correlation of slope with size has an interval above 0 AND the joint coefficient of size has an interval
    above 0, while the joint coefficient of agreement does not.
  - "rating agreement": the mirror image.
  - "both": both conditions hold for both.
  - "neither detectable": otherwise (interval includes 0 for both). With about 65 people intervals are about +-0.25 wide, so this
    means "not seen", not "absent".
  - An interval below 0 for size or agreement is labelled "opposite sign (check)", not read as support.
  Sixteen features (8 x 2 targets): read the pattern over features (EEG alpha early and late, valence and arousal), not one interval.
  The slope is a sum of a video part and noise; the mean slope of a feature close to 0 makes its orientation arbitrary (column
  mean_r, flagged when |mean_r| < 0.03). Exploratory, discovery only.

Run from the repository root, after step_b9.py and step_a5.py:
    python step_b9_sources.py --exclude-sessions split_files/gsr_excluded_sessions.csv
Same exclusion options as B9 and A5 (use the same ones in all three). Quick test: add --fast.
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import step_a
import step_b5
import step_b9

SEED = 0
MIN_TRIALS = 20
MIN_OTHER = 3
FLAG_MEAN_R = 0.03
TARGETS = [("rating_arousal", "arousal"), ("rating_valence", "valence")]
A5_LABEL = {"eeg_alpha_occipital": "eeg_alpha_occipital", "heart_rate": "heart_rate", "breath_rate": "breath_rate",
            "skin_fast": "skin_fast_noflat"}
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


# ---------------------------------------------------------------- statistics
def zs(v):
    sd = v.std()
    return (v - v.mean()) / sd if sd > 0 else np.full_like(v, np.nan)


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 4 and a.std() > 0 and b.std() > 0 else np.nan


def joint(r, size, align):
    """Standardised regression of the slope on size and agreement: coefficients and R2."""
    Z = np.column_stack([zs(size), zs(align)])
    y = zs(r)
    if not np.isfinite(Z).all() or not np.isfinite(y).all():
        return np.full(2, np.nan), np.nan
    beta = np.linalg.lstsq(Z, y, rcond=None)[0]
    res = y - Z @ beta
    return beta, float(1 - (res @ res) / (y @ y))


def decompose(r, size, align, r_even=None, r_odd=None, size_odd=None, size_even=None, n_boot=2000, seed=0):
    """r, size, align: one value per person (slope already oriented). Optional halves for the cross-half check."""
    rng = np.random.default_rng(seed)
    n = len(r)
    have_cross = r_even is not None and r_odd is not None and size_odd is not None and size_even is not None

    def stats(idx):
        beta, r2 = joint(r[idx], size[idx], align[idx])
        out = [corr(r[idx], size[idx]), corr(r[idx], align[idx]), corr(size[idx], align[idx]), beta[0], beta[1], r2]
        if have_cross:
            c1, c2 = corr(size_odd[idx], r_even[idx]), corr(size_even[idx], r_odd[idx])
            out.append(np.nanmean([c1, c2]) if np.isfinite([c1, c2]).any() else np.nan)
        return out

    names = ["corr_size", "corr_agree", "corr_size_agree", "beta_size", "beta_agree", "r2"] + (["corr_cross_size"] if have_cross else [])
    obs = stats(np.arange(n))
    boots = np.array([stats(rng.integers(0, n, n)) for _ in range(n_boot)])
    out = {"n_people": n}
    for k, nm in enumerate(names):
        out[nm] = obs[k]
        out[nm + "_low"] = float(np.nanpercentile(boots[:, k], 2.5))
        out[nm + "_high"] = float(np.nanpercentile(boots[:, k], 97.5))
    return out


def verdict(row):
    def state(c, b):
        if c["low"] > 0 and b["low"] > 0:
            return "support"
        if c["high"] < 0 or b["high"] < 0:
            return "opposite"
        return "none"
    s = state(dict(low=row["corr_size_low"], high=row["corr_size_high"]), dict(low=row["beta_size_low"], high=row["beta_size_high"]))
    a = state(dict(low=row["corr_agree_low"], high=row["corr_agree_high"]), dict(low=row["beta_agree_low"], high=row["beta_agree_high"]))
    if s == "support" and a == "support":
        return "both"
    if s == "support" and a != "support":
        return "response size" + (" (agreement has the opposite sign, check)" if a == "opposite" else "")
    if a == "support" and s != "support":
        return "rating agreement" + (" (size has the opposite sign, check)" if s == "opposite" else "")
    if s == "opposite" or a == "opposite":
        return "opposite sign (check)"
    return "neither detectable"


# ---------------------------------------------------------------- agreement with the crowd
def agreement(meta, col):
    """Per participant: correlation of the own z-scored rating with the leave-one-participant-out crowd of the same video."""
    d = meta.reset_index(drop=True)
    y = step_b5.zrating(d, col).to_numpy()
    pid, vid = d["participant_id"].to_numpy(), d["video"].astype(str).to_numpy()
    crowd = y - step_b9.video_remove(y, pid, vid, MIN_OTHER)
    rows = {}
    for p in np.unique(pid):
        m = (pid == p) & np.isfinite(y) & np.isfinite(crowd)
        rows[p] = corr(y[m], crowd[m]) if m.sum() >= MIN_TRIALS else np.nan
    return pd.Series(rows, name="agreement")


# ---------------------------------------------------------------- figure
def figure(tables, out):
    n = len(tables)
    fig, axs = plt.subplots(1, n, figsize=(6 * n, 4.8), squeeze=False)
    for ax, (tname, tab) in zip(axs[0], tables.items()):
        feats = list(tab["feature"])
        y = np.arange(len(feats))
        for key, off, colr, mk, lab in (("beta_size", -0.12, BLUE, "o", "response size (A5)"), ("beta_agree", 0.12, ORANGE, "s", "rating agreement with the crowd")):
            ax.errorbar(tab[key], y + off, xerr=[tab[key] - tab[key + "_low"], tab[key + "_high"] - tab[key]], fmt=mk, c=colr, ms=5,
                        mec="white", mew=0.8, lw=1.4, capsize=0, label=lab)
        ax.axvline(0, c=INK2, lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels([f.replace("_", " ") for f in feats], fontsize=8, color=INK)
        ax.invert_yaxis()
        ax.grid(axis="x", c=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.set_title(f"B9 sources, {tname}: what goes with a person's slope", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("joint standardised coefficient on the slope (95% interval over participants)", fontsize=7, color=INK2)
    h, l = axs[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "b9_sources.png", dpi=200)
    fig.savefig(out / "b9_sources.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features/feature_table")
    ap.add_argument("--labels", default="data/labels_train.csv")
    ap.add_argument("--split", default="split_files/participants.csv")
    ap.add_argument("--b9-dir", default="results/stepB9", help="output folder of step_b9.py")
    ap.add_argument("--a5-dir", default="results/stepA5", help="output folder of step_a5.py (a5_participant_values.csv)")
    ap.add_argument("--out", default="results/stepB9_sources")
    ap.add_argument("--exclude-sessions", default=None, help="the same CSV as in B9 and A5")
    ap.add_argument("--exclude-scope", choices=["skin", "all"], default="skin")
    ap.add_argument("--fast", action="store_true", help="few resamples (for testing only)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n_boot = 200 if args.fast else 2000

    slopes = pd.read_csv(Path(args.b9_dir) / "b9_participant_slopes.csv", dtype={"participant_id": str})
    size_all = pd.read_csv(Path(args.a5_dir) / "a5_participant_values.csv", dtype={"participant_id": str}).set_index("participant_id")
    _, meta, _ = step_a.load(args.features, args.labels, args.split, args.exclude_sessions, args.exclude_scope)
    meta["participant_id"] = meta["participant_id"].astype(str)

    tables, summary = {}, {}
    pd.set_option("display.width", 220)
    for col, tname in TARGETS:
        print(f"\n========== B9 sources: {tname} ==========")
        agree = agreement(meta, col)
        summ = pd.read_csv(Path(args.b9_dir) / f"b9_summary_{tname}.csv")
        rows, sentences = [], {}
        for f in summ.loc[summ["variant"] == "detrended", "feature"]:
            sig = f.rsplit("_", 1)[0]
            label = A5_LABEL.get(sig, sig)
            if f"{label}|size|all" not in size_all.columns:
                print(f"  {f}: no A5 size column '{label}|size|all', skipped")
                continue
            sl = slopes[(slopes["target"] == tname) & (slopes["variant"] == "detrended") & (slopes["feature"] == f)].set_index("participant_id")
            df = sl[["r", "r_odd", "r_even"]].join(size_all[[f"{label}|size|all", f"{label}|size|odd", f"{label}|size|even"]]).join(agree)
            df.columns = ["r", "r_odd", "r_even", "size", "size_odd", "size_even", "agreement"]
            df = df[np.isfinite(df[["r", "size", "agreement"]]).all(axis=1)]
            if len(df) < 15:
                print(f"  {f}: only {len(df)} people with all three values, skipped")
                continue
            mean_r = float(df["r"].mean())
            sgn = 1.0 if mean_r >= 0 else -1.0
            res = decompose(sgn * df["r"].to_numpy(), df["size"].to_numpy(), df["agreement"].to_numpy(),
                            r_even=sgn * df["r_even"].to_numpy(), r_odd=sgn * df["r_odd"].to_numpy(),
                            size_odd=df["size_odd"].to_numpy(), size_even=df["size_even"].to_numpy(), n_boot=n_boot, seed=SEED)
            rel_sb = summ[(summ["feature"] == f) & (summ["variant"] == "detrended")]["rel_sb"].iloc[0]
            res.update(feature=f, a5_label=label, mean_r=mean_r, orientation=int(sgn), mean_r_small=abs(mean_r) < FLAG_MEAN_R,
                       rel_sb=float(rel_sb), share_of_stable=float(res["r2"] / rel_sb) if np.isfinite(rel_sb) and rel_sb > 0.05 else np.nan)
            res["verdict"] = verdict(res)
            rows.append(res)
            flag = " [mean slope near 0: orientation arbitrary]" if res["mean_r_small"] else ""
            sentences[f] = (f"{f}: the slope goes with: {res['verdict']}{flag}. Slope vs size r = {res['corr_size']:.2f} "
                            f"[{res['corr_size_low']:.2f}, {res['corr_size_high']:.2f}]; slope vs agreement r = {res['corr_agree']:.2f} "
                            f"[{res['corr_agree_low']:.2f}, {res['corr_agree_high']:.2f}]; size vs agreement r = {res['corr_size_agree']:.2f}; "
                            f"joint: size {res['beta_size']:.2f} [{res['beta_size_low']:.2f}, {res['beta_size_high']:.2f}], agreement "
                            f"{res['beta_agree']:.2f} [{res['beta_agree_low']:.2f}, {res['beta_agree_high']:.2f}], R2 {res['r2']:.2f} "
                            f"(reliability of the slope {rel_sb:.2f}); cross-half size {res['corr_cross_size']:.2f} "
                            f"[{res['corr_cross_size_low']:.2f}, {res['corr_cross_size_high']:.2f}]; {res['n_people']} people.")
            print("  " + sentences[f])
        tab = pd.DataFrame(rows)
        lead = ["feature", "verdict", "n_people", "mean_r", "mean_r_small"]
        tab = tab[lead + [c for c in tab.columns if c not in lead]]
        tab.to_csv(out / f"b9_sources_{tname}.csv", index=False)
        tables[tname] = tab
        summary[tname] = sentences
    json.dump(summary, open(out / "b9_sources_summary.json", "w"), indent=1)
    figure(tables, out)
    print(f"\nFiles in {out}")


if __name__ == "__main__":
    main()
