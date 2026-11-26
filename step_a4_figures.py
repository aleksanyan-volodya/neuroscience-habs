"""A4 figure: what each physiological signal knows about the rating, against the no-physiology baseline.

Reads  results/stepA4/a4_results.csv   (written by step_a4.py)
Writes figures/a4_physiology_vs_video.png and .pdf, and results/stepA4/a4_figure_numbers.json
(every number quoted in the text should come from that JSON file).

Run:  python step_a4_figures.py --n-text "n = 80 discovery participants, 5,922 trials"

Top row: within-participant correlation r (does the model follow a person's ups and downs).
Bottom row: pooled R2 (also counts each person's general level). Both metrics, as the evaluation rules require.
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

PANELS = [("arousal_z", "Arousal (main target)"), ("valence_z", "Valence (secondary)")]
LABELS = {"eeg_alpha_occipital": "EEG alpha\noccipital", "heart_rate": "Heart\nrate",
          "breath_rate": "Breath\nrate", "skin_fast": "Skin\n(fast)"}
BLUE, GREEN, GREY = "tab:blue", "tab:green", "0.45"


def row(df, target, model):
    r = df[(df["target"] == target) & (df["model"] == model)]
    return None if r.empty else r.iloc[0]


def ok(r):
    return r is not None and r["status"] == "ok" and np.isfinite(r["r_within"])


def num(x):
    return None if x is None or not np.isfinite(x) else float(x)


def signals_in(df):
    found = sorted({m[len("ridge_"):] for m in df["model"] if m.startswith("ridge_")})
    return sorted(found, key=lambda s: (list(LABELS).index(s) if s in LABELS else 99, s))


def make_figure(df, signals, n_text, out_png):
    fig, axes = plt.subplots(2, len(PANELS), figsize=(5.6 * len(PANELS), 7), sharex=True)
    x = np.arange(len(signals))
    for col, (target, title) in enumerate(PANELS):
        top, bot = axes[0, col], axes[1, col]
        base = row(df, target, "baseline_video_mean")
        pos = row(df, target, "negative_control_trial_position")
        lows = [-0.1]
        # ---- top row: within-participant r
        if ok(base):
            top.axhspan(base["r_within_low"], base["r_within_high"], color=GREEN, alpha=0.15, lw=0)
            top.axhline(base["r_within"], color=GREEN, ls="--", lw=1.2)
            top.text(len(signals) - 0.58, base["r_within"] + 0.015, f"video mean, no physiology: r = {base['r_within']:.2f}",
                     ha="right", va="bottom", color=GREEN, fontsize=8)
        if ok(pos):
            top.axhline(pos["r_within"], color=GREY, ls=":", lw=1)
            top.text(-0.45, pos["r_within"] - 0.012, "trial position only", ha="left", va="top", color=GREY, fontsize=7)
        for i, sig in enumerate(signals):
            m = row(df, target, f"ridge_{sig}")
            if not ok(m):
                top.text(i, 0.03, "no A3\nwindow", ha="center", va="bottom", color=GREY, fontsize=8)
                continue
            top.fill_between([i - 0.33, i + 0.33], m["r_within_chance_low"], m["r_within_chance_high"], color=GREY, alpha=0.3, lw=0)
            for model, dx, mk in [(f"negative_control_pre_video_{sig}", -0.2, "s"), (f"negative_control_next_trial_{sig}", 0.2, "^")]:
                c = row(df, target, model)
                if ok(c):
                    top.errorbar(i + dx, c["r_within"], yerr=[[c["r_within"] - c["r_within_low"]], [c["r_within_high"] - c["r_within"]]],
                                 fmt=mk, mfc="white", mec=BLUE, ecolor=BLUE, ms=5, capsize=2, lw=1)
                    lows.append(c["r_within_low"])
            top.errorbar(i, m["r_within"], yerr=[[m["r_within"] - m["r_within_low"]], [m["r_within_high"] - m["r_within"]]],
                         fmt="o", color=BLUE, ms=6, capsize=3, lw=1.5)
            lows.append(m["r_within_low"])
        top.axhline(0, color="k", lw=0.6)
        top.set_ylim(min(lows) - 0.03, (base["r_within_high"] if ok(base) else 0.3) + 0.07)
        top.set_title(title)
        if col == 0:
            top.set_ylabel("within-participant r")
        # ---- bottom row: pooled R2
        r2s = [row(df, target, f"ridge_{s}") for s in signals]
        vals = [m["r2"] if ok(m) else np.nan for m in r2s]
        bot.bar(x, np.nan_to_num(vals), width=0.55, color=BLUE, alpha=0.85)
        for i, v in enumerate(vals):
            bot.text(i, (v if np.isfinite(v) else 0) + 0.006, f"{v:.3f}" if np.isfinite(v) else "no window",
                     ha="center", va="bottom", fontsize=8, color="k" if np.isfinite(v) else GREY)
        if ok(base):
            bot.axhline(base["r2"], color=GREEN, ls="--", lw=1.2)
            bot.text(len(signals) - 0.58, base["r2"] + 0.008, f"video mean: R² = {base['r2']:.2f}", ha="right", va="bottom",
                     color=GREEN, fontsize=8)
        bot.axhline(0, color="k", lw=0.6)
        bot.set_ylim(-0.02, (base["r2"] if ok(base) else 0.1) + 0.08)
        bot.set_xticks(x)
        bot.set_xticklabels([LABELS.get(s, s.replace("_", "\n")) for s in signals])
        if col == 0:
            bot.set_ylabel("pooled R²")
    handles = [Line2D([], [], marker="o", color=BLUE, ls="", label="ridge on the A3 window"),
               Line2D([], [], marker="s", mfc="white", mec=BLUE, ls="", label="control: seconds before the video"),
               Line2D([], [], marker="^", mfc="white", mec=BLUE, ls="", label="control: next trial's signal"),
               Patch(color=GREY, alpha=0.3, label="shuffled-ratings range (95%)"),
               Line2D([], [], color=GREEN, ls="--", label="video mean (no physiology)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.045))
    fig.suptitle("A4: single-signal ridge against the no-physiology baseline (discovery, exploratory)", fontsize=11)
    note = ("Windows were chosen by A3 on the same participants, so these scores are optimistic. "
            "Intervals: resampling participants. " + n_text).strip()
    fig.text(0.5, 0.01, note, ha="center", va="bottom", fontsize=7, color="0.3", wrap=True)
    fig.tight_layout(rect=(0, 0.1, 1, 0.97))
    fig.savefig(out_png, dpi=200)
    fig.savefig(Path(out_png).with_suffix(".pdf"))
    plt.close(fig)


def numbers(df, signals):
    out = {}
    for target, _ in PANELS:
        t = {}
        for sig in signals:
            m = row(df, target, f"ridge_{sig}")
            if m is None:
                continue
            t[sig] = dict(status=m["status"], r=num(m["r_within"]), r_low=num(m["r_within_low"]), r_high=num(m["r_within_high"]),
                          chance_low=num(m["r_within_chance_low"]), chance_high=num(m["r_within_chance_high"]),
                          r2=num(m["r2"]), mae=num(m["mae"]))
            for name, model in [("pre_video_r", f"negative_control_pre_video_{sig}"), ("next_trial_r", f"negative_control_next_trial_{sig}")]:
                c = row(df, target, model)
                if c is not None:
                    t[sig][name] = num(c["r_within"])
                    t[sig][name + "_low"] = num(c["r_within_low"])
                    t[sig][name + "_high"] = num(c["r_within_high"])
        for name, model in [("video_mean", "baseline_video_mean"), ("trial_position_only", "negative_control_trial_position")]:
            b = row(df, target, model)
            if b is not None:
                t[name] = dict(r=num(b["r_within"]), r_low=num(b["r_within_low"]), r_high=num(b["r_within_high"]), r2=num(b["r2"]))
        out[target] = t
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/stepA4/a4_results.csv")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--n-text", default="", help='for the caption, e.g. "n = 80 participants, 5,922 trials"')
    args = ap.parse_args()
    df = pd.read_csv(args.results)
    signals = signals_in(df)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    make_figure(df, signals, args.n_text, Path(args.out) / "a4_physiology_vs_video.png")
    nums = numbers(df, signals)
    json_path = Path(args.results).with_name("a4_figure_numbers.json")
    json.dump(nums, open(json_path, "w"), indent=1)
    print(f"saved {Path(args.out) / 'a4_physiology_vs_video.png'} (+ .pdf) and {json_path}")


if __name__ == "__main__":
    main()
