"""Checks of the feature table built by feature_table.py (TODO 5, 10.2).

Saves the size, timing, plausibility and missing-value numbers to
results/feature_table_check.csv and results/feature_table_missing.csv, and draws
the P159 time courses (figures/feature_table_P159.png).

    python -m section5.check_feature_table data/features
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from feature_table import CURVES, GRID, GRID_HZ, ID_COLUMNS, load_feature_table  # noqa: E402
from trials import load_trials, match_trials  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REFERENCE = "P159"
PANELS = ["heart_rate", "breath_rate", "breath_depth", "skin_level", "skin_fast", "eeg_alpha_occipital"]
UNITS = {"heart_rate": "bpm", "breath_rate": "breaths/min", "breath_depth": "a.u.",
         "skin_level": "µS", "skin_fast": "µS", "eeg_alpha_occipital": "log10 µV²"}
VIDEO_END_S = 10.25  # median measured duration (reports/2026-11-22_cohort_timing.md)


def column_groups(table):
    """Number of columns of each kind."""
    curves = [c for c in table.columns if "@" in c]
    eeg_windows = [c for c in table.columns if c.startswith("eeg_") and c.endswith(("_pre", "_early", "_late"))
                   and "@" not in c]
    other = set(table.columns) - set(curves) - set(eeg_windows) - set(ID_COLUMNS)
    return {"id_columns": len(ID_COLUMNS), "curve_columns": len(curves), "curves": len(CURVES),
            "eeg_window_columns": len(eeg_windows), "other_columns": len(other),
            "all_columns": table.shape[1]}


def size_numbers(table, folder):
    """Disk size and the size projected to discovery and to every labelled trial."""
    disk = sum(p.stat().st_size for p in Path(folder).glob("P*.csv.gz"))
    discovery, everyone = load_trials(), match_trials()
    numeric = table.shape[1] - len(ID_COLUMNS)
    per_trial_gz = disk / len(table)
    return {
        "disk_bytes_gz": disk,
        "bytes_per_trial_gz": round(per_trial_gz),
        "bytes_per_trial_float32": numeric * 4,
        "discovery_trials": len(discovery),
        "all_labelled_trials": len(everyone),
        "all_trials_with_recording": int(everyone["has_recording"].sum()),
        "projected_discovery_mb_gz": round(per_trial_gz * len(discovery) / 1e6, 1),
        "projected_all_mb_gz": round(per_trial_gz * len(everyone) / 1e6, 1),
        "projected_all_with_recording_mb_float32": round(numeric * 4 * everyone["has_recording"].sum() / 1e6, 1),
    }


def timing_numbers(table, progress_csv):
    """Seconds per participant and per trial with a recording, from the job's progress file."""
    progress = pd.read_csv(progress_csv)
    computed = progress[progress["status"].str.startswith("ok")]
    trials = table[table["has_recording"]].groupby("participant_id").size()
    seconds = computed.set_index("participant_id")["seconds"]
    return {"participants_timed": len(computed),
            "seconds_per_participant_median": float(seconds.median()),
            "seconds_per_trial_with_recording": round(float(seconds.sum() / trials.loc[seconds.index].sum()), 3)}


def plausibility(recorded):
    """Shares of trials inside the TODO section 4 limits, and quality values."""
    return {
        "heart_rate_late_in_40_150_share": round(float(recorded["heart_rate_late"].between(40, 150).mean()), 3),
        "heart_rate_late_median": round(float(recorded["heart_rate_late"].median()), 1),
        "breath_rate_late_in_6_30_share": round(float(recorded["breath_rate_late"].between(6, 30).mean()), 3),
        "gsr_range_below_0.005_us_share": round(float((recorded["gsr_range_us"] < 0.005).mean()), 3),
        "eeg_max_abs_uv_median": round(float(recorded["eeg_max_abs_uv"].median()), 1),
        "eeg_max_abs_uv_above_200_share": round(float((recorded["eeg_max_abs_uv"] > 200).mean()), 3),
        "eeg_any_flat_channel_share": round(float((recorded["eeg_n_flat_channels"] > 0).mean()), 3),
    }


def plot_reference(table, path):
    """Mean time course of each signal over the reference participant's trials, minus the pre window."""
    rows = table[(table["participant_id"] == REFERENCE) & table["has_recording"]]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.5), sharex=True)
    for ax, name in zip(axes.flat, PANELS):
        curves = rows[[f"{name}@{t:+.2f}" for t in GRID]].to_numpy()
        curves = curves - rows[f"{name}_pre"].to_numpy()[:, None] if f"{name}_pre" in rows else \
            curves - np.nanmean(curves[:, (GRID >= -3) & (GRID < 0)], axis=1, keepdims=True)
        ax.axvspan(0, VIDEO_END_S, color="#e8e6e1", lw=0)
        ax.axhline(0, color="#a3a29c", lw=0.8)
        ax.plot(GRID + 0.5 / GRID_HZ, np.nanmean(curves, axis=0), color="#2a78d6", lw=2)
        ax.set_title(f"{name} ({UNITS[name]})", fontsize=10, color="#0b0b0b")
        ax.tick_params(colors="#52514e", labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("seconds after video onset (grey: video)", fontsize=9, color="#52514e")
    fig.suptitle(f"{REFERENCE}: mean over its {len(rows)} trials, change from the −3 to 0 s window "
                 "(no interval: one participant)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main(out_dir):
    folder = Path(out_dir) / "feature_table"
    table = load_feature_table(folder)
    recorded = table[table["has_recording"]]
    numbers = {"participants": table["participant_id"].nunique(), "rows": len(table),
               "rows_with_recording": len(recorded),
               **column_groups(table), **size_numbers(table, folder),
               **timing_numbers(table, Path(out_dir) / "feature_table_progress.csv"),
               **plausibility(recorded)}
    pd.Series(numbers).to_csv(ROOT / "results" / "feature_table_check.csv", header=["value"])
    missing = recorded.drop(columns=ID_COLUMNS).isna().mean().rename("missing_share_with_recording")
    missing.to_csv(ROOT / "results" / "feature_table_missing.csv")
    plot_reference(table, ROOT / "figures" / "feature_table_P159.png")
    print(pd.Series(numbers).to_string())
    print("\nmissing share (trials with a recording) at some grid times and windows:")
    shown = pd.DataFrame({name: [missing.get(f"{name}@{t:+.2f}") for t in (-5, -3, 0, 5, 10, 15, 19.75)]
                                + [missing.get(f"{name}_{w}") for w in ("pre", "early", "late")]
                          for name in PANELS + ["eeg_alpha_O1"]},
                         index=["@-5", "@-3", "@0", "@5", "@10", "@15", "@19.75", "pre", "early", "late"])
    print(shown.T.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/features")
