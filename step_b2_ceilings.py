"""B2: how good can a prediction be? (ceilings). Uses the labels only, discovery participants only.

(1) Reliability of the crowd rating of a video: split the raters of each video into two random halves, correlate the
    two half-means over videos, repeat 100 times (each repeat also resamples the videos). Spearman-Brown corrects the
    half-sample correlation to the full number of raters.
(2) Reliability of the own rating and (3) the variance split come from earlier reports (Selima, 19 Nov); they are
    inputs below, with their source, not recomputed here.

Run:  python step_b2_ceilings.py
Out:  results/stepB2/b2_ceilings.csv (also printed)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 0
MIN_RATERS = 20  # a video needs at least this many raters (same rule as B1)

# Earlier results, used as inputs (source: reports/2026-11-19_repeated_videos.md and 2026-11-19_rating_variance.md)
OWN_RELIABILITY = {"rating_arousal": (0.34, 0.01, 0.60), "rating_valence": (0.55, None, None)}  # r, low, high (35 neutral pairs)
VARIANCE = {"rating_arousal": dict(video=0.33, person=0.09), "rating_valence": dict(video=0.74, person=0.01)}


def per_participant_z(df, col):
    g = df.groupby("participant_id")[col]
    sd = g.transform("std")
    return ((df[col] - g.transform("mean")) / sd.where(sd > 0)).rename(col + "_z")


def crowd_reliability(df, col, n_rep=100, rng=None):
    """Split-half reliability of the video means, from per-participant z-scored ratings (one value per participant and video)."""
    rng = rng or np.random.default_rng(SEED)
    z = df.assign(z=per_participant_z(df, col)).dropna(subset=["z"])
    z = z.groupby(["participant_id", "video"], as_index=False)["z"].mean()  # repeated views averaged first
    n = z.groupby("video")["z"].transform("size")
    z = z[n >= MIN_RATERS]
    groups = [g["z"].to_numpy() for _, g in z.groupby("video")]
    rs = []
    for _ in range(n_rep):
        pick = rng.integers(0, len(groups), len(groups))               # resample videos
        a, b = [], []
        for i in pick:
            x = rng.permutation(groups[i])
            h = len(x) // 2
            a.append(x[:h].mean())
            b.append(x[h:2 * h].mean())
        rs.append(np.corrcoef(a, b)[0, 1])
    rs = np.array(rs)
    sb = 2 * rs / (1 + rs)                                              # Spearman-Brown to the full raters
    return dict(n_videos=len(groups), median_raters=float(np.median([len(g) for g in groups])),
                half_r=float(np.mean(rs)), half_r_low=float(np.percentile(rs, 2.5)), half_r_high=float(np.percentile(rs, 97.5)),
                reliability=float(np.mean(sb)), reliability_low=float(np.percentile(sb, 2.5)),
                reliability_high=float(np.percentile(sb, 97.5)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/labels_train.csv")
    ap.add_argument("--split", default="split_files/participants.csv")
    ap.add_argument("--out", default="results/stepB2/b2_ceilings.csv")
    args = ap.parse_args()

    labels = pd.read_csv(args.labels, na_values=["TESTSUBJECT"])
    labels = labels[labels["final_emotion_label"].notna()]
    split = pd.read_csv(args.split)
    discovery = set(split.loc[split["group"] == "discovery", "participant_id"])
    labels = labels[labels["participant_id"].isin(discovery)]
    print(f"{len(labels)} labelled discovery trials from {labels['participant_id'].nunique()} participants")

    rows = []
    for col in ["rating_arousal", "rating_valence"]:
        c = crowd_reliability(labels, col)
        own, own_lo, own_hi = OWN_RELIABILITY[col]
        v = VARIANCE[col]
        shared = v["video"] + v["person"]
        # share of the own rating that is reproducible and personal-by-video: reliability minus video and person shares
        pv = lambda r: None if r is None else max(0.0, r - shared)
        rows.append(dict(
            target=col, **c,
            ceiling_r_crowd_target=float(np.sqrt(max(c["reliability"], 0))),   # best r of a perfect video-level predictor with the observed crowd mean
            own_reliability=own, own_reliability_low=own_lo, own_reliability_high=own_hi,
            video_share=v["video"], person_share=v["person"],
            personal_x_video_share=pv(own), personal_x_video_share_low=pv(own_lo), personal_x_video_share_high=pv(own_hi)))
    table = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(table.T.to_string(header=False))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
