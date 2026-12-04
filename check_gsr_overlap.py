"""
Compare the two GSR rules on the discovery feature table:
  theirs  the session rule of D6 (the list of sessions in a CSV: participant_id, recording_day, rule)
  ours    the participant rule of section 4: median trial GSR range <= 0.01 uS (flat sensor)

Prints, for each group of sessions, how many trials and what the GSR range looks like, so the two lists can be
compared before the freeze. Uses only gsr_range_us (the largest minus the smallest GSR value of a trial in the
table) and no ratings. Note: the D6 rule looks at the raw 10 s window, so a session can be on their list without
the table's range being exactly 0.

Run from the repository root:
    python check_gsr_overlap.py
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features/feature_table")
    ap.add_argument("--sessions", default="split_files/gsr_excluded_sessions.csv")
    ap.add_argument("--flat-us", type=float, default=0.01)
    ap.add_argument("--out", default="results/section4")
    args = ap.parse_args()

    files = sorted(Path(args.features).glob("P*.csv.gz"))
    keep = lambda c: c in ("participant_id", "recording_day", "gsr_range_us", "has_recording", "in_file", "not_1khz")
    t = pd.concat((pd.read_csv(f, usecols=keep) for f in files), ignore_index=True)
    ok = (t["has_recording"].fillna(False).astype(bool) & ~t["not_1khz"].fillna(False).astype(bool)
          & t["in_file"].fillna(False).astype(bool))
    t = t[ok].copy()
    t["recording_day"] = pd.to_numeric(t["recording_day"], errors="coerce")

    ses = (t.groupby(["participant_id", "recording_day"])["gsr_range_us"]
           .agg(n_trials="size", median_range="median", share_zero=lambda v: float((v == 0).mean()),
                share_le_flat=lambda v: float((v <= args.flat_us).mean())).reset_index())
    pmed = t.groupby("participant_id")["gsr_range_us"].median()
    flat_participants = set(pmed.index[pmed <= args.flat_us])
    ex = pd.read_csv(args.sessions)
    theirs = {(str(p), int(d)) for p, d in zip(ex["participant_id"], ex["recording_day"])}
    rule = {(str(p), int(d)): r for p, d, r in zip(ex["participant_id"], ex["recording_day"], ex["rule"])}

    ses["theirs"] = [(str(p), int(d)) in theirs if pd.notna(d) else False
                     for p, d in zip(ses["participant_id"], ses["recording_day"])]
    ses["ours_participant"] = ses["participant_id"].isin(flat_participants)
    ses["their_rule"] = [rule.get((str(p), int(d)), "") if pd.notna(d) else ""
                         for p, d in zip(ses["participant_id"], ses["recording_day"])]
    ses["ours_session"] = ses["median_range"] <= args.flat_us

    found = set(zip(ses["participant_id"].astype(str), ses["recording_day"].dropna().astype(int)))
    print(f"{len(ses)} sessions, {ses['participant_id'].nunique()} participants, {int(ses['n_trials'].sum())} trials in the table")
    print(f"their list: {len(theirs)} sessions, {int(ses.loc[ses['theirs'], 'n_trials'].sum())} trials in the table; "
          f"not found in the table: {sorted(theirs - found)}")
    print(f"our rule (participant median range <= {args.flat_us} uS): {len(flat_participants)} participants, "
          f"{int(ses.loc[ses['ours_participant'], 'n_trials'].sum())} trials")

    pd.set_option("display.width", 200)
    cols = ["participant_id", "recording_day", "n_trials", "median_range", "share_zero", "their_rule"]
    both = ses[ses["theirs"] & ses["ours_participant"]]
    only_theirs = ses[ses["theirs"] & ~ses["ours_participant"]]
    only_ours = ses[~ses["theirs"] & ses["ours_participant"]]
    flat_other = ses[~ses["theirs"] & ~ses["ours_participant"] & ses["ours_session"]]
    for title, df in [("on their list AND participant flat by our rule", both),
                      ("on their list only (participant not flat by our rule)", only_theirs),
                      ("participant flat by our rule, session NOT on their list", only_ours),
                      ("session median range <= flat limit, on neither list", flat_other)]:
        print(f"\n{title}: {len(df)} sessions, {int(df['n_trials'].sum())} trials")
        if len(df):
            print(df[cols].round(3).to_string(index=False))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ses.to_csv(out / "gsr_session_overlap.csv", index=False)
    print(f"\nSaved {out / 'gsr_session_overlap.csv'}")


if __name__ == "__main__":
    main()
