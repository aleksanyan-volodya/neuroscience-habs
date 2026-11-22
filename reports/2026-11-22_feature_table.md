# Feature table, first version (22 Nov, Volodya)

**What I did.** `feature_table.py` builds one row per labelled trial: 23 time courses on the 4-per-second grid (−5 to +20 s, NaN where another video is on screen), EEG band power per channel in 3 windows (EEG from +1 s), a muscle proxy, 15 window means of the body signals and 7 quality columns (2,894 columns, no rating). Columns: `reports/feature_table_dictionary.md`. It ran on 14 discovery participants (the 10 of `python -m section5.pick_ten`, 2–3 per cohort, plus 4 already on disk). Numbers and figure: `python -m section5.check_feature_table data/features` → `results/feature_table_check.csv`, `results/feature_table_missing.csv`, `figures/feature_table_P159.png`.

**What I found.**
- Resume: killed during the 4th participant, restarted: the 3 done were skipped, only the 4th was redone (files are renamed only once complete).
- Size: 8.6 kB per trial (gzip CSV): about 60 MB for discovery, 234 MB for all labelled trials. Time: 0.63 s per trial with a recording on a laptop, so about 1 h for discovery and 4 h for everyone.
- Plausibility (932 trials with a recording): heart rate 3–10 s inside 40–150 bpm for 100% (median 78), breathing rate inside 6–30/min for 98.6%. P159's mean curves show the expected heart-rate dip after onset (about −6 bpm at +3.5 s) and lower occipital alpha during the video.

**What surprised me.**
- Skin conductance is flat (range below 0.005 µS over 25 s) in 24.5% of trials, whole sessions at a time (P089, P117, P203); D6 found the same. It is a column, nothing is removed.
- The largest EEG value exceeds 200 µV in 49% of trials (P355 and P368 have a median above 1,000 µV): the section 4 threshold will matter a lot.
- Two participants (P207, P319) have a median heart rate of about 105 bpm: real, or T waves counted as beats by the placeholder detector. To check by eye (section 4).
- Breathing rate needs a breath on both sides, so it is NaN at the grid edges (98% at −5 s, 20% of `pre` windows).

**Still open.** Beat, breath and GSR methods, the baseline window and the EEG threshold are placeholders until section 4. The job is not yet called by `process.py` (which runs D6), so no GPU run yet. `$HABS_WORK` is only known from the habs-hack source. The table is data: it stays out of git.
