# Discovery feature table: built and checked (24 Nov, Volodya)

**What I did.** One GPU job with `JOB = "feature_table"` (GitHub run 45501346180, platform job `20261124T223025-00d534`). It found 77 of the 80 discovery participants already in `$HABS_WORK` (from the 22 Nov job), computed the last 3, and copied all 80 files (59.4 MB) to its `out_dir`. Downloaded with `python -m section5.download_table` and the results link, then `python -m section5.check_feature_table data/features` → `results/feature_table_check.csv`, `results/feature_table_missing.csv`, and `python -m section5.compare_tables data/features_local/feature_table data/features/feature_table` → `results/feature_table_compare.csv`.

**What I found.**
- 6,966 rows = every labelled discovery trial (0 missing, 0 extra). 900 have no released recording, 137 sit in a file not at 1 kHz, so 5,929 trials have features.
- Files not at 1 kHz (all 65 channels, features NaN, `not_1khz` True): P036 day 2 (999 Hz), P042 day 2 (999 Hz), P066 day 1 (998 Hz). All in cohort 1: 2.0% of discovery trials, 6.5% of cohort 1's.
- The 14 participants also built on my laptop on 22 Nov, P159 included, are identical (same NaN positions, largest difference 0.0).
- On 5,929 readable trials: heart rate 3–10 s inside 40–150 bpm for 100% (median 75), breathing 6–30/min for 98.9%; flat skin conductance (range below 0.005 µS) in 19.4%; EEG maximum above 200 µV in 48.7%. Breathing rate is missing in 11% of `pre` windows.
- GPU speed: 0.06 s per trial, so all 22,931 trials with a recording fit in about 1 hour (2 jobs with resume).

**What surprised me.**
- The 22 Nov job had already written 77 participants, not 64: only P036, P042 and P066 had failed (the GitHub copy of that log is cut after 14 participants).
- `$HABS_WORK` survives other teams' jobs and ours with other `JOB` values ("restored 77 files from your last job"), and the results link can also read `work/feature_table/` directly.
- The full job id is `<team key>--<time stamp>`; the short form gives 0 files.

**Still open.** Reading the three 998–999 Hz files at their own rate would recover 137 cohort 1 trials (onsets in seconds would map to samples at that rate). Section 4 decisions (beat and breath detection, GSR split, baseline window, EEG threshold) still replace the placeholders. One teammate must load the table (10.2, data dictionary).
