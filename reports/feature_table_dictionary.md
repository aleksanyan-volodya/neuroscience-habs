# Feature table: data dictionary

Built by `feature_table.py` (TODO 5 and 10.2). Version of 22 Nov 2026; breathing columns fixed 26 Nov (see `resp_pad_s`). Methods marked **PLACEHOLDER** will change when the section 4 reports decide them; the column names will not.

## Files and loading
- One file per participant: `feature_table/P###.csv.gz` (gzip CSV, pandas reads it directly). Discovery participants only.
- GPU build: `JOB = "feature_table"` in `process.py`; the files go to `$HABS_WORK/feature_table/` (kept between jobs) when the platform sets it, else to the job's `out_dir/feature_table/`; the first line of the job log says which. `feature_table_progress.csv` (time and status per participant) is always in `out_dir`.
- **Get the discovery table (24 Nov, 80 participants, 59 MB):** `export HABS_SAS='<results link from the @HABS Bot DM>'`, then `python -m section5.download_table <job_id> data/features`, where `<job_id>` is `<team key>--20261124T223025-00d534` (the team key is the container name in the link). `habs get` refuses it (above 25 MB).
- **Breathing fix (26 Nov):** `JOB = "feature_table_breath"` in `process.py` recomputes only the `breath_*` and `resp_n_breaths` columns of the files already in `$HABS_WORK/feature_table/` (Resp read from −20 to +35 s), keeps every other column, adds `resp_pad_s`, and skips files already fixed. Download as above, with the new job id. Breath values are still interpolated between breaths, so a point uses breaths up to a few seconds after it (also before onset).
- Local build: `python feature_table.py ./data ./data/features` writes `data/features/feature_table/` (git-ignored, never committed) and `data/features/feature_table_progress.csv`. Only participants with **all** their emotion-video BDF files in `data/` are built.
- Load all files: `from feature_table import load_feature_table; t = load_feature_table("data/features/feature_table")`.
- **No rating is in the table.** Join the ratings with `load_trials()` on `JOIN_KEY = ["participant_id", "start_marker", "video"]` (unique in discovery):
  `t.merge(load_trials(), on=JOIN_KEY, suffixes=("", "_labels"))`.
- One row per labelled trial (`labels_train.csv`), also the trials without a recording (their features are NaN).
- **Nothing is normalised and nothing is removed.** Z-score within participant-day (`participant_id`, `recording_day`) yourself (evaluation rules, part 3), and choose your drop rule from the quality columns; say how many trials it drops.

## Time
Time 0 = video onset (`onset_s` from `trials.py`). Video end ≈ +10.25 s (measured median; the planned 10 s is in the metadata). Signals are read from −7 s to +22 s, so that filter edges fall outside the grid.

## Identity columns (12)
| Column | Meaning |
|---|---|
| `participant_id`, `start_marker`, `video` | join key |
| `cohort`, `day` | from `labels_train.csv` (`day` = labelled day, can be NaN) |
| `recording_day` | day of the file that holds the trial (use this one to group by session) |
| `has_recording` | False: no released session, every feature is NaN |
| `in_file` | False: the file ends before onset + 10 s (33 trials over everyone) |
| `not_1khz` | True: a channel of this file is not sampled at 1 kHz, so every feature is NaN (the job log lists the rates). NaN without a recording |
| `onset_s` | onset inside the file, seconds |
| `prev_end_rel_s` | end of the previous video of the file, relative to onset (−inf if none); planned 10 s duration |
| `next_onset_rel_s` | onset of the next video of the file, relative to onset (+inf if none) |
| `resp_pad_s` | margin (s) read around the grid for breathing. 15 = fixed version; a file without this column has the old 2 s margin, whose `breath_rate` and `breath_depth` are biased near both grid edges (26 Nov). Download again if missing |

## Time courses (23 curves × 100 points = 2,300 columns)
Name `<curve>@<t>`, t = −5.00, −4.75, …, +19.75. Point t is the value over [t, t + 0.25 s): a block mean for EEG and skin, the interpolated value at the block centre for heart and breathing. **Points before `prev_end_rel_s` or after `next_onset_rel_s` are NaN** (another video is on screen; frequent after +15 s in cohort 1).

| Curve | Unit | Method |
|---|---|---|
| `heart_rate` | bpm | ECG band-passed 5–30 Hz, sign flipped if the negative extremes are larger, R peaks ≥ 0.33 s apart and above 40% of the 99th percentile; 60 / beat interval at the interval's middle; intervals outside 40–150 bpm dropped; linear interpolation. **PLACEHOLDER** detector. |
| `breath_rate` | breaths/min | Respiration low-passed 1 Hz, peaks ≥ 2 s apart with prominence > 0.3 SD; 60 / peak interval at its middle. Peaks are found from −20 to +35 s (15 s outside the grid on each side), so that the grid edges are not biased toward fast breaths (with the first 2 s margin, −5 to −1 s and +15 to +20 s were mostly NaN and biased up; fixed 26 Nov). **PLACEHOLDER**. |
| `breath_depth` | file units (a.u.) | Prominence of each breath peak, at the peak. Arbitrary scale: only meaningful after z-scoring within participant-day. **PLACEHOLDER**. |
| `skin_level` | µS | GSR (µS, `epochs.cut`) low-passed 1 Hz, block mean. |
| `skin_fast` | µS | `skin_level` minus its 8 s running median (slow trend). **PLACEHOLDER** split. |
| `eeg_<band>_<region>` | log10 µV² | Band-pass (Butterworth order 4, zero-phase), squared Hilbert envelope, mean over the region's channels, block mean, log10. 3 bands × 6 regions = 18 curves. |

Bands: theta 4–7, alpha 8–12, beta 13–30 Hz. Regions (62 channels): frontal (Fp1, Fp2, AF7, AF3, AF4, AF8, F7, F5, F3, F1, Fz, F2, F4, F6, F8), central (FC5, FC3, FC1, FCz, FC2, FC4, FC6, C5, C3, C1, C2, C4, C6, CP5, CP3, CP1, CP2, CP4, CP6), temporal_left (F9, FT7, T7, TP7, P9), temporal_right (F10, FT8, T8, TP8, P10), parietal (P7, P5, P3, P1, Pz, P2, P4, P6, P8), occipital (PO7, PO5, PO3, POz, PO4, PO6, PO8, O1, O2). EEG is used with the reference of the PREPROCESSED files (not documented, see TODO section 1).

## Window summaries
Windows (seconds after onset): `pre` −3 to 0 (**PLACEHOLDER** baseline, section 4), `early` 1 to 3, `late` 3 to 10. EEG windows start 1 s after onset (onset response, evaluation rules part 3).
| Columns | Count | Unit | Method |
|---|---|---|---|
| `eeg_<band>_<channel>_<window>` | 3 × 62 × 3 = 558 | log10 µV² | log10 of the mean band power (as above) of one channel over the window |
| `eeg_muscle_<window>` | 3 | log10 µV² | 30–45 Hz power, mean over the outer ring (Fp1, Fp2, AF7, AF8, F9, F10, F7, F8, FT7, FT8, T7, T8, TP7, TP8, P9, P10); muscle proxy for A6 |
| `<curve>_<window>` for heart_rate, breath_rate, breath_depth, skin_level, skin_fast | 5 × 3 = 15 | as the curve | mean of the curve's grid points whose centre is in the window (after the NaN rule above) |

## Quality columns (never applied)
| Column | Meaning |
|---|---|
| `eeg_max_abs_uv` | largest absolute EEG value (µV, 1 kHz, any channel) from −3 to +10 s. No threshold chosen yet (section 4). |
| `eeg_n_flat_channels` | channels with an SD below 0.5 µV from −3 to +10 s |
| `ecg_n_beats` | R peaks found from −5 to +20 s |
| `ecg_bad_interval_share` | share of beat intervals outside 40–150 bpm (dropped from `heart_rate`) |
| `resp_n_breaths` | breath peaks from −5 to +20 s |
| `gsr_range_us` | max − min of `skin_level` from −5 to +20 s; near 0 = flat sensor (D6 removes whole sessions on a similar rule) |
| `gsr_min_us` | minimum of `skin_level` from −5 to +20 s |

## Missing values
A feature is NaN when its samples are outside the file (the first video starts at 0 s, so its `pre` is NaN), when no beat or breath pair covers the point, or by the neighbour-video rule. Shares per column: `results/feature_table_missing.csv` (`python -m section5.check_feature_table data/features`).
