# What confused us

Running list for the "what confused us". Add a line when something surprises us and write how it was resolved (when/if it is).

Format: date found · what · source · status.

## Data and documentation

- **9 Nov · Participant counts disagree.** README says 355, the dataset paper 383, DATASET.md 317 with labels. Also 355 − 29 held-out = 326, not 317. *Source: Phase 1 report.* Open.
  **15 Nov · Partly explained:** `participants_train.csv` has 383 IDs (the paper's number), `labels_train.csv` 346 = 317 labelled + 29 held out; 37 IDs have no trial at all. README's 355 still unexplained. *Source: `section2/check_load.py`.*
- **15 Nov · `day` missing for 263 labelled trials** (P042, P103, P130 entirely; 2 trials each for P118 and P204), although DATASET.md says participant + day identifies the session and their recordings have a day in the filename. *Source: `section2/check_load.py`.* Open: to recover from the metadata JSON markers (TODO section 3).
- **19 Nov · Labelled days and emotion-video files often disagree.** In the Hugging Face file listing, 164 of 317 labelled participants have a different set of days in `labels_train.csv` than in `PREPROCESSED/*_task-emotion-video_*.bdf`: 93 have a labelled day with no video file (mostly cohort 1, e.g. P002 labelled days 1-2, file day 1 only), 63 have a video file for a day with no labels (mostly cohort 4, e.g. P323), 7 have no day in common (e.g. P015 labelled day 1, file day 2), 1 is a mix of these, and P208 has no video file at all. *Source: file listing vs `load_labels()`, not yet the metadata JSON.* Open: `trials.py` will match markers in the metadata to tell renumbered days from truly missing recordings.
- **17 Nov · Repeated views can count one person twice in a crowd mean.** The same participant can see the same video more than once (example: `chaise_1` has 281 participants but 285 trials), so a mean over trials gives some people more weight. In the D4 targets, `crowd_mean` first averages the views of each participant. Effect on our numbers: none at two decimals (r = 0.57, same spreads). *Source: `d4_02_targets.py`.* Resolved.
- **9 Nov · Gaze sampling rate.** The docs say about 200 Hz; the files store about 166 Hz (P001 day 1), and the rate varies between recordings (189 Hz and 194 Hz seen elsewhere). On the 1 kHz grid, about 83% of gaze rows are empty (NaN). *Source: Phase 1 report.* Moot since the eye-data ban.
- **9 Nov · Two sources of ratings.** The metadata JSON has its own `valence_score`, `arousal_score` and `emotion_label` (in French), which may not be the same as `labels_train.csv`. DATASET.md says not to treat them as interchangeable. *Source: Phase 1 report, DATASET.md.* We use `labels_train.csv` only.
- **9 Nov · `PREPROCESSED/` documentation.** The docs refer to it, but it is not in the repo. *Source: Phase 1 report.* Open.
  **10 Nov · Partly answered on Slack (Kévin):** ICA = eegprep Picard + ICLabel, components removed above eye 0.75 / muscle 0.90 / line noise 0.90 / channel noise 0.90; components not downloadable. Filters, reference, interpolation and resampling still unknown.
- **15 Nov · Are the videos provided?** DATASET.md says "The video files themselves are not provided"; a Slack answer says they are now on Hugging Face (HABSteam/multimodal-eeg-emotion), with names matching `labels_train.csv`. Separately, the organisers say the exact segment watched in each video is not known. *Source: Slack.* Open: not checked on Hugging Face; follow-up question drafted.
- **11 Nov · Labels that hide traps.** The same video can come back for the same participant, so the filename is not a trial key. `final_emotion_label` is partly computed from the ratings, so using both together is circular. One person can have several participant IDs across cohorts. *Source: DATASET.md.* Handled by the rules in TODO.md.
- **11 Nov · "Eyes open" rest is not plain rest.** In resting-state, the eyes-open part is marker 10002, "quiet rest without blinking or moving". Plain eyes-open rest (10000) only appears in the artefact recording. *Source: EDA (`meetings/meeting_2026-11-11/data_report.md`).*

## Signals

- **11 Nov · Eye tracker out of sync with EEG.** On P001 day 1, the pupil trace kept an "eyes open" pattern about 35 s after the EEG showed the eyes closing; in the artefact task, gaze showed the instructed eye movements 6–8 s after the EEG. The offset differed between the two recordings. *Source: EDA.*
  **13 Nov · Confirmed by the organisers:** the eye data are aligned neither with the other signals nor with the video timestamps, will not be fixed in time, and must not be used. Resolved: no eye data.
- **11 Nov · ECG unit.** Labelled mV, but with an offset near −9454 and a spread near 155, which would be implausible in mV. *Source: EDA.* Open (question to the organisers); we high-pass filter before detecting beats.
- **11 Nov · Cleaned EEG still has large values.** In the PREPROCESSED artefact recording, O1 still reaches ±600–870 µV. *Source: EDA.* To check on emotion-video files (TODO section 4).
  **15 Nov · Possible reason (not verified):** ICA removed only components ICLabel was fairly sure of (0.75 for eye, 0.90 for others), and no amplitude-based rejection has been mentioned, so large leftovers are plausible.
- **11 Nov · File lengths.** The PREPROCESSED artefact file is 1.79 s shorter than the CURATED one (cut at the end only, after the last marker); the CURATED file itself ends 3.1 s before the segment end given in its metadata. *Source: EDA.* No effect on our analyses so far.
  **15 Nov · Probably not a real gap:** the 3.1 s was measured against `requested_end_s`, which the organisers say is an internal field to ignore (Anton, Slack); only `source_start_s`/`source_end_s` count. Not yet rechecked against `source_end_s`.
- **11 Nov · Small fast ripple on GSR** (about ±0.02 µS on a 2.4–2.5 µS level, P001). *Source: EDA.* Source unknown; to check (TODO section 4).
