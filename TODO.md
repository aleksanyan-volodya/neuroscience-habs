# TODO

Shared list. Pick what you want :) and have fuuuun

**How to use it**
- `[ ]` free · `[~] (name)` in progress · `[x] (name, date)` done.
- Before starting a task, mark it `[~]` with your name and push, so two people don't do the same thing.
- A box is done only when its **Done when** condition is true and someone else could check it.
- After each task, add a short note in `reports/` (`YYYY-MM-DD_topic.md`, 5-15 lines): what you did, what you found, what surprised you, what is still open etc etc. These notes become the "how we got there" part of the presentation.
- Found a new task or a problem? Add it here, in the right section.
- Sections 0-9 are needed whatever the direction; section 10 holds the experiments of our chosen direction.

**Rules that apply to every task**
- **No eye-tracker data** (gaze, pupil): banned by the organisers (until a news comes up...). Usable signals: EEG, ECG, respiration, GSR. (17 Nov, Domenico: pupil *values* are correct but their *timing* is not, so pupil can never be linked to a trial or to another signal. Our plan does not use it.)
- **Splits are always grouped by participant.** Never a random split over trials. (19 Nov, organisers on Slack: there are no duplicate people, the DATASET.md sentence was an error, so grouping by participant is enough.)
- **Normalise per participant.** Signal amplitudes differ a lot between people (Domenico's example: hair changes EEG voltage), so features are z-scored within each participant before any averaging or model. See 10.1.
- **Small, readable code.** One job per function, no classes unless needed, no options "for later".
- GPU jobs run only from `main`, one at a time, about 1 hour maximum. We can however run a trainig that lasts 8 hours, using checkpoints, and dividing it hour per hour. Test on `sample/` or one participant first.
- Labels come from `labels_train.csv`, not from the metadata JSON (different source).

---

## 0. Access and setup

- [x] Team registered, team key in the workflow, first GPU run works. (Volodya, 9 Nov)
- [ ] **Hugging Face access for each member.** One line per person below.
  **Done when:** each person can download `labels_train.csv` on their own machine.
  - [x] Volodya · [x] Ilyass (17 Nov) · [x] Clarisa · [x] Selima
- [ ] **Repo access for each member** (Selima).
  **Done when:** each person has pushed one small commit (for example their name on this list).
  - [x] Volodya · [x] Ilyass (17 Nov) · [x] Clarisa · [x] Selima (15 Nov)
- [~] (Selima) **Same Python environment for everyone** (Linux, macOS, Windows). Locally, install `starting_notebooks/requirements.txt` (it already adds scikit-learn, matplotlib and Jupyter to the root list). The root `requirements.txt` is what GPU jobs install: keep it minimal and pinned, and add a package there only when a GPU job needs it.
  **Done when:** each person runs `python process.py` on `sample/` and gets P001 alpha around 88.10 with strongest channel P9 around 266.7.
- [x] **Commit the meeting folder** (now `meetings/meeting_2026-11-11/`) without the LaTeX build files, which are in `.gitignore`. (Volodya, 14 Nov)
- [ ] **Download a small working subset locally:** `labels_train.csv`, `participants_train.csv`, `markers.csv`, and the PREPROCESSED emotion-video files of 3-5 participants (about 1 GB), into `data/` (ignored by git). Pick participants from different cohorts, and at least one with two days.
  **Done when:** a short "Getting the data" section in the README (not in `data/`, which git ignores) gives the exact `hf download` commands and the participant IDs, and a second person has reproduced it.
- [ ] **Retrieve one GPU job output.** The steps are in the template README, section 6: the results link (SAS URL) came back in the `@HABS Bot` DM; then `export HABS_SAS='<link>'` and `habs ls`, `habs get`. Remaining unknown: the size limit of `out_dir`.
  **Done when:** a file written by a GPU job is on a laptop, and the size limit is known (or "none found" is written here).

## 1. Questions to settle with the organisers or mentor

Ask in one message where possible. Write each answer here next to the question.

- [x] Does the eye-data ban cover pupil size too?
  *Answer (Domenico, 17 Nov, draft notes):* pupil values are correct, their time position is not. Pupil cannot be linked to a trial or another signal, so we do not use it.
- [x] What are the 29 held-out participants used for? Is there any final evaluation on them?
  *Answer (organisers, Slack, 19 Nov):* optional. If a team predicts arousal, valence or emotions, the organisers can score it on these participants. How to submit predictions is still unknown. Not part of our plan.
- [x] Is there a list of people with several participant IDs?
  *Answer (organisers, Slack, 19 Nov):* there are none: the DATASET.md sentence was an error and duplicates were removed. (Domenico said the opposite on 17 Nov, in draft notes; the later written answer wins.)
- [ ] Where is the documentation of `PREPROCESSED/` (exact filters, ICA settings, what was removed)?
  *Domenico, 17 Nov:* everything is in the document on the repo or the web page; ask in the channel if not found.
  *Partial answer (Kévin, Slack, 10 Nov):* ICA = eegprep's Picard (`eeg_picard()`, a port of EEGLAB's), components labelled by ICLabel and removed above these probabilities: eye 0.75, muscle 0.90, line noise 0.90, channel noise 0.90. The components are not available for download. Still unknown: filters, reference, bad-channel interpolation, resampling, and where a written document is.
- [ ] What does `rating_tool = default` vs `emotinder` mean in the metadata, and is it the same thing as `expected_emotion_source` in the labels?
  *Partial (Domenico, 17 Nov, not sure):* "default" means the calibration was not good, and the tool then gives a default value. Link with `expected_emotion_source`: not answered.
- [x] ECG is labelled mV but has an offset near −9454 and a spread near 155: what is the real unit?
  *No answer on the unit (Domenico: such extreme values should be discarded or made useful). We assume the unit is unknown and use only the timing of heartbeats (heart rate), which does not depend on it.*
- [ ] Why is `flagged_outliers` 0 for every labelled trial? Is the flag stored somewhere else? (Selima, 19 Nov)
- [ ] How is `final_emotion_label` built for cohort 1, which has no self-reports? (Selima, 19 Nov)
- [ ] Can HABS share the YouTube links of the videos and the time interval of each clip? (Domenico, 17 Nov: links can be given; the interval shown is not known.)
  **Done when (for the whole section):** every line has an answer or "no answer, we assume X" written next to it.

## 2. Know the labels (needs only the CSV files)

Each of these is one small notebook or script and one short report. They can all be done in parallel.

- [x] (Volodya, 15 Nov) **Load the table correctly.** Read with `na_values=["TESTSUBJECT"]`, then drop rows without `final_emotion_label`.
  **Done when:** you get 27,248 trials and 317 participants, as DATASET.md says. If not, report the difference.
  *Use `load_labels()` from `labels.py`. 263 trials have no `day`: group with `dropna=False`. See `reports/2026-11-15_load_labels.md`.*
- [x] (Selima, 15 Nov) **Counts.** Participants, days and trials per cohort; trials per participant; number of distinct videos; how many participants saw each video.
  **Done when:** one table per count is in the report, and we know how many videos were seen by at least 20 participants.
- [x] (Selima, 19 Nov) **Repeated videos.** How often does the same participant see the same video again (same day, another day)?
  **Done when:** we have the number of repeated pairs per cohort and the correlation between first and second rating. This is our measure of how reliable a rating is.
- [x] (Selima, 17 Nov) **Rating distributions.** Histograms of valence, arousal and dominance per cohort. Check the whole-number ratings of cohort 1, and how many ratings sit at 1 or 9.
  **Done when:** one figure, and a written decision on whether cohorts can be pooled as they are or need per-cohort rescaling.
- [x] (Selima, 19 Nov) **Where does rating variance come from?** Split the variance of arousal (and valence) into: video, participant, rest.
  **Done when:** three percentages per rating, with a confidence interval. This tells us the best score a model could reach by knowing only the video, or only the person.
- [x] (Selima, 19 Nov) **Emotion labels.** Class counts of the 12 emotions; agreement between `default_emotion_label`, `expected_emotion_label`, the first self-report and `final_emotion_label`.
  **Done when:** one confusion table per pair. Reminder: `final_emotion_label` is partly computed from the ratings, so never use ratings to predict it.
- [x] (Selima, 19 Nov) **Missing data and flags.** Share of missing values per column and cohort; share of `flagged_outliers` trials; who has dominance.
  **Done when:** a written rule on which trials we keep (for example "drop flagged trials: yes/no, and why").
- [~] (Volodya) **Order effects.** Do ratings drift with `video_presentation_order` (fatigue, boredom, as Domenico mentioned)?
  **Done when:** one plot of mean arousal against position, per cohort. Cohort 1 has no `video_presentation_order`: for it, use the order of video onsets from `trials.py` (section 3), or say it is missing.
- [x] (Selima, 5 Dec) **Redo the variance split with ratings z-scored per participant** (our pooling decision, see 10.1). The participant part should drop to about 0.
  **Done when:** the table in `reports/2026-11-19_rating_variance.md` has a second version.
  *Arousal: video 36.2%, participant −1.2% (≈ 0), rest 64.2%; valence: 75.9% / −1.2% / 23.8%. `figures/rating_variance_zscored.png`.*

## 3. Shared code (keep it tiny plz)

Target: three small files that every experiment imports, so nobody rewrites loading or splitting.

- [x] (Volodya, 19 Nov) **`trials.py`: one clean trial table.** One row per trial with participant, day, cohort, video, ratings, and the onset and offset of the video in seconds inside the recording file. Onset = event `onset_s` − segment `metadata_time_origin_s` (see DATASET.md). For segment boundaries use only `source_start_s` / `source_end_s`; the `requested_*` fields are internal and must be ignored (organisers, Slack). Also recover the missing `day` of the 263 trials (P042, P103, P130, and 2 trials each of P118 and P204) by matching `start_marker` with the metadata.
  **Done when:** (1) for 3 participants, the number of matched trials equals the number of rows in the labels; (2) every onset falls inside the file; (3) video durations are close to 10 s; (4) repeated videos get distinct rows (the trial key is participant + day + marker, not the filename); (5) no trial is left without a day, or the remaining ones are listed.
  *Use `load_trials()`. Day of the file = `recording_day` (from the metadata), not `day`. Only 22,931 of 27,248 labelled trials have a recording; videos last 8-10.5 s, not 10 s. See `reports/2026-11-19_trials.md`.*
- [x] (Volodya, 19 Nov) **`epochs.py`: cut one trial out of a file without loading everything.** Input: file, channels, start, end. Output: a small array. Read only the channels and the time window needed (a full file takes close to 1 GB in memory). Downsample: EEG to 250 Hz (it is already filtered below 48 Hz), ECG to 250 Hz, respiration and GSR to 25-50 Hz.
  **Done when:** on one file, the result equals what `load_bdf` gives for the same window, and memory stays under about 500 MB.
  *`cut(file, channels, start_s, end_s)` at 1 kHz (NaN outside the data), then `downsample(window, TARGET_HZ[...])` (block means). See `reports/2026-11-19_epochs.md`.*
- [~] (Volodya) **`splits.py`: participant-grouped splits.** One function returning fixed folds from a seed. A second option: unseen participants **and** unseen videos (needed to tell "recognises the video" from "recognises the emotion").
  **Done when:** a test proves that no participant (and, in the second mode, no video) appears on both sides, and the same seed gives the same folds on two machines.
  *Tests in `tests/test_splits.py` pass (`pytest`, 9 tests). Waiting for one teammate to run `pytest` on their machine: the seed-0 folds are checked against a fixed hash, so a pass there proves "same folds on two machines". See `reports/2026-11-19_splits_py.md`.*
- [x] (Volodya, 22 Nov) **Sanity test of the timing.** Average the EEG over all trials of one participant around video onset.
  **Done when:** a visual response appears in occipital channels within about 100-200 ms after onset. If it does not, our timing is wrong and nothing downstream can be trusted. This onset response is the "flashing effect" Domenico described: something appearing on screen changes the EEG, whatever the video. Useful here as a timing check; a confound for emotion (see 10.1).
  *Passed at group level only, and only just: over 14 discovery participants the occipital response is first significant at 172 ms (p = 0.04); single participants pass in 2 of 6 (P351 at 103 ms). The group test was chosen after the single-participant results. Markers are right to within a few hundred ms, not shown below about 100 ms. See `reports/2026-11-22_timing_sanity.md` and `reports/2026-11-22_timing_group.md`.*
- [x] (Volodya, 21 Nov) **Three tests, run with one command.** Trial count, no-leak split, epoch equality.
  **Done when:** `pytest` passes on a fresh clone with the sample data.
  *`pytest` from the repo root (pytest is in `starting_notebooks/requirements.txt`). Fresh clone without `data/`: 14 passed, 2 skipped (they need the downloaded data); with data: 16 passed. See `reports/2026-11-21_tests.md`.*

## 4. Know each signal (one person per signal, 3-5 participants)

For each signal: plot raw traces, find what is broken, propose the simplest features. One report each.

What section 4 tell us: 
** ECG and respiration pass. Heart rate is in range for 99.6% of trials and respiration for 99.2%. The heart-rate test is weak, though, because the implied rate can land in range even when beats are mis-detected. The real check is still the raw ECG, using the 30 trials in ecg_trials_to_inspect.csv. One participant, P256, has only 73% of respiration trials in range.
** No absolute EEG threshold works. The median trial peaks at 192 µV, and even 1,000 µV removes 14% of trials, with 6 participants losing more than half. Within a participant the spread is moderate, so the problem is whole recordings at a high level. I proposed a per-participant rule (median + 5 MAD) that removes at most 6.6% of any participant's trials.
** The EEG "drop" is broadband. Theta, alpha, beta and the 30-45 Hz muscle proxy are all lower during the video than in the −3 to 0 s window. That isn't specific alpha desynchronisation. It suggests that window still holds movement from the end of the previous rating. I wrote this as an inference, so don't describe the EEG fall as alpha desynchronisation yet.
** 16-20 participants (20-25%) have a flat GSR sensor. Trials below 0.01 µS are 22.9%, and at least 5% of trials have a range of exactly 0. This also explains the low share of skin responders in A1.
skin_level does not return to baseline (0.75 × peak at +18 to +19.75 s), but skin_fast does.
** The baseline still drifts. Even with −1 to 0 s, EEG alpha occipital and heart rate rise toward onset, and skin_fast falls. The effect is small (about 0.09 and 0.06 SD, against video changes of 0.5 and 0.7 SD), but it isn't zero. 
See 2026 12 04 Section4_signals.md

- [x] (Clarisa, Dec 4) **EEG.** Check amplitude range per channel, flat or noisy channels, and how many trials exceed a threshold (the cleaned artefact data still reaches ±600-870 µV at O1 on P001). Candidate features: power per band (theta, alpha, beta) per region, relative to the seconds before the video. Also plot the power spectrum (PSD) summed over channels, before against during the video, per participant (Domenico's suggestion): it shows at a glance which bands change.
  **Done when:** a rule for rejecting bad trials is written, with the share of trials it removes per participant, and the before/during PSD plot exists for these participants.
- [x] (Clarisa, Dec 4) **ECG.** High-pass filter before detecting heartbeats (there is a large constant offset; the unit is unknown, so use only beat timing). Check detected beats by eye on 20 random trials. Candidate features: mean heart rate during the video, change from the seconds before. A 10 s video holds only 10-15 beats, so heart-rate-variability measures are not reliable here.
  **Done when:** heart rate is between 40 and 150 bpm for over 95% of trials, and the failures are understood.
- [x] (Clarisa, Dec 4)**Respiration.** Arbitrary units, so use only rate and relative depth. A 10 s video holds 2-3 breaths.
  **Done when:** breathing rate is between 6 and 30 per minute for over 95% of trials.
- [x] (Clarisa, Dec 4) **GSR (skin conductance).** Slow signal: the response starts 1-3 s after an event and lasts several seconds, so it spills into the rating period and the next trial (videos start about every 21 s). Check the small fast ripple seen on P001. Candidate features: level before the video, rise during and just after it.
  **Done when:** an average response curve from −5 s to +20 s around onset is plotted for these participants, and we know whether the response has returned to baseline before the next video. (The analysis windows themselves are chosen later, in the experiments.)
- [x] (Clarisa, Dec 4 **Baseline window.** Decide what "before the video" means for all signals (for example the last 2-3 s before onset) and check that this window is free (no rating still in progress).
  **Done when:** one written decision used by all features.

## 5. One feature table for everyone (the only heavy GPU job)

- [x] (Volodya, 22 Nov) **Decide the content.** Per trial: (1) the summary features from section 4 per window (before the video, early, late); (2) the time course of each signal on a coarse common grid (for example 4 points per second, from −5 s to +20 s around onset, cut at the next video); (3) quality flags per signal as columns, never applied silently. Estimate the size first (27,000 trials x 100 points x about 25 curves in 32-bit floats around 270 MB).
  **Done when:** the list of columns is written and the estimated size is below what we can retrieve from a job.
  *Columns: `reports/feature_table_dictionary.md` (2,894 per trial). Measured on 14 discovery participants: 8.6 kB per trial as gzip CSV, so about 60 MB for discovery and 234 MB for all 27,248 labelled trials. `habs get` refuses more than 25 MB per download (habs-hack source); larger outputs go through the results link (Storage Explorer), no limit found there. See `reports/2026-11-22_feature_table.md`.*
- [x] (Volodya, 22 Nov) **Write the job as a loop that can resume.** Process one participant at a time, save one small file per participant, skip those already done. With a 1-hour limit and one job at a time, a job that restarts from zero will never finish.
  **Done when:** the job runs locally on 3 participants, and killing and restarting it loses at most one participant.
  *`feature_table.run(data_dir, out_dir)`: one `P###.csv.gz` per participant, written under a temporary name then renamed, skipped if present; stops starting new participants after 50 min. Killed during the 4th of 14 participants and restarted: the 3 done were skipped, only the 4th was redone. Files go to `$HABS_WORK` if set (a folder the platform keeps between jobs, seen in the habs-hack source, not yet seen on a real job), else to `out_dir`. Not yet called from `process.py`, which runs D6.*
- [x] (Volodya, 24 Nov) **Time it before launching.** Measure seconds per participant locally, then on a 10-participant GPU run.
  **Done when:** we know how many 1-hour jobs the full dataset needs.
  *Locally (laptop CPU): 0.63 s per trial with a recording, median 60 s per participant, so about 64 min for discovery (6,066 trials with a recording: 2 jobs) and 4 h for all 22,931 (5 jobs). A second run of P159 took 22.9 s instead of 88.6 s (files already in the disk cache, nothing else running), so these numbers are an upper bound. On the GPU (24 Nov): 0.06 s per trial (the 3 participants computed in that job); the 22 Nov job built 77 discovery participants in a 13-minute GPU step. So all 22,931 trials with a recording need about 1 hour: plan 2 jobs, the second resumes. See `reports/2026-11-24_feature_table_discovery.md`.*
- [x] (Volodya, 24 Nov) **Run on everything and check the result.**
  **Done when:** the table has a row for every labelled trial or a logged reason why not, the share of missing values per column is reported, and the features of P001 match those computed locally.
  *Ready for the GPU: set `JOB = "feature_table"` in `process.py` (default stays `"d6"`). Tested locally with `habs run` on `sample/` (nothing to do: no labels there) and on `./data` as two jobs sharing `$HABS_WORK`: job 1 computed only the missing participant, job 2 skipped all 14. Discovery only. P001 is confirmation: P159 is the reference, compare with `python -m section5.compare_tables` (same files to the last digit locally). See `reports/2026-11-22_feature_table_gpu.md`.*
  *Done on discovery (24 Nov, platform job `20261124T223025-00d534`; confirmation waits for the confirmation run): 80 participants, 6,966 rows = every labelled discovery trial (0 missing, 0 extra). 900 have no released recording (`has_recording` False) and 137 sit in 3 files not at 1 kHz (`not_1khz` True: P036 day 2 and P042 day 2 at 999 Hz, P066 day 1 at 998 Hz, all cohort 1), so 5,929 trials have features. Missing shares per column: `results/feature_table_missing.csv`. The 14 participants also built locally, P159 included, are identical (largest difference 0.0): `results/feature_table_compare.csv`. See `reports/2026-11-24_feature_table_discovery.md`.*
  *26 Nov (Volodya): **breathing was biased near the grid edges.** Breaths were found only in the −7 to +22 s cut, and a rate exists only between two interval midpoints, so from −5 to about −1 s and from +15 to +20 s the values came from fast breaths only (98% NaN at −4.9 s). A simulation of steady breathing with no response reproduces A1's breathing result exactly (first significant point 0.125 s, last 19.875 s). Fixed: Resp is read from −20 to +35 s. `JOB = "feature_table_breath"` patches the breath columns of the existing files (other columns unchanged, `resp_pad_s` = 15 marks a fixed file). Left: run the job, download, then rerun A1–A4 for breathing (Clarisa). See `reports/2026-11-26_breath_edges.md`.*
- [~] (Volodya) **Describe the table** in a short data dictionary (column, unit, how it is computed, window).
  **Done when:** someone who did not write the job can use the table without asking questions.
  *Written: `reports/feature_table_dictionary.md`. Waiting for a reader.*

## 6. Baselines and evaluation rules (before any real experiment)

- [~] (Volodya) **Write the evaluation rules on half a page.** Target (arousal first), split, metrics, and what counts as "better than chance". Write this before looking at results, so we cannot adjust the rules to the outcome. The experiment section will add to this file (main tests, discovery/confirmation split), so keep it as one file.
  **Done when:** the file is committed and all four of us have read it.
  *Written: `reports/evaluation_rules.md` (22 Nov), before any result on the main targets. Left to do: each of us reads it and adds their name here: Volodya · Clarisa · Ilyass · Selima ✓ (5 Dec).*
- [x] (Volodya, 22 Nov) **Trivial baselines.** (a) Always predict the mean; (b) predict the participant's mean; (c) predict the video's mean rating, computed from **training participants only**. No physiology at all.
  **Done when:** a table gives the score of each under both split modes. Baseline (c) is the one to beat: a model that does not beat it has only learnt the video.
  *`baselines.py`, table in `results/baselines.csv` (`section6/baselines_table.py`), discovery. (c) on z-scored arousal, unseen participants: within-participant r 0.55, R² 0.31. (b) can only use the test person's own ratings, so it is an oracle reference row. See `reports/2026-11-22_baselines.md`.*
- [x] (Volodya, 22 Nov) **Uncertainty method.** Confidence intervals by resampling **participants**, not trials (trials of one person are not independent). For "is it above chance", shuffle the labels within each participant and recompute.
  **Done when:** one small function does this, and every number in our tables uses it.
  *`evaluate(trials, predict, target, folds)` in `evaluate.py`: 2,000 participant resamples, 1,000 within-participant shuffles. Tested in `tests/test_evaluate.py`.*

## 7. Reproducibility (do it as we go, not at the end)

- [ ] **Fix the folder layout** and write it in the README: shared code, one notebook or script per experiment, `reports/`, `figures/`.
  **Done when:** the README says where everything goes, in under 15 lines.
- [ ] **Every figure comes from a script.** No figure edited by hand; numbers quoted in text are saved to a file by the same script.
  **Done when:** deleting `figures/` and rerunning the scripts recreates it.
- [ ] **Seeds and versions.** Fixed seeds everywhere; pinned versions in both requirements files.
  **Done when:** two people get the same baseline table to the third decimal.
- [ ] **Fresh-clone test** (repeat in the last week).
  **Done when:** someone clones the repo into a new folder, follows only the README, and reproduces the main figure.
- [x] **Start a "what confused us" list** (`reports/confusions.md`) with the already-known items, dated. Keep adding to it: the presentation must cover it. (Volodya, 14 Nov)

## 8. Deliverables (skeletons now, content later)

- [x] (Volodya, 25 Nov) **PDF summary skeleton** (2-5 pages: Abstract, Introduction, Methods, Results, Discussion, at least 2 figures). Write Methods for sections 2-6 as soon as they are done.
  **Done when:** the template compiles and the dataset and split paragraphs are drafted.
  *`paper/main.tex` (`pdflatex main.tex`, twice). Methods drafted from the reports (dataset, signals, trial timing, splits, features, targets, evaluation, the all-participant deviation); Results and Discussion are [TODO] with the planned figures and tests; discovery baselines table in. Every number carries its source file in grey. 7 pages now: Methods must shrink or move to a supplement. See `reports/2026-11-25_paper_skeleton.md`.*
- [~] (Volodya) **Presentation skeleton** with the required parts: how we got there, what confused us, where AI helped or failed, what we would do with 4 more weeks.
  **Done when:** the slide titles exist and each has an owner for its content.
  *`slides/outline.md`: 12 slides, one line each. Owners are proposals by workstream: each of us confirms or swaps their name.*
- [ ] **Final README** (the 1-2 key documents the judges will open).
  **Done when:** it states the question, the main result with one figure, and how to reproduce it.
- [ ] **Plan the last week backwards.** Freeze experiments on 25 Nov, figures on 27 Nov, record the talk on 28-29 Nov, keep 30 Nov as margin.
  **Done when:** these dates are agreed, or changed, by all four.

## 9. Choose the direction (before 15 Nov)

- [x] Decide on the research ropic (14 Nov) 
- [x] Decide, and write the research question in one sentence at the top of the README.
  **Done when:** the sentence is in the README and section 10 below has its first tasks.

## 10. Experiments

Chosen 14 November. Updated 19 November with Clarisa's review, the meeting with Domenico (17 Nov), the section 2 results and the organiser answers.

Priority tags: **[Must]** = the minimum for a complete story; **[Should]** = makes it convincing; **[Stretch]** = only if the Musts are done by the Stretch cutoff.

**What section 2 already tells us (Selima, 15–19 Nov):**
- *Valence is mostly the video:* the video explains 74% of its variance, the person 1%. *Arousal is personal:* video 33%, person 9%, rest 58%. So **arousal is our main target**; valence is reported as secondary, and its "deviation from the crowd" is small.
- *Ratings are noisy:* the same person rating the same video twice gives r = 0.34 for arousal [0.01, 0.60], but only 35 pairs exist, all on neutral videos. This is a weak, probably pessimistic, measure of reliability.
- *The video's planned emotion matches what people report only ~45% of the time*, and `final_emotion_label` is mostly the participant's own self-report.

**What Domenico stressed (17 Nov, draft notes):** grand averages of these small signals show little; work participant by participant and normalise each one first; a 10 s average may hide everything, so try several windows; separate what is shared by the group from what is personal (this is step B); one script must reproduce everything.

**Timeline (revised 19 Nov; Clarisa's 16 Nov plan, moved by 2–3 days because sections 3–5 are not done yet):**
- 21 Nov: 10-participant feature table, evaluation function, participant and video split files.
- 24 Nov: discovery results for A, B and C; gates evaluated; Stretch cutoff.
- 25–26 Nov: freeze file, then one confirmation run.
- 27 Nov: figures frozen. 28–29 Nov: record the talk. 30 Nov: margin.

**Who leads what (Clarisa's split, 16 Nov).** This is a suggestion, not a fixed rule. Each person leads one workstream, so that someone is responsible for it. Anyone can take tasks elsewhere, especially once their own part is done or blocked: claim the task with `[~] (Name)` first.
- **Volodya, infrastructure:** sections 3 and 5, 10.1 (splits, evaluation function, controls), 10.2 (feature table and data dictionary), confirmation keeper. Ships the 10-participant table first: steps A, B and C depend on it.
- **Clarisa, step A and signals:** section 4, 10.3, gate G1, the biology part of the Discussion. Needs Hugging Face access first.
- **Ilyass, step B:** 10.4, gate G2.
- **Selima, step C:** 10.5, gates G3–G4, and what is left of section 2.
- **Shared:** section 7 (presentation), section 8 (report), slides for the meetings.

**Dependencies:** 10.1 and 10.2 come first. A1 feeds everything. B1–B3 need only the labels and can start now. Step C needs A3 and B4.

### 10.1 Rules for the experiments (to apply everywhere)

- [x] (Volodya, 19 Nov) **[Must] Split participants once into "discovery" (25%) and "confirmation" (75%)**, at random with a fixed seed, balanced by cohort. Save the list in a small CSV in the repo. Every choice (windows, features, models, thresholds) is made on discovery only. Confirmation is used once, at the end, with the choices frozen. This is what lets us say our results are not the product of trying many things.
  **Done when:** the CSV is committed, both groups have every cohort and no participant ID is in both.
  *`split_files/participants.csv`: 80 discovery, 237 confirmation, all 317 labelled participants (also the 6 without recordings). P001 and P323 are confirmation, P159 discovery. See `reports/2026-11-19_splits.md`.*
- [x] (Volodya, 19 Nov) **[Must] Split the videos into fixed folds too**, once, with a fixed seed (5 folds over the 252 videos), saved as a CSV next to the participant split. Spread the 9 neutral videos that everyone sees over the folds, so that no fold is mostly neutral. Needed for every "unseen video" result in step B.
  **Done when:** the CSV is committed, every video is in exactly one fold, and each fold has 1–2 neutral videos.
  *Changed 19 Nov: the 252 videos are 84 themes × 3 clips (e.g. `chaise_1/2/3`), so folds keep a theme's 3 clips together; otherwise an "unseen" video has its siblings in training. As a result, the 3 neutral themes sit in 3 folds (3 clips each) and 2 folds have none; no fold is close to mostly neutral (3 of about 50 videos). `split_files/video_folds.csv`.*
- [x] (Volodya, 22 Nov) **[Must] How models are fitted, written once.** Discovery has about 79 participants, too few for heavy tuning: simple models only (ridge regression, penalty chosen inside the training folds), with cross-validation grouped by participant inside discovery. The confirmation run uses the same cross-validation inside the confirmation group, with every choice frozen.
  **Done when:** written in the evaluation rules (section 6).
  *In `reports/evaluation_rules.md`, part 4.*
- [x] (Volodya, 19 Nov) **[Must] Protect the confirmation group.** One keeper for the confirmation run (Volodya). The shared loader returns discovery participants by default; confirmation needs an explicit argument, and the freeze commit must exist before it is used.
  **Done when:** a test shows the default loader never returns a confirmation participant.
  *`load_trials()` returns discovery by default; `load_trials("confirmation")` raises until `reports/frozen_choices.md` exists. `match_trials()` (all participants) is only for data checks without ratings. `load_labels()` still returns everyone, for section 2.*
- [~] (Volodya) **[Must] Freeze file.** Before touching confirmation, write `reports/frozen_choices.md`: features, windows, models, metrics, the list of main tests. Commit it. The commit hash goes in the PDF.
  **Done when:** the file is committed before the first confirmation run, and git history proves the order.
  *Draft: `reports/frozen_choices_draft.md` (25 Nov): rules copied from the evaluation rules, every open choice marked TO DECIDE (windows and columns per signal from A3, quality drops, the C combination), and the deviation of the all-participant runs (confirmed with Ilyass on 25 Nov: three choices seen on confirmation, results exploratory, `ALL_PARTICIPANTS = False` by default; see `reports/confusions.md`). Renaming it to `frozen_choices.md` is the freeze: that name opens confirmation in `splits.py`.*
- [x] (Volodya, 22 Nov) **[Must] Fix the main tests, and keep them few.** "Each signal responds to the video" is a sanity check that decides gate G1, not a main test. The main tests are the prediction claims, all on arousal (7):
  A: each signal's score is above chance on unseen participants (4 tests, one per signal);
  B: physiology predicts the crowd rating on unseen videos;
  B: physiology predicts the personal deviation;
  C: all signals together beat the best single signal.
  Holm correction over these 7. Everything else (valence, timing, personalisation, ...) is labelled "exploratory" in the PDF.
  **Done when:** the list is in the evaluation rules file of section 6.
  *In `reports/evaluation_rules.md`, part 6 (metric: within-participant correlation; C tested on the participant-resampled difference).*
- [x] (Volodya, 22 Nov) **[Must] Two metrics for every prediction, always both.**
  (1) *Within-participant correlation*: correlate predicted and true ratings inside each test participant, then average. It measures "does the model follow this person's ups and downs".
  (2) *Pooled error* (R² and MAE over all test trials). It also counts each person's general level. If they disagree, that is informative.
  **Done when:** one function returns both, with a participant-resampled interval.
  *`evaluate.py`: `scores()` returns both, `evaluate()` adds intervals and chance.*
- [x] (Volodya, 22 Nov) **[Must] Standardising rules.**
  *Features:* z-score inside each participant-day. This uses the whole session, including later trials, but no ratings, so it is allowed for unseen participants. Say so in Methods. (Not what a real-time system could do: see B6.)
  *Ratings:* the main target is arousal **z-scored per participant** (Selima's pooling decision, 17 Nov): it removes rating style and the whole-number scale of cohort 1. Raw ratings are the secondary analysis, and B6 uses raw ratings because rating style is what it calibrates. The within-participant correlation is the same for both.
  *Easy to confuse:* the *deviation* target removes the video's mean; *per-participant z-scoring* removes the person's mean and spread; *double centring* (B5) removes both.
  **Done when:** written in the evaluation rules; both variants exist for the baseline table.
  *Rules written in `reports/evaluation_rules.md`, parts 2-3. Both variants are in `results/baselines.csv`.*
- [~] (Volodya) **[Must] Handle the onset ("flashing") response.** Any image appearing on screen changes the EEG in the first few hundred ms, whatever the video (Domenico). It carries no emotion, but its size can differ between videos (brightness, motion), which a model could use to recognise videos. Rule: EEG emotion windows start 1 s after onset, and A3 checks what changes when the first second is included.
  **Done when:** written in the evaluation rules, and A3 shows both versions.
  *Rule written in `reports/evaluation_rules.md`, part 3. Left: A3 (Clarisa) shows both versions.*
- [~] (Volodya) **[Must] Four negative controls, run with every model.** They should all give chance; if one does not, we have a leak or a confound.
  (a) Shuffle ratings within participant.
  (b) Predict the rating from the seconds *before* the video only.
  (c) Predict the rating of trial *n* from the signals of trial *n+1*.
  (d) Predict from trial position alone (no physiology): this measures how much drift and fatigue explain. Cohort 1 has no `video_presentation_order`: use the order of onsets.
  **Done when:** a table with the four controls sits next to each main result. If (b), (c) or (d) are above chance, add trial position and the previous trial's rating as covariates and report both versions.
  *(b) and (c) run with A4 (25 Nov, `reports/2026-11-25_models_discovery.md`): at chance except **Resp (b) on arousal, r = 0.035, p = 0.03**. Left: the covariate version (position, previous rating) for Resp.*
  *26 Nov (Volodya, `reports/2026-11-26_confound.md`): covariate version done for A4 Resp, B-crowd, B-deviation and their (b); it changes nothing (Resp 0.081 → 0.081, (b) 0.041 → 0.041; B-crowd (b) 0.072 → 0.062). Video order is in emotion blocks in cohorts 3–5, random in 1–2, but (b) is not explained by it. The "pre-video" features use samples after onset (breath-rate interpolation, centred GSR median, zero-phase filters), so (b) is not clean. Left: rebuild (b) from causal values (feature table, GPU job), your decision.*
- [x] (Volodya, 22 Nov) **[Must] Decide what to do with cohort 5** (14 participants, about 22 trials each; Domenico: some cohorts are just small). Proposal: keep it in every analysis, but never use it alone as a test fold.
  **Done when:** the decision is written in the evaluation rules.
  *In `reports/evaluation_rules.md`, part 1: kept everywhere, spread over the folds, never a test fold alone.*
- [ ] **[Should] Leave one cohort out** (cohorts 1–4 as test folds). No longer needed against duplicate people (there are none), but it tells whether results hold across protocols, e.g. the whole-number ratings of cohort 1.
  **Done when:** the main results have a leave-one-cohort-out version in a supplementary table.
- [ ] **[Should] One "confounds" paragraph kept up to date** in `reports/`: drift over the session, carry-over from the previous video, movement during the rating period (after 10 s), cohort protocol differences, muscle activity in edge EEG channels, onset response and other stimulus effects (brightness, sound) in EEG, videos chosen from each participant's preferences.
  **Done when:** each confound has one line saying how we checked or limited it.

### 10.2 What the direction adds to the shared feature table (section 5)

- [~] (Volodya) **[Must] Agree on the table's columns and file format first, then ship a 10-participant version by 21 Nov**, even with some placeholder columns. Everyone builds their analysis against it while the full table is computed. Pick the 10 from discovery participants only.
  **Done when:** the small table and its data dictionary are in the repo, and one person other than the author has loaded it.
  *Built 22 Nov on 14 discovery participants (the 10 of `split_files/ten_participants.csv`, from `python -m section5.pick_ten`, plus 4 already on disk): 1,088 trials, 932 with a recording, 9 MB. The table is data, so it is not committed: rebuild it with `python feature_table.py ./data ./data/features`, or ask Volodya for the files. Waiting for one person to load it.*
  *24 Nov: the full discovery table (80 participants, 59 MB) replaces it: `python -m section5.download_table <team>--20261124T223025-00d534 data/features` with the results link (see the dictionary). Still waiting for one person to load it.*
- [~] (Volodya) **[Must] Time courses and not only one number per trial.** Per trial, on a common grid of 4 points per second from −5 s to +20 s around video onset (cut at the next video's onset if it comes earlier):
  - heart rate (from beat-to-beat intervals, interpolated);
  - breathing rate and breathing depth;
  - skin conductance, both the slow level and the fast part (for instance after removing the slow trend);
  - EEG power in theta (4–7 Hz), alpha (8–12 Hz) and beta (13–30 Hz), averaged over about 6 regions (frontal, central, temporal left/right, parietal, occipital). No gamma: the data are filtered below 48 Hz.
  Rough size: 27,000 trials × 100 time points × about 25 curves in 32-bit numbers ≈ 270 MB. Reduce to 2 points per second if too large to retrieve.
  **Done when:** the size is confirmed on 10 participants, and the curves of P001 look like the plots of section 4.
  *All 23 curves are in the table; size confirmed (11.5 kB per trial in 32-bit, 264 MB for every trial with a recording). P001 is a confirmation participant, so P159 replaces it: `figures/feature_table_P159.png`. Left: compare with the section 4 plots, which do not exist yet.*
- [x] (Volodya, 22 Nov) **[Must] Window summaries per channel for EEG** (62 channels × 3 bands × 3 windows: before, early 1–3 s, late 3–10 s), for the decoding models.
  **Done when:** columns are in the data dictionary.
- [~] (Volodya) **[Must] Quality flags per trial and per signal** (bad beats, flat signal, EEG amplitude above the threshold of section 4), stored as columns, not applied silently.
  **Done when:** every analysis states how many trials it dropped and why.
  *Columns in the table (7, see the dictionary). The EEG threshold waits for section 4. Left: each analysis reports its drops.*
- [x] (Volodya, 22 Nov) **[Should] Muscle proxy column:** EEG power at 30–45 Hz on the outer-ring channels, per trial (used in A6).
  **Done when:** the column is in the table and the data dictionary.
- [x] (Volodya, 22 Nov) **[Should] Record per cohort:** video duration, gap between videos, and the time between video end and the first rating. Step A's windows depend on them.
  **Done when:** one table; if cohorts differ, the common grid is adapted and the choice is written down.
  *`results/cohort_timing.csv` (`python -m section3.cohort_timing`, discovery). Video duration is the same in every cohort (median 10.24-10.36 s), but cohort 1's videos come closer together (onset to next onset: median 18.2 s, against 24-33 s): 74% of cohort 1 trials reach the next video before +20 s. Choice: keep the -5 to +20 s grid, set the points after the next video's onset to NaN (as planned) and also those before the previous video's end (2% of cohort 1 trials). The time between video end and first rating is not in the data. See `reports/2026-11-22_cohort_timing.md`.*

### 10.3 Step A: Do the signals respond, when, and what do they carry?

- [x] (Clarisa, Nov 25)**[Must] A1. Response curve of each signal, person by person first.** Z-score each participant's curves, average over that participant's trials, then average over participants with an interval from resampling participants. Because grand averages can hide responses that differ between people (Domenico), also report the share of participants whose own response is clearly different from baseline, and show 6 individual participants next to the average.
  *Output:* one figure, four panels (EEG alpha, heart rate, breathing, skin), time on the x-axis, video on/off marked; plus the individual panels.
  *What we expect if all is well (textbook physiology):* occipital alpha drops shortly after onset; heart rate dips in the first seconds; skin conductance rises after 1–3 s and peaks later (possibly after the 10 s video); breathing is the least certain.
  **Done when:** for each signal we can say "responds / does not respond", from a test that compares each time point to baseline with a correction over time (permutation with sign flips over participants, keeping the largest value), and the share of responders is given. A signal that does not respond is reported as such, not dropped quietly. This is a sanity check for gate G1, not one of the main tests.
- [x] (Clarisa, Nov 25) **[Must] A2. When does each signal respond?** Measure onset and peak time of each average curve. Peak times of noisy curves are unstable, so use a robust measure (for example the time at which the curve reaches half of its peak) and get the uncertainty by leaving participants out one at a time (jackknife; Miller, Patterson & Ulrich 1998 describe this for response latencies; to check) or by resampling participants.
  *Output:* one table: signal, onset, peak, interval. One sentence: the order of the signals.
  **Done when:** the order is stated with intervals, and we say which pairs are clearly separated and which are not.
- [x] (Clarisa, Nov 25) **[Must] A3. When does each signal "know" the rating?** At each time point, inside each participant, correlate the signal's value with that trial's arousal rating (then valence); average over participants. This replaces "one 10 s average" by a curve over time, which answers Domenico's point that 10 s is too short for skin and too long for EEG.
  *Output:* one curve per signal: information about arousal against time. This tells A4 and step C which window to use for each signal.
  **Done when:** for each signal we have the window where the curve is above its shuffled-ratings band, or the statement that there is none, with and without the first second for EEG. Windows are chosen on discovery participants only.
  *Watch out:* after 10 s the person is rating, so movement and the act of rating itself can create a correlation. Mark that zone on the figure and do not use it for the main result.
- [x] (Clarisa, Dec 3) **[Must] A4. Does each signal alone predict the rating on unseen participants?** One ridge regression per signal (penalty chosen inside the training folds), with the windows from A3, both metrics, the negative controls, arousal (main) and valence (secondary).
  *Output:* the first rows of the main results table, next to the trivial baselines of section 6.
  **Done when:** each signal has a score, an interval and a chance band, on discovery.
  *`python -m section10.models`, `reports/2026-11-25_models_discovery.md`: arousal r = 0.08 (EEG), −0.04 (ECG), 0.04 (Resp), 0.11 (GSR); features of the freeze draft part 3, not A3 windows (A3 not done).*
- [x] (Clarisa, Dec 4) **[Should] A5. Are a person's responses a stable trait?** For each participant: response size and timing per signal. First compare odd and even trials of the same day (if this is not stable, nothing else can be). Then day 1 against day 2.
  *Output:* a small table of reliabilities (same day, across days) per signal.
  **Done when:** each number has an interval. Interpretation rule written beforehand: below 0.4 = not a trait at this trial count; above 0.7 = usable for personalisation in step B. Also report how lag relates to response size: a weak response tends to look like a late one, so an unstable lag may only reflect an unstable amplitude.
**Size is partly stable (across days: EEG alpha 0.72, heart rate 0.50, breathing 0.47, skin 0.54), timing is not (below 0.4, except heart rate 0.41-0.44 with wide intervals). Stable size does not show a link to ratings. See reports/2026-12-04_a5_trait_stability.md.
- [x] (Clarisa, Dec 4) **[Should] A6. EEG sensitivity check for muscle activity.** Repeat A3 and A4 for EEG with central and parietal channels only (drop the outer ring: frontal-polar, temporal, the lowest row), and check whether the muscle proxy (30–45 Hz power, 10.2) predicts the rating on its own. 
  **Done when:** the two EEG scores and the proxy score are side by side. If the score comes mostly from the outer ring, or the proxy alone does as well, we say that the EEG result may reflect face and neck muscles.
**Score survives without the outer ring (inner r 0.068, outer 0.071, occipital 0.086); the muscle proxy alone is at chance (0.020). Weak scores; movement is not excluded. See reports/2026-12-04_a6_muscle_check.md."
- [ ] **[Stretch] A7. Emotion categories.** Repeat A4 with the 12 emotion classes, using `default_emotion_label` (a property of the video) and the first self-report (a property of the person) as two separate targets. Not `final_emotion_label` if ratings are anywhere in the model. Cohort 1 has no self-reports.
  **Done when:** balanced accuracy against a shuffled baseline, for both targets.
- [ ] **[Stretch] A8. Skin conductance deconvolution.** Separate the slow level from the individual responses so that overlapping responses from consecutive videos can be told apart. Only if the simple "rise from baseline" feature turns out to be too contaminated by the previous trial.
  **Done when:** the deconvolved feature is compared with the simple one in A4.

### 10.4 Step B: Crowd or self?

Vocabulary used below, for a trial where participant *p* watches video *v*:
**own rating** = what *p* answered; **crowd rating** = the mean answer of the *other* participants for *v*; **deviation** = own − crowd.

Two facts that shape this step: (1) apart from the 9 neutral videos that everyone sees, videos were chosen from each participant's preferences (Domenico, not sure), so the crowd of a video is not a random sample of people; (2) for valence the video explains 74% of the variance, so step B is mainly about arousal.

- [x] (Volodya, 26 Nov; exploration by Ilyass, handed over 25 Nov) **[Must] B1. Build the three targets without leaks.** First version on all data: `d4_02_targets.py` (exploration only; rerun after the 16 Nov fix and update the report). For models, the crowd rating of a video is computed from **training participants only**, inside each fold, both as a target and as the "video mean" baseline, from per-participant z-scored ratings (10.1). Each participant counts once per video (repeated views averaged first). Keep only videos rated by at least 20 training participants (247 of 252 overall). Check whether videos are shared across cohorts; if cohorts rate differently, compute the crowd rating within cohort and say so.
  **Done when:** a test proves that changing a test participant's ratings does not change any crowd rating used for that fold.
  *`section10/crowd.py` (`fold_targets`), test in `tests/test_crowd.py`. Discovery: cohorts do not rate a video differently (between-cohort share of within-video variance 0.129, chance 0.137, p = 0.80, `results/crowd_discovery_cohorts.csv`), so cohorts are pooled; the 20-rater rule keeps about 70% of test trials on discovery (64 training participants per fold). `reports/2026-11-25_crowd_b4.md`.*
- [x] (Clarisa, Dec 4) **[Must] B2. How good can a prediction be? (ceilings)**
  (1) Reliability of the crowd rating: split the raters of each video in two random halves, correlate the two means over videos (repeat 100 times).
  (2) Reliability of the own rating: already measured from the 35 repeated pairs (arousal r = 0.34 [0.01, 0.60], valence r = 0.55; Selima, 19 Nov). Report it as a weak, probably pessimistic ceiling (neutral videos only).
  (3) The variance split (video 33%, person 9%, rest 58% for arousal) gives the best scores of the "video only" and "person only" baselines.
  *Output:* one small table of ceilings, drawn on the B4 figure.
  **Done when:** (1) is computed with an interval, and the three numbers are in one table.
- [~] (Volodya) **[Must] B3. The evaluation design: unseen participants, seen or unseen videos.** Two test situations matter most:
  - *unseen participant, seen video*: the usual setting. A model can succeed by recognising the video.
  - *unseen participant, unseen video*: success here means the signals carry emotion information that generalises to new videos.
  The two "seen participant" cells of the full 2 × 2 are **[Should]**.
  **Done when:** the splits function of section 3 produces these situations from the participant and video split files, and the trivial baselines of section 6 are computed in each.
  *`splits.fold_roles(unseen_videos=True)` + `split_files/video_folds.csv`, used by `section10/crowd.py`; baseline (c) in both situations (`results/crowd_discovery.csv`). Left: baselines (a) and (b), constant within a person, so only their pooled R² is meaningful.*
- [x] (Volodya, 26 Nov) **[Must] B4. Predict the three targets from physiology.** Same simple model as A4 (per signal and all together), three targets, both situations of B3.
  *Output:* the central figure of the project: a small grid, target × situation, with baselines and ceilings drawn in.
  *How to read it:* crowd rating predicted on unseen videos → the body carries emotion information about the stimulus. Deviation predicted → the body carries information about the personal experience. Crowd predicted only on seen videos → the model recognises videos.
  **Done when:** every cell has a score, an interval and the four negative controls.
  *Discovery, 26 Nov (`reports/2026-11-26_b4_discovery.md`, `figures/crowd_discovery.png`): Clarisa's A4 features, all signals together: B-crowd (unseen video) r = 0.066 [−0.016, 0.149], p = 0.055; B-deviation r = −0.008 [−0.049, 0.033], p = 0.67. Controls (b)–(d) in every cell: at chance on seen videos; on unseen videos B-crowd's control (b) pre-video only is as large as B-crowd itself (0.072, p = 0.053).*
- [X] (Clarisa, Dec 4) **[Must] B6. Personalisation curve.** For an unseen participant, allow *k* of their own first trials (k = 0, 5, 10, 20) and test on their later trials. Raw ratings here. Compare three models:
  (1) *rating style only*: the crowd model shifted by this person's mean rating on the k trials, no physiology of theirs;
  (2) *generic physiology*: the model trained on other people, plus the same shift;
  (3) *personal physiology*: model (2) plus a small person-specific correction learnt on the k trials.
  *Output:* one figure, score against k, three lines.
  *How to read it:* the gap between (1) and (2) is what physiology adds; the gap between (2) and (3) is what personalising the physiology adds. Without line (1), any "personalisation works" claim is empty, because knowing someone's rating style already helps a lot.
  **Done when:** the three lines have intervals; calibration trials are always earlier in time than test trials; feature z-scoring here uses only the calibration trials (not the whole day), so the curve reflects what a real-time system could do.
**Done on discovery (reports/2026-12-04_b6_personalisation.md): physiology adds nothing to the crowd model plus offset (gain +-0.012 R2 at every k); personalising loses 0.04-0.09 R2, as much as with shuffled physiology.
- [X] (Clarisa, Dec 5) **[Should] B5. The cleanest test of "self": double centring.** Remove from each rating the video's mean and the participant's mean. Do the same for each physiological feature. Then ask: when a person reacts *more than others to this video, and more than their own usual*, do they also rate it higher? This is the two-way fixed-effects model of panel econometrics, with intervals from resampling participants and a null from shuffling participants within each video.
  *Output:* one coefficient per signal with interval.
  **Done when:** stated for arousal and valence, on discovery then confirmation. A clear zero here is a publishable negative result.
**Done on discovery (reports/2026-12-05_b5_double_centring.md, results/stepB5/): all 16 double-centred slopes between -0.016 and +0.030 SD per SD (arousal and valence); a personal-deviation effect above about 0.05 SD per SD is excluded. One marginal exception, early breathing on arousal (+0.030 [+0.004, +0.057], Holm 0.048 within the target, about 0.10 over both targets), not used until a pre-onset placebo window is run. Confirmation after the freeze.
- [X] (Clarisa, Dec 5) **[Should] B7. "Expected" answers** (Domenico found this interesting, 17 Nov). Do people report what the video is supposed to make them feel? Labels part (no physiology): agreement between `default_emotion_label` / `expected_emotion_label` and the first self-report (~45% overall, Selima), per emotion, and for personalised (`emotinder`) against default videos. Physiology part: is the B4 deviation larger, or better predicted, on trials where the self-report disagrees with the expected label?
  **Done when:** one table (labels part) and, if B4 works, one comparison with interval. Cohort 1 has no self-reports: say so.
**Done on discovery (reports/2026-12-05_b7_expected_answers.md, results/stepB7/): 54 of 80 participants have self-reports (cohort 1 has none). The first report matches the expected label in 46.6% of trials [43.8, 49.3] against a chance of 8.5%, from 74% to 4% depending on the emotion (relaxation, disgust and neutral highest; surprise, excitement and guilt lowest). The personalised (emotinder) label predicts the report no better than the video's default label (50.5% against 52.2%). Emotinder videos agree far more than default-source videos (50.5% against 17.3%), but only 565 trials are default-source and how they were chosen is unknown, so this is not read as an effect of personalisation. When the report disagrees with the label, the valence rating is further from the crowd's (+0.05 to +0.06 SD, with both labels); arousal shows nothing. Physiology part not done: the B4 deviation prediction is at chance. Confirmation after the freeze.
- [ ] **[Should] B8. Personalisation across days.** Calibrate on day 1, test on day 2, for participants with two days.
  **Done when:** the same three lines as B6 for this setting. This is the realistic use case and links to A5.
- [X] (Clarisa, Dec 5) **[Should] B9. Do people differ in how their body relates to their ratings?** Allow the slope between a signal and the rating to vary per person; test whether this variation is real by comparing it with the variation obtained after shuffling, and check its stability on odd against even trials.
  **Done when:** one sentence per signal: "slopes differ between people: yes / no / cannot tell", with the numbers.
** Done on discovery (reports/2026-12-05_b9_slope_heterogeneity.md, version 2: detrended, circular-shift null, deviation analysis, day 1 vs day 2): EEG alpha: yes (SD of the true slopes 0.09-0.12, odd-even 0.38-0.53); heart rate: yes late, cannot tell early; breathing: cannot tell; skin: cannot tell. No feature survives removing the video's effect, so the differences concern the video-driven part of the signal-rating link; for late EEG alpha on arousal they go with the person's response size (A5), r = 0.33 [0.11, 0.52]. Small (R2 <= 0.12), not enough to personalise from 5-20 trials (B6). Confirmation after the freeze.
- [ ] **[Stretch] B10. Who deviates?** Relate each person's average distance from the crowd to age, gender, cohort and their resting-state features.
  **Done when:** one exploratory table, clearly labelled exploratory.

### 10.5 Step C: Do the signals add up?

- [x] (Volodya, 26 Nov) **[Must] C1. One "opinion" per signal.** For each signal, keep its out-of-fold prediction from A4/B4 (the prediction made for a participant by a model that never saw them). Each signal is thus reduced to one number per trial. All of step C works on these four numbers: this puts a 186-feature EEG and a 2-feature heart signal on equal footing and keeps the statistics simple.
  **Done when:** a table with four prediction columns per target exists, and a test confirms that each prediction comes from a model that did not see that participant. When these columns feed a second model, the folds are nested (the second model is also evaluated on unseen participants).
  *Rebuilt 26 Nov on Clarisa's A4 features (`section10/a4_features.py`, shared with step B; `python -m section10.step_c`): opinions in `data/models/step_c_opinions_<group>_<target>.csv.gz`, only signals with an A3 window (arousal: EEG, Resp, GSR; valence: ECG, Resp). No-leak test in `tests/test_section10.py`. `reports/2026-11-26_step_c.md`.*
- [x] (Volodya, 26 Nov) **[Must] C2. All combinations.** Score every subset of the four signals (15 subsets) for the main targets of step B.
  *Output:* one figure: score per subset, sorted, best single signal marked.
  **Done when:** the main test "all four against the best single" has its interval (resampling participants, paired).
  *Arousal: all three − best single (Resp) = +0.020 [−0.004, 0.046], one-sided p = 0.058 (`reports/2026-11-26_step_c.md`; `figures/step_c_discovery_subsets.png`). The 25 Nov version is replaced (bug in `combine.py`, old features). Crowd and deviation are C6, after B4.*
- [x] (Volodya, 26 Nov) **[Must] C3. Each signal's own contribution.** From the 15 scores, compute for each signal (a) its score alone, (b) what is lost when it is removed from the full set, (c) its average contribution over all orders of adding signals (Shapley value).
  *How to read it:* high alone but nothing lost when removed = redundant with the others. Low alone but a loss when removed = complementary.
  **Done when:** one table, four rows, three columns, intervals.
  *`results/step_c_discovery_contributions.csv`: only Resp loses something when removed (0.036 [0.012, 0.058]).*
- [x] (Selima, 4 Dec) **[Should] C4. Does respecting timing help?** Compare three ways of cutting the signals: (1) the same 1–10 s window for all; (2) each signal's own window from A3; (3) deliberately wrong windows (each signal gets another signal's window) as a control. This uses one window per signal for the whole group, so it does not need each person's lag to be stable (A5).
  **Done when:** three scores with intervals. Windows come from discovery participants, scores from confirmation.
  *Discovery only (confirmation closed): own A3 windows 0.091, same 1–10 s 0.110, wrong windows 0.079; own − same −0.019 [−0.042, 0.005]. Timing does not help. `section10/step_c4.py`, `reports/2026-12-04_c4_timing.md`.*
- [x] (Selima, 4 Dec) **[Should] C5. Redundant or complementary, measured directly.** On the four "opinions": (a) their correlations with each other after removing what the rating explains; (b) the information each pair shares with the rating, jointly against separately, with a Gaussian-copula estimate (Ince et al. 2017; to check) and a shuffled null; (c) a test for combination effects: add the products of pairs to the model and see if the score improves.
  **Done when:** for each pair, one word (redundant / independent / complementary) backed by a number and a null. A full partial information decomposition (Williams & Beer 2010; to check) is **[Stretch]**: the definitions disagree with each other and need care.
  *EEG–Resp (arousal) and ECG–Resp (valence) are independent, not redundant; no product term helps. `section10/step_c5.py`, `reports/2026-12-04_c5_redundancy.md`.*
- [x] (Selima, 4 Dec) **[Should] C6. Step B meets step C.** Redo C2–C3 separately for the crowd target (on unseen videos) and for the deviation target.
  *Output:* the synthesis figure of the project: which signals carry "video" information and which carry "person" information.
  **Done when:** the two contribution tables are side by side.
  *No signal carries crowd (unseen videos) or deviation information: every interval crosses 0. `section10/step_c6.py`, `figures/step_c6_discovery.png`, `reports/2026-12-04_c6_crowd_deviation.md`.*
- [x] (Selima, 4 Dec) **[Should] C7. Synchronisation between signals as a feature.** For each trial, measure how much two signals move together during the video, at the delay found in A2: for example EEG alpha against heart rate, heart rate against breathing. Then ask (a) does this coupling change with arousal, (b) does adding it improve the full model?
  *Watch out:* 10 s is very short to measure coupling, so each trial's value is noisy. Always compare with a null where signal 1 of a trial is paired with signal 2 of *another* trial of the same person.
  **Done when:** coupling against its null per pair, and the change in score when coupling features are added. A null here is likely; report it plainly.
  *Only EEG–heart rate is coupled above its null; no coupling follows arousal; adding couplings lowers the model (−0.005 [−0.010, −0.000]). `section10/step_c7.py`, `reports/2026-12-04_c7_coupling.md`.*
- [ ] **[Stretch] C8. A learnt model.** A small network on the time courses (one branch per signal, joined late), trained on the GPU in 1-hour pieces with checkpoints. Only worth it if the simple models show signal, and it must be judged with exactly the same splits, metrics and controls.
  **Done when:** it sits in the same results table. If it does not beat the simple model, that is the result.

### 10.6 Decision gates
*We need this part to ensure no outcome leaves us without a story. Each gate's outcome and decision is written in `reports/`, dated.*

- [X](Clarisa, Dec 4) **G1 (after A1–A4, by 24 Nov).** *Signals respond and at least one predicts ratings* → continue as planned.
  *Physiological changes occur during the video window, and some signals weakly predict self-reported ratings. See 'reports/2026-12-04_gate_g1.md
- [X] (Clarisa C, Dec 4)**G2 (after B2 and B4, by 24 Nov).** *Crowd predicted on unseen videos, deviation at chance* → the headline is "physiology tracks the stimulus, not the individual experience", supported by the ceilings of B2 and by B5.
 *Physiology showed weak crowd-rating prediction on unseen videos that did not exceed the pre-video control, and no link between a person's own extra physiological reaction and their extra rating (double-centred slopes within -0.02 to +0.03 SD per SD; personalising did not help); at the available rating reliability, individual-specific information was not detectable. See 'reports/2026-12-04_gate_g2.md
- [x] (Selima, 3 Dec) **G3 (after C2, by 24 Nov).** *All signals together do not beat the best single signal* → redundancy is the result: C3 and C5 explain it, and C4 and C7 become secondary.
  *Decided (updated 4 Dec, new A3 windows): EEG + Resp − Resp = +0.012 [−0.008, 0.033], p = 0.118, so the signals together do not beat the best single one; C5 shows they are independent, each just weak. See `reports/2026-12-03_gate_g3.md`.*
- [~] (Selima) **G4 (24 Nov, Stretch cutoff).** List which Should and Stretch tasks are dropped. Nothing new starts after this date.
  *Status in `reports/2026-12-04_gate_g4.md` (what was done after the cutoff); the list of dropped tasks is for the team to decide.*
  **Done when (all gates):** each outcome and decision is in `reports/`, dated; section 8's freeze dates hold.

### 10.7 Confirmation run and figures

- [~] (Volodya) **[Must] Run the frozen analysis once on the confirmation participants (25–26 Nov, keeper: Volodya).** No changes afterwards. If something must change, it is reported as a deviation from the plan.
  **Done when:** every main number in the PDF comes from confirmation, with the discovery number next to it in a supplementary table, and the 7 main tests are Holm-corrected.
  *Prepared (25 Nov): `JOB = "feature_table_confirmation"` builds the confirmation feature table (same code, folder `feature_table_confirmation/`); refused until the freeze file exists (test `tests/test_feature_table.py`). About 16,900 trials with a recording, about 20 minutes of GPU. Left: the one script that runs the frozen analysis.*
- [ ] **[Must] One script reproduces everything** (Domenico: the main goal). From the feature table to every figure and number of the PDF.
  **Done when:** the fresh-clone test of section 7 runs this script and gets the same figures.
- [ ] **[Must] Four figures** (the PDF needs at least two): (1) response curves with timings (A1–A3); (2) ceilings and the target × situation grid (B2, B4); (3) personalisation curve (B6); (4) combinations and contributions (C2, C3; crowd against deviation if C6 is done). A fifth panel can summarise the gates.
  **Done when:** each figure is made by one script and readable without the text.
- [x] (Volodya, 25 Nov) **[Must] Limitations paragraph.** At least: no eye data; stimulus properties not controlled (videos not in the dataset, the exact clip interval unknown); 10 s videos; videos chosen from participants' preferences; weak rating reliability (35 repeated pairs); self-reports as the only ground truth; one dataset.
  **Done when:** in the PDF.
  *In `paper/main.tex`, section 4.1: the list above, plus placeholder signal methods, timing shown only at group level to a few hundred ms, missing recordings, session-wide z-scoring, and the all-participant exploratory runs. Update it when section 4 or the freeze changes the methods.*
- [ ] **[Should] "What HABS could do next" paragraph**, since they may continue the work: longer videos or continuous ratings for coupling analyses; repeated videos by design to measure rating reliability; releasing video properties or links with clip intervals; fixing the eye-data timing to add pupil as the fast body signal.
  **Done when:** in the PDF and the talk.

### 10.8 Reading (2–3 hours each, before the Introduction section)

- [ ] **[Must] What does the dataset paper already report?** Ratings, variance between people, any decoding result, the label-refinement method (including cohort 1, which has no self-reports).
  **Done when:** a half-page note. Anything we planned that is already done there is marked.
- [ ] **[Should] Search for prior work on our three steps** and note 3–5 real references each: timing of body responses to emotional stimuli; predicting own rating vs group rating (also "stimulus leakage", "subject-independent emotion recognition", "idiographic"); combining physiological signals for emotion (comparable datasets with EEG and body signals exist, e.g. DEAP, Koelstra et al. 2012).
  **Done when:** each reference was opened and read by one of us, NEVER TAKEN FROM AN AI TOOL'S MEMORY, and always checked (plz).
