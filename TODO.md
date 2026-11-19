# TODO

Shared list. Pick what you want :) and have fuuuun

**How to use it**
- `[ ]` free · `[~] (name)` in progress · `[x] (name, date)` done.
- Before starting a task, mark it `[~]` with your name and push, so two people don't do the same thing.
- A box is done only when its **Done when** condition is true and someone else could check it.
- After each task, add a short note in `reports/` (`YYYY-MM-DD_topic.md`, 5-15 lines): what you did, what you found, what surprised you, what is still open etc etc. These notes become the "how we got there" part of the presentation.
- Found a new task or a problem? Add it here, in the right section.
- This list covers only what is needed **whatever direction we choose**. Experiments are added in section 10 after the choice.

**Rules that apply to every task**
- **No eye-tracker data** (gaze, pupil): banned by the organisers (until a news comes up...). Usable signals: EEG, ECG, respiration, GSR.
- **Splits are always grouped by participant.** Never a random split over trials.
- **Small, readable code.** One job per function, no classes unless needed, no options "for later".
- GPU jobs run only from `main`, one at a time, about 1 hour maximum. We can however run a trainig that lasts 8 hours, using checkpoints, and dividing it hour per hour. Test on `sample/` or one participant first.
- Labels come from `labels_train.csv`, not from the metadata JSON (different source).

---

## 0. Access and setup

- [x] Team registered, team key in the workflow, first GPU run works. (Volodya, 9 Nov)
- [ ] **Hugging Face access for each member.** One line per person below.
  **Done when:** each person can download `labels_train.csv` on their own machine.
  - [x] Volodya · [x] Ilyass (17 Nov) · [ ] Clarisa · [x] Selima
- [ ] **Repo access for each member** (Selima).
  **Done when:** each person has pushed one small commit (for example their name on this list).
  - [x] Volodya · [x] Ilyass (17 Nov) · [ ] Clarisa · [x] Selima (15 Nov)
- [~] (Selima) **Same Python environment for everyone** (Linux, macOS, Windows). Locally, install `starting_notebooks/requirements.txt` (it already adds scikit-learn, matplotlib and Jupyter to the root list). The root `requirements.txt` is what GPU jobs install: keep it minimal and pinned, and add a package there only when a GPU job needs it.
  **Done when:** each person runs `python process.py` on `sample/` and gets P001 alpha around 88.10 with strongest channel P9 around 266.7.
- [x] **Commit the meeting folder** (now `meetings/meeting_2026-11-11/`) without the LaTeX build files, which are in `.gitignore`. (Volodya, 14 Nov)
- [ ] **Download a small working subset locally:** `labels_train.csv`, `participants_train.csv`, `markers.csv`, and the PREPROCESSED emotion-video files of 3-5 participants (about 1 GB), into `data/` (ignored by git). Pick participants from different cohorts, and at least one with two days.
  **Done when:** a short "Getting the data" section in the README (not in `data/`, which git ignores) gives the exact `hf download` commands and the participant IDs, and a second person has reproduced it.
- [ ] **Retrieve one GPU job output.** The steps are in the template README, section 6: the results link (SAS URL) came back in the `@HABS Bot` DM; then `export HABS_SAS='<link>'` and `habs ls`, `habs get`. Remaining unknown: the size limit of `out_dir`.
  **Done when:** a file written by a GPU job is on a laptop, and the size limit is known (or "none found" is written here).

## 1. Questions to settle with the organisers or mentor

Ask in one message where possible. Write each answer here next to the question.

- [ ] Does the eye-data ban cover pupil size too? (We assume yes.)
- [ ] What are the 29 held-out participants used for? Is there any final evaluation on them?
- [ ] Is there a list of people with several participant IDs? Without it, we cannot guarantee that the same person is never in both train and test.
- [ ] Where is the documentation of `PREPROCESSED/` (exact filters, ICA settings, what was removed)?
  *Partial answer (Kévin, Slack, 10 Nov):* ICA = eegprep's Picard (`eeg_picard()`, a port of EEGLAB's), components labelled by ICLabel and removed above these probabilities: eye 0.75, muscle 0.90, line noise 0.90, channel noise 0.90. The components are not available for download. Still unknown: filters, reference, bad-channel interpolation, resampling, and where a written document is.
- [ ] What does `rating_tool = default` vs `emotinder` mean in the metadata, and is it the same thing as `expected_emotion_source` in the labels?
- [ ] ECG is labelled mV but has an offset near −9454 and a spread near 155: what is the real unit?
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
- [ ] **Order effects.** Do ratings drift with `video_presentation_order` (fatigue, boredom, as Domenico mentioned)?
  **Done when:** one plot of mean arousal against position, per cohort.

## 3. Shared code (keep it tiny plz)

Target: three small files that every experiment imports, so nobody rewrites loading or splitting.

- [ ] **`trials.py`: one clean trial table.** One row per trial with participant, day, cohort, video, ratings, and the onset and offset of the video in seconds inside the recording file. Onset = event `onset_s` − segment `metadata_time_origin_s` (see DATASET.md).
  **Done when:** (1) for 3 participants, the number of matched trials equals the number of rows in the labels; (2) every onset falls inside the file; (3) video durations are close to 10 s; (4) repeated videos get distinct rows (the trial key is participant + day + marker, not the filename).
- [ ] **`epochs.py`: cut one trial out of a file without loading everything.** Input: file, channels, start, end. Output: a small array. Read only the channels and the time window needed (a full file takes close to 1 GB in memory). Downsample: EEG to 250 Hz (it is already filtered below 48 Hz), ECG to 250 Hz, respiration and GSR to 25-50 Hz.
  **Done when:** on one file, the result equals what `load_bdf` gives for the same window, and memory stays under about 500 MB.
- [ ] **`splits.py`: participant-grouped splits.** One function returning fixed folds from a seed. A second option: unseen participants **and** unseen videos (needed to tell "recognises the video" from "recognises the emotion").
  **Done when:** a test proves that no participant (and, in the second mode, no video) appears on both sides, and the same seed gives the same folds on two machines.
- [ ] **Sanity test of the timing.** Average the EEG over all trials of one participant around video onset.
  **Done when:** a visual response appears in occipital channels within about 100-200 ms after onset. If it does not, our timing is wrong and nothing downstream can be trusted.
- [ ] **Three tests, run with one command.** Trial count, no-leak split, epoch equality.
  **Done when:** `pytest` passes on a fresh clone with the sample data.

## 4. Know each signal (one person per signal, 3-5 participants)

For each signal: plot raw traces, find what is broken, propose the simplest features. One report each.

- [ ] **EEG.** Check amplitude range per channel, flat or noisy channels, and how many trials exceed a threshold (the cleaned artefact data still reaches ±600-870 µV at O1 on P001). Candidate features: power per band (theta, alpha, beta) per region, relative to the seconds before the video.
  **Done when:** a rule for rejecting bad trials is written, with the share of trials it removes per participant.
- [ ] **ECG.** High-pass filter before detecting heartbeats (there is a large constant offset). Check detected beats by eye on 20 random trials. Candidate features: mean heart rate during the video, change from the seconds before. A 10 s video holds only 10-15 beats, so heart-rate-variability measures are not reliable here.
  **Done when:** heart rate is between 40 and 150 bpm for over 95% of trials, and the failures are understood.
- [ ] **Respiration.** Arbitrary units, so use only rate and relative depth. A 10 s video holds 2-3 breaths.
  **Done when:** breathing rate is between 6 and 30 per minute for over 95% of trials.
- [ ] **GSR (skin conductance).** Slow signal: the response starts 1-3 s after an event and lasts several seconds, so it spills into the rating period and the next trial (videos start about every 21 s). Check the small fast ripple seen on P001. Candidate features: level before the video, rise during and just after it.
  **Done when:** an average response curve from −5 s to +20 s around onset is plotted for these participants, and we know whether the response has returned to baseline before the next video. (The analysis windows themselves are chosen later, in the experiments.)
- [ ] **Baseline window.** Decide what "before the video" means for all signals (for example the last 2-3 s before onset) and check that this window is free (no rating still in progress).
  **Done when:** one written decision used by all features.

## 5. One feature table for everyone (the only heavy GPU job)

- [ ] **Decide the content.** Per trial: (1) the summary features from section 4 per window (before the video, early, late); (2) the time course of each signal on a coarse common grid (for example 4 points per second, from −5 s to +20 s around onset, cut at the next video); (3) quality flags per signal as columns, never applied silently. Estimate the size first (27,000 trials x 100 points x about 25 curves in 32-bit floats around 270 MB).
  **Done when:** the list of columns is written and the estimated size is below what we can retrieve from a job.
- [ ] **Write the job as a loop that can resume.** Process one participant at a time, save one small file per participant, skip those already done. With a 1-hour limit and one job at a time, a job that restarts from zero will never finish.
  **Done when:** the job runs locally on 3 participants, and killing and restarting it loses at most one participant.
- [ ] **Time it before launching.** Measure seconds per participant locally, then on a 10-participant GPU run.
  **Done when:** we know how many 1-hour jobs the full dataset needs.
- [ ] **Run on everything and check the result.**
  **Done when:** the table has a row for every labelled trial or a logged reason why not, the share of missing values per column is reported, and the features of P001 match those computed locally.
- [ ] **Describe the table** in a short data dictionary (column, unit, how it is computed, window).
  **Done when:** someone who did not write the job can use the table without asking questions.

## 6. Baselines and evaluation rules (before any real experiment)

- [ ] **Write the evaluation rules on half a page.** Target (arousal first), split, metrics, and what counts as "better than chance". Write this before looking at results, so we cannot adjust the rules to the outcome. The experiment section will add to this file (main tests, discovery/confirmation split), so keep it as one file.
  **Done when:** the file is committed and all four of us have read it.
- [ ] **Trivial baselines.** (a) Always predict the mean; (b) predict the participant's mean; (c) predict the video's mean rating, computed from **training participants only**. No physiology at all.
  **Done when:** a table gives the score of each under both split modes. Baseline (c) is the one to beat: a model that does not beat it has only learnt the video.
- [ ] **Uncertainty method.** Confidence intervals by resampling **participants**, not trials (trials of one person are not independent). For "is it above chance", shuffle the labels within each participant and recompute.
  **Done when:** one small function does this, and every number in our tables uses it.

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

- [ ] **PDF summary skeleton** (2-5 pages: Abstract, Introduction, Methods, Results, Discussion, at least 2 figures). Write Methods for sections 2-6 as soon as they are done.
  **Done when:** the template compiles and the dataset and split paragraphs are drafted.
- [ ] **Presentation skeleton** with the required parts: how we got there, what confused us, where AI helped or failed, what we would do with 4 more weeks.
  **Done when:** the slide titles exist and each has an owner for its content.
- [ ] **Final README** (the 1-2 key documents the judges will open).
  **Done when:** it states the question, the main result with one figure, and how to reproduce it.
- [ ] **Plan the last week backwards.** Freeze experiments on 25 Nov, figures on 27 Nov, record the talk on 28-29 Nov, keep 30 Nov as margin.
  **Done when:** these dates are agreed, or changed, by all four.

## 9. Choose the direction (before 15 Nov)

- [x] Decide on the research ropic (14 Nov) 
- [~] Decide, and write the research question in one sentence at the top of the README.
  **Done when:** the sentence is in the README and section 10 below has its first tasks.

## 10. Experiments

Chosen 14 November

Priority tags: **[Must]** = the minimum for a complete story; **[Should]** = makes it convincing; **[Stretch]** = only if the Musts are done by 23 Nov.

Dependencies: 10.1 and 10.2 come first.

### 10.1 Rules for the experiments (to apply everywhere)

- [ ] **[Must] Split participants once into "discovery" (25%) and "confirmation" (75%)**, at random with a fixed seed, balanced by cohort. Save the list in a small CSV in the repo. Every choice (windows, features, models, thresholds) is made on discovery only. Confirmation is used once, at the end, with the choices frozen. This is what lets us say our results are not the product of trying many things.
  **Done when:** the CSV is committed, both groups have every cohort and no participant ID is in both.
- [ ] **[Must] Freeze file.** Before touching confirmation, write `reports/frozen_choices.md`: features, windows, models, metrics, the list of main tests. Commit it. The commit hash goes in the PDF
  **Done when:** the file is committed before the first confirmation run, and git history proves the order
- [ ] **[Must] Fix the main tests, and keep them few** Proposed (5): 
  A: each signal's response differs from baseline
  A: each signal's score for arousal is above chance on unseen participants.
  B: physiology predicts the crowd rating on unseen videos
  B: physiology predicts the personal deviation.
  C: all signals together beat the best single signal.
  Everything else is labelled "exploratory" in the PDF. Correct the main tests for multiple comparisons (Holm).
  **Done when:** the list is in the evaluation rules file of section 6
- [ ] **[Must] Two metrics for every prediction, always both.** 
  (1) *Within-participant correlation*: correlate predicted and true ratings inside each test participant, then average. It measures "does the model follow this person's ups and downs".
  (2) *Pooled error* (R² and MAE over all test trials). It also counts each person's general level. If they actually disagree it can be informative.
  **Done when:** one function returns both, with a participant-resampled interval.
- [ ] **[Must] Standardising rules.** 
  Features: z-score inside each participant-day (uses no labels, so it is allowed for unseen participants).
  Ratings: keep raw for the main analysis; repeat with ratings z-scored per participant as a second analysis (it removes rating style).
  **Done when:** written in the evaluation rules; both variants exist for the baseline table.
- [ ] **[Must] Leak-proof robustness check: leave one cohort out.** People with several IDs are spread *across* cohorts, so training on four cohorts and testing on the fifth guarantees no person is on both sides, even without the list of duplicates.
  **Done when:** every main result has a leave-one-cohort-out version in a supplementary table.
- [ ] **[Must] Four negative controls, run with every model.** They should all give chance; if one does not, we have a leak or a confound.
  (a) Shuffle ratings within participant.
  (b) Predict the rating from the seconds *before* the video only. 
  (c) Predict the rating of trial *n* from the signals of trial *n+1*. 
  (d) Predict from trial position alone (no physiology): this measures how much drift and fatigue explain.
  **Done when:** a table with the four controls sits next to each main result. If (b), (c) or (d) are above chance, add trial position and the previous trial's rating as covariates and report both versions.

### 10.2 What the direction adds to the shared feature table (section 5)

- [ ] **[Must] Time courses and not only one number per trial.** Per trial, on a common grid of 4 points per second from -5s to +20s around video onset (cut at the next video's onset if it comes earlier):
  - heart rate (from beat-to-beat intervals, interpolated)
  - breathing rate and breathing depth
  - skin conductance, both the slow level and the fast part (for instance after removing the slow trend)
  - EEG power in theta (4-7 Hz), alpha (8-12 Hz) and beta (13-30 Hz), averaged over about 6 regions (frontal, central, temporal left/right, parietal, occipital). No gamma: the data are filtered below 48 Hz.
  Rough size: 27,000 trials x 100 time points x about 25 curves in 32-bit numbers around 270 MB. Reduce to 2 points per sec if too large to retrieve.
  **Done when:** the size is confirmed on 10 participants, and the curves of P001 look like the plots of section 4.
- [ ] **[Must] Window summaries per channel for EEG** (62 channels x 3 bands x 3 windows: before, early 0-3 s, late 3-10 s), for the decoding models.
  **Done when:** columns are in the data dictionary.
- [ ] **[Must] Quality flags per trial and per signal** (bad beats, flat signal, EEG amplitude above the threshold of section 4), stored as columns, not applied silently.
  **Done when:** every analysis states how many trials it dropped and why.

### 10.3 Step A: Do the signals respond, when, and what do they carry ? 

- [ ] **[Must] A1. Average response curve of each signal.** For each participant, average over trials, average over participants, with an interval from resampling participants. 
  *output:* one figure, four panels (EEG alpha, heart rate, breathing, skin), time on the x-axis, video on/off marked.
  *What we expect if all is well (textbook physiology):* ...
  **Done when:** 
- [ ] **[] ...**
  **Done when:** ...
- [ ] **[] ...**
  **Done when:** ...

### 10.4 Step B: Crowd or self ? 

- [ ] **[] ...**
  **Done when:** ...
- [ ] **[] ...**
  **Done when:** ...
- [ ] **[] ...**
  **Done when:** ...

### 10.5 Step C: Do the signals add up ?

- [ ] **[] ...**
  **Done when:** ...
- [ ] **[] ...**
  **Done when:** ...
- [ ] **[] ...**
  **Done when:** ...

### 10.6 Decision gates !
*We need this part to ensure no outcome leaves us without a story.*

- [ ] **[] ...**
  **Done when:** ...
- [ ] **[] ...**
  **Done when:** ...
- [ ] **[] ...**
  **Done when:** ...

### 10.7 Confirmation run and figures

- [ ] **[] ...**
  **Done when:** ...
- [ ] **[] ...**
  **Done when:** ...
- [ ] **[] ...**
  **Done when:** ...

### 10.8 Reading (2~3 hours each, before the Introduction section)

- [ ] **[Must] What does the dataset paper already report ?**
Ratings, variance between people, any decodign result, etc
  **Done when:** a half page note. Anythinng we planned that is already done there is marked
- [ ] **[Should] Search for prior work on our three steps**
and note 3-5 real references each: timing of the body responses to emotoinal stimuli, predicting own rating vs group rating (also "stimulus leakage", "subject-independent emotion recognition", "ideographic"). Combining physiological signals for emotion (comparable datasets with EEG and body signals exist, ex DEAP, Koelstra et al. 2012).
  **Done when:** each refreence was opened and read byo ne of us, NEVER TAKEN FROM AN AI TOOL'S MEMORY, and always checkde (plz)