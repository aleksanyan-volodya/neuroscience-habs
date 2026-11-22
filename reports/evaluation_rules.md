# Evaluation rules

Written 22 Nov 2026, **before any result on our main targets**, so that the rules cannot be fitted to the outcome. One file for TODO section 6 and the rules of 10.1. A change after this date is dated and gives its reason. The frozen version is copied into `reports/frozen_choices.md` before the confirmation run.

## 1. Who is analysed
- **Discovery** (80 participants, `split_files/participants.csv`) for every choice: windows, features, models, thresholds. Load trials with `load_trials()` (discovery by default).
- **Confirmation** (237) once, at the end, with every choice copied from `reports/frozen_choices.md`; the same cross-validation is run inside the confirmation group. Keeper: Volodya.
- Trials without a released recording (`has_recording` False) are left out of every physiology analysis; quality flags are columns, and each analysis states how many trials it dropped and why.
- **Cohort 5** (14 participants, about 22 trials each) is kept in every analysis and spread over the folds like the other cohorts. It is never a test fold on its own; the leave-one-cohort-out table uses cohorts 1–4 as test folds.

## 2. Targets
- **Main:** arousal, **z-scored within each participant** over all of that participant's labelled trials. This removes rating style and the whole-number scale of cohort 1.
- **Secondary:** raw arousal; valence (z-scored and raw). B6 uses raw ratings, because rating style is what it calibrates.
- Step B: **crowd rating** of a video = mean z-scored rating of the *training* participants (repeated views averaged first, at least 20 raters); **deviation** = own − crowd. *Not the same thing:* the deviation removes the video's mean, the z-score removes the person's mean and spread, double centring (B5) removes both.

## 3. Features
- Every feature is **z-scored within each participant-day** (one recording). This uses the whole session but no rating, so it is allowed for unseen participants; Methods says so (a real-time system could not do it, see B6).
- **Onset response:** EEG emotion windows start **1 s after video onset**. A3 shows each EEG result with and without the first second.
- Windows end at the video's end (about 10.25 s); the rating period after it (movement, the act of rating) is never used for a main result.

## 4. Models and cross-validation
- Simple models only: **ridge regression**. Its penalty is chosen by an inner cross-validation **grouped by participant, inside the training folds**. Nothing (penalty, imputation, scaling, feature choice) is fitted on test trials.
- A missing feature is replaced by the median of the training fold.
- Outer folds: `participant_folds(participants(), 5, seed=0)` from `splits.py` (balanced by cohort).
- Two test situations (B3): **unseen participant** (`fold_roles` default) and **unseen participant + unseen video** (`unseen_videos=True`; a theme's 3 clips stay together).

## 5. Metrics, intervals, chance
- **Always both metrics:** (1) **within-participant correlation**: Pearson r between predicted and true ratings inside each test participant, then the mean over participants (participants with fewer than 5 test trials or constant ratings are left out of (1), and their number is reported); (2) **pooled R² and MAE** over all test trials.
- **Intervals:** 95% from resampling **participants** (2,000 resamples), never trials.
- **Chance:** shuffle the ratings **within each participant** (1,000 times) and refit; p = share of shuffles at least as good as the real score.
- **Trivial baselines**, always in the same table: (a) the mean, (b) the participant's mean, (c) the video's mean from **training participants only**. A model must beat (c) to claim more than recognising the video.

## 6. Main tests (7, all on z-scored arousal, metric (1))
- **A** (4): each signal (EEG, ECG, respiration, GSR) predicts above chance on unseen participants.
- **B** (2): physiology predicts the crowd rating on unseen videos; physiology predicts the deviation.
- **C** (1): all signals together beat the best single signal (one-sided, participant-resampled difference).

Holm correction over these 7. Everything else (valence, timing, personalisation, emotion classes, the "seen participant" cells) is **exploratory** and labelled so in the PDF. "Each signal responds to the video" is a sanity check for gate G1, not a main test.

## 7. Negative controls (next to every main result)
(a) ratings shuffled within participant; (b) the seconds *before* the video only; (c) trial *n*'s rating from trial *n+1*'s signals; (d) trial position only (cohort 1: order of onsets). All should be at chance. If (b), (c) or (d) is not, the result is reported again with trial position and the previous trial's rating as covariates.
