# Frozen choices — DRAFT, NOT FROZEN

Draft of 25 Nov 2026 (Volodya). **This file freezes nothing.** Freezing = renaming it to `reports/frozen_choices.md` in one commit; that file opens the confirmation group in `splits.py`, so it must not exist before every **TO DECIDE** below is filled. The hash of that commit goes in the PDF. Any change after it is a dated deviation in part 8.

## 0. Checklist before the freeze commit
- [ ] Every **TO DECIDE** filled, with who decided it and on which data (discovery only).
- [x] Part 2 (deviation) confirmed with Ilyass (25 Nov).
- [ ] `reports/evaluation_rules.md` copied unchanged into part 1, or its changes dated.
- [ ] The analysis script of part 7 exists and runs on discovery.

## 1. Rules (from `reports/evaluation_rules.md`, commit c47ed2b; copied in full at the freeze)
Choices made on the 80 discovery participants only. Main target: arousal z-scored within participant; secondary: raw arousal, valence. Features z-scored within participant-day. EEG windows start 1 s after onset; no window after the video's end (≈ 10.25 s). Ridge regression, penalty from `ALPHAS = logspace(-3, 3, 7)` by an inner 5-fold CV grouped by participant inside the training folds (`baselines.py`); missing values = median of the training fold. Outer folds `participant_folds(participants(group), 5, seed=0)`; two situations: unseen participant, unseen participant + unseen video. Both metrics (within-participant r, pooled R² and MAE), 95% intervals from 2,000 participant resamples, chance from 1,000 within-participant shuffles with refit (`evaluate.py`). Baselines (a), (b), (c) and controls (a)–(d) next to every main result. Cohort 5 never a test fold alone.

## 2. Deviation: confirmation ratings already used (confirmed with Ilyass, 25 Nov)
From 23 Nov (`ff3dc6a`) to 25 Nov, the jobs that build the D6 table (`JOB` = `d6`, `labram_models`, `d6_residual`, `e1_models`, `e2_models`, `e3a_models`, `e3b_models`) ran with `ALL_PARTICIPANTS = True`: models fitted and scored on the ratings of all 317 participants, confirmation included. No train/test leak inside a run (a test participant is never in its fold's training set; penalties chosen on training participants only), but three choices were made after seeing these results:
1. fusion by a ridge with one penalty per block (EEG, body signals) instead of one common penalty;
2. the EEG representation: 62-channel covariance, then LaBraM embeddings, then band power (5 bands × 62 channels);
3. the model types: ridge, RBF kernel, XGBoost.

Consequences: these results are **exploratory** (one sentence in the PDF). None of the three choices may be frozen as "chosen on discovery": if one is used below, it is marked "seen on confirmation" and its confirmation result is not a confirmation. The 7 main tests (part 5) keep the rules written on 22 Nov (`c47ed2b`), before these runs. `ALL_PARTICIPANTS = False` is the default on main from 25 Nov.

## 3. Features
- Source: the feature table (`feature_table.py`, `reports/feature_table_dictionary.md`) at the freeze commit. Confirmation is built by the same code (`JOB = "feature_table_confirmation"`) only after the freeze.
- Placeholder methods (beat and breath detection, GSR fast part, `pre` = −3 to 0 s) are frozen as they are, unless section 4 replaces them before the freeze: **TO DECIDE**.
- Columns entering each signal's model, and their windows (from A3, discovery): **TO DECIDE**
  | Signal | Columns | Window |
  |---|---|---|
  | EEG | TO DECIDE (e.g. `eeg_<band>_<channel>_late`, 186 columns) | TO DECIDE |
  | ECG | TO DECIDE (e.g. `heart_rate_early`, `heart_rate_late`, change from `pre`) | TO DECIDE |
  | Respiration | TO DECIDE (`breath_rate_*`, `breath_depth_*`) | TO DECIDE |
  | GSR | TO DECIDE (`skin_level_*`, `skin_fast_*`) | TO DECIDE |
- Trials kept: `has_recording` and not `not_1khz`. Quality drops (EEG `eeg_max_abs_uv` threshold, flat GSR: `gsr_range_us`, few beats or breaths): **TO DECIDE**; each analysis reports how many trials it drops.

## 4. Models
Ridge as in part 1, one model per signal (A4, B4). Combination of signals for C: **TO DECIDE** (planned: the four out-of-fold "opinions" of C1 fed to a second ridge, nested folds).

## 5. Main tests (7, z-scored arousal, metric = within-participant r, Holm over the 7)
| Test | Prediction | Situation | Discovery analysis |
|---|---|---|---|
| A-EEG, A-ECG, A-Resp, A-GSR | each signal alone | unseen participant | A4: not done |
| B-crowd | crowd rating (B1, training participants only) | unseen participant + video | B4: not done |
| B-deviation | own − crowd | unseen participant | B4: not done |
| C | all four beat the best single one (one-sided, paired participant resamples) | unseen participant | C2: not done |

## 6. Exploratory (labelled so in the PDF)
Everything not in part 5: valence, raw ratings, timing (A1–A3, A5), personalisation (B6, B8), emotion classes, the "seen participant" cells, part 2's runs, LaBraM and XGBoost models.

## 7. Confirmation run (keeper: Volodya)
1. Freeze commit (this file renamed); hash: **TO FILL**.
2. One GPU job with `JOB = "feature_table_confirmation"` (about 16,900 trials with a recording; at 0.06 s per trial, about 20 minutes). Download with `python -m section5.download_table`.
3. One script runs part 5 on confirmation with every choice above: **TO WRITE** (TODO 10.7, "one script reproduces everything").
4. Results go next to their discovery values (supplementary table).

## 8. Deviations after the freeze
None yet.
