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
- Columns entering each signal's model, and their windows: **PROPOSED (26 Nov, Volodya: Clarisa's A4, `step_a4.py`, replaces the 25 Nov proposal)**. One column per signal and target: the mean of the curve z-scored within participant-day (no baseline subtraction) over the window A3 chose on discovery (bin centres, s; EEG without the first second). A signal without a window has no model for that target. Built for any group by `section10/a4_features.py`.
  | Signal | Curve | Arousal window | Valence window |
  |---|---|---|---|
  | EEG | `eeg_alpha_occipital` | 4.125–4.375 | none |
  | ECG | `heart_rate` | none | 1.875–4.375 |
  | Respiration | `breath_rate` | 2.875–3.375 | 7.625–9.625 |
  | GSR | `skin_fast` | 4.625 (one bin) | none |
  Open before freezing (Clarisa): A3 picked the windows on baseline-subtracted curves, A4 does not subtract the baseline; the windows are 0.25–0.5 s wide and were chosen on the same participants as A4's discovery scores.
- Trials kept: `has_recording` and not `not_1khz` (drops the 137 cohort 1 trials at 998–999 Hz) **and an arousal rating**. Quality drops (EEG `eeg_max_abs_uv` threshold, flat GSR: `gsr_range_us`, few beats or breaths): **TO DECIDE**; each analysis reports how many trials it drops.

## 4. Models
Ridge as in part 1, one model per signal (A4, B4). Combination of signals for C: **PROPOSED (25 Nov, Volodya; on the part 3 features from 26 Nov)**: the out-of-fold "opinions" of C1 (only the signals with a window: three for arousal) fed to a second ridge (same penalty search), nested: inside each outer fold the opinions of the training participants are themselves out-of-fold (inner `participant_folds(training participants, 5, seed=0)`); test opinions come from models fitted on all training participants. "Best single signal" = the single-signal subset with the highest observed score; test C = one-sided share of 2,000 paired participant resamples where all available signals minus best single is ≤ 0. Shapley values take the empty set as r = 0. `section10/combine.py`, run by `section10/step_c.py`.
Step B targets and model: **PROPOSED (25 Nov, Volodya; fixed before any B result; a stopped run of 25 Nov printed own and crowd on seen videos with the old features, never a main-test cell; the switch to A4 features on 26 Nov was decided for step A, not from B results)**. In each outer fold, crowd rating of a video = mean z-scored arousal of that fold's training participants (each once per video, repeated views averaged; a training trial's own participant left out of its crowd), only for videos rated by at least 20 training participants (rules part 1); deviation = own − crowd; built from all labelled trials of the group, cohorts pooled. Trials whose video has fewer raters are dropped from all three targets, so own, crowd and deviation are scored on the same trials. "Physiology" in the B tests = every signal with an arousal A3 window (26 Nov: EEG, Resp, GSR; Clarisa's A4 features, `section10/a4_features.py`) through the second ridge of C2 (same nesting; inner opinions from unseen-participant folds in both situations). Folds as in `step_a4.py`: `participant_folds(sorted participants with an arousal rating, 5, seed=0)`. Chance: 1,000 within-participant shuffles of the fold's target with refit, drawn inside each outer fold among its kept trials. `section10/crowd.py`.

## 5. Main tests (7, z-scored arousal, metric = within-participant r, Holm over the 7)
| Test | Prediction | Situation | Discovery analysis |
|---|---|---|---|
| A-EEG, A-ECG, A-Resp, A-GSR | each signal alone | unseen participant | A4 done (`reports/2026-11-25_models_discovery.md`) |
| B-crowd | crowd rating (B1, training participants only), all signals together | unseen participant + video | B4 done with controls (`reports/2026-11-26_b4_discovery.md`) |
| B-deviation | own − crowd, all signals together | unseen participant | B4 done with controls (same report) |
| C | all available signals (three for arousal: no heart-rate window) beat the best single one (one-sided, paired participant resamples) | unseen participant | C2 done on A4 features (`reports/2026-11-26_step_c.md`) |

## 6. Exploratory (labelled so in the PDF)
Everything not in part 5: valence, raw ratings, timing (A1–A3, A5), personalisation (B6, B8), emotion classes, the "seen participant" cells, part 2's runs, LaBraM and XGBoost models.

## 7. Confirmation run (keeper: Volodya)
1. Freeze commit (this file renamed); hash: **TO FILL**.
2. One GPU job with `JOB = "feature_table_confirmation"` (about 16,900 trials with a recording; at 0.06 s per trial, about 20 minutes). Download with `python -m section5.download_table`.
3. One script runs part 5 on confirmation with every choice above: `python step_a4.py` for the A tests (cannot read confirmation yet: `step_a.load` refuses it), `python -m section10.step_c confirmation` for C and `python -m section10.crowd confirmation` for the B tests (**PROPOSED**). The 1,000 shuffle refits use `section10/ridge.py`, the same ridge solved for all shuffles at once (tested equal to `evaluate.chance` with `baselines.ridge_predict`).
4. Results go next to their discovery values (supplementary table).

## 8. Deviations after the freeze
None yet.
