# Each signal alone, negative controls, signals together, on discovery (25 Nov, Volodya)

**What I did.** `python -m section10.models` (about 20 min), then `python -m section10.figures`. Unseen participants (`participant_folds(participants(), 5, seed=0)`), arousal z-scored within participant (main) and valence (secondary). One ridge per signal on the features of the freeze draft part 3 (PROPOSED, fixed before any result: EEG band × channel early and late, 372 columns; ECG, Resp, GSR early and late minus pre, 2/4/4 columns; z-scored within participant-day), penalty from the inner participant-grouped CV, chance from 1,000 within-participant shuffles with refit. Controls (b) `pre` columns only, (c) the next trial's features. C2: second ridge on the out-of-fold opinions, nested; C3 from the 15 subset scores with 2,000 paired participant resamples. Trials: 6,966 labelled → 6,066 with a recording → **5,929** at 1 kHz (drops the 137 cohort 1 trials at 998–999 Hz), all rated; control (c) 5,799 (last trial of each recording has no next one). Results: `results/models_discovery.csv`, `_contributions.csv`, `_drops.csv`; `figures/models_discovery_signals.png`, `_subsets.png`; opinions (C1, with ratings) in `data/models/`. Tests: `tests/test_section10.py` (batched ridge = `evaluate.chance` with `baselines.ridge_predict`; no opinion has seen its participant).

**The 7 main tests (z-scored arousal, within-participant r, raw p, no Holm yet).** Baseline (c), video mean: r = 0.55 [0.50, 0.60].
| Test | r [95% interval] | raw p | Pooled R² |
|---|---|---|---|
| A-EEG | 0.081 [0.047, 0.117] | < 0.001 | −0.012 |
| A-ECG | −0.041 [−0.075, −0.008] | 0.976 | −0.001 |
| A-Resp | 0.038 [0.011, 0.065] | 0.017 | 0.002 |
| A-GSR | 0.107 [0.071, 0.146] | < 0.001 | 0.013 |
| B-crowd, B-deviation | not run: wait for B1/B4 (Ilyass) | | |
| C: all four − best single (GSR) | **wrong, see correction below** | | |

Controls (arousal): (c) at chance for all four signals (p ≥ 0.16); (b) at chance for EEG, ECG, GSR, but **not for Resp: r = 0.035, p = 0.028**, as large as Resp's own A4 score. Valence: every signal above chance (r 0.036–0.063), all (b) and (c) controls at chance. C3, arousal (Shapley share of r): GSR 0.070, EEG 0.033, Resp 0.008, ECG 0.002; only GSR (0.057 [0.020, 0.093]) and EEG (0.009 [0.001, 0.019]) lose something when removed.

**Gates, PROPOSED (you decide).** G1: the prediction half is met (EEG and GSR predict arousal on unseen participants); the "signals respond" half waits for A1 (Clarisa). G2: cannot be evaluated before B4. G3: all four signals do not beat GSR alone → redundancy is the result: C3 (and C5) explain it, C4 and C7 become secondary.

**What surprised me.** (1) Physiology is far below the video mean (0.11 against 0.55). (2) The ECG model points the wrong way on unseen people (r < 0); the second ridge flips its sign, so the ECG single-signal subset in C2 is +0.023, not −0.041. (3) EEG has a positive within-participant r but a negative pooled R²: it follows a person's ups and downs a little, but gets the level wrong. (4) GSR: 4 participants have a constant prediction (all GSR features NaN, flat sensor → training median), so they are left out of its r.

**Still open.** Resp control (b) is above chance: the rules (part 7) ask for a second version with trial position and the previous trial's rating as covariates. Not done; until then Resp's A4 result cannot be told apart from a pre-video effect. B tests and C6 after B1/B4. One EEG refit takes 58 s on a laptop, so the chance level uses `section10/ridge.py` (the same ridge solved for all shuffles at once).

**Correction (25 Nov, evening).** Replaced on 26 Nov by `reports/2026-11-26_step_c.md` (step C on Clarisa's A4 features). The C2 subsets of 2–4 signals, C3 and test C above came from a bug in `section10/combine.py` (see `reports/2026-11-25_crowd_b4.md`); they will be replaced after the rerun. A4 and the controls are unchanged.
