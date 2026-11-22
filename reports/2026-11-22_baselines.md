# Evaluation function, trivial baselines, controls (a) and (d) (22 Nov, Volodya)

**What I did.** `evaluate.py` scores any predictor `predict(train, test, target)` as in `reports/evaluation_rules.md`: within-participant r (participants with < 5 test trials or a constant side left out and counted), pooled R² and MAE, 95% intervals from 2,000 participant resamples, chance from 1,000 within-participant shuffles with refit (this is also control (a)). `baselines.py` holds the three baselines and control (d) (ridge on trial position, penalty from an inner participant-grouped CV; position = order of onsets in the recording, which equals `video_presentation_order` in 100% of discovery trials of cohorts 2-5, and also covers cohort 1). Toy tests: `tests/test_evaluate.py`. Table: `results/baselines.csv` from `section6/baselines_table.py` (discovery, 79 participants with a recording, 6,066 trials; the unseen-video mode tests 1,228 of them).

| z-scored arousal | unseen participant: r within | R² | MAE | unseen participant + video: R² |
|---|---|---|---|---|
| (a) overall mean | — | 0.00 | 0.86 | -0.01 |
| (b) own mean, ORACLE | — | 0.00 | 0.86 | 0.09 |
| (c) video mean (training) | **0.55** [0.50, 0.60] | **0.31** [0.24, 0.36] | 0.67 | -0.01 (= a) |
| control (d) position | -0.03 [-0.07, 0.01] | 0.00 | 0.86 | -0.01 |

Raw arousal gives the same picture: (c) r 0.55, R² 0.26, MAE 1.67; (b) oracle R² 0.11.

**What I found.** The bar is high: knowing only the video (from other people) already gives r = 0.55 inside each person, close to Selima's 33% "video" share of arousal variance. Physiology must beat this on unseen participants. With unseen videos, (c) has nothing to use and equals (a), as expected. Trial position predicts nothing (control (d) at or below chance), so drift is not a worry for arousal so far.

**What surprised me.** (1) A first run gave constant predictors a within-participant r of 0.0 instead of "undefined": `np.std` of a constant float array can be 1e-16. Fixed (exact max = min check) and tested. (2) Control (d) on raw arousal with unseen videos is *below* zero, r = -0.10 [-0.17, -0.03]: the slope learnt on other people points the wrong way inside test people. Perhaps cohorts drift in opposite directions (hinted by the unfinished order-effects analysis; not checked). Below chance, so not a leak.

**Still open.** Controls (b) and (c) need physiology (A4). (b) for an unseen participant can only be an oracle; it is shown as a reference, not a baseline to beat. p = share of shuffles at least as good (rules), so 0.000 means "none of 1,000".
