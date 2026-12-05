# B5. Double centring: does a person's extra reaction go with their extra rating? (discovery, exploratory)

Clarisa, 5 Dec 2026. Script: `step_b5.py`. Results: `results/stepB5/`. **Results section below is empty until the script has been run on the discovery table.**

## Question
When a person reacts more than others to a video, and more than their own usual, do they also rate it higher? A clear zero is a publishable negative result (10.4, B5). This is the sharpest test of "self" and the test behind the G2 wording ("physiology tracks the stimulus, not the individual experience").

## Method (fixed before the run)
- Unit: one participant on one video; repeated views averaged first (as in B1). Rating z-scored per participant (arousal main, valence secondary).
- Features: window means of the four main signals, early (1-3 s) and late (3-10 s) = 8 features, z-scored inside each participant-day (no ratings used). Skin missing for flat-GSR participants (and for the sessions of `--exclude-sessions`, if used).
- Model: two-way fixed effects, i.e. the participant's level and the video's level removed from both feature and rating (alternating projections, since people saw different videos). Checked against an ordinary regression with dummy variables: same slope to 15 decimals.
- Three coefficients per feature: participant-centred (follows the person's ups and downs, mixes video and person), video-centred (people who saw the same video, mixes person and rating style), **double-centred (B5)**.
- Interval: participants resampled (2,000). Chance band and p: the feature shuffled among the participants who watched the same video (1,000). Holm over the 8 features of a target.
- Videos need at least 5 viewers and participants at least 5 videos (`--min-viewers`, `--min-videos`); the table of data left at 2, 3, 5, 10, 20 viewers and the slopes at several limits are saved.

## Reading rule (written before any result)
- **self**: double-centred interval excludes 0 and Holm p < 0.05.
- **follows the video, not the person's own deviation**: not self, but the participant-centred interval excludes 0 (uncorrected: about one such label per target is expected by chance).
- **none detectable**: neither; state the interval, which says what size could have been missed.
- Exploratory: not one of the 7 main tests.

## Results (discovery, 26 GSR-failed sessions: skin removed for those sessions)
Data: 5,915 participant x video units from 79 participants and 252 videos. With at least 5 viewers: 248 videos, 5,899 units (99.7%); with at least 20 viewers: 144 videos, 4,520 units (76%). Skin: 62 participants, 4,510 units, 244 videos.

**Arousal** (slope of rating on feature, rating SD per feature SD; 95% interval over participants):

| Feature | participant-centred | video-centred | double-centred | shuffled band | p / Holm | label |
|---|---|---|---|---|---|---|
| EEG alpha occipital, early | -0.049 [-0.081, -0.016] | +0.005 [-0.023, +0.030] | +0.005 [-0.022, +0.031] | [-0.021, +0.022] | 0.645 / 1.000 | follows the video |
| EEG alpha occipital, late | -0.079 [-0.116, -0.042] | -0.013 [-0.043, +0.016] | -0.011 [-0.042, +0.017] | [-0.023, +0.023] | 0.330 / 1.000 | follows the video |
| Heart rate, early | -0.012 [-0.039, +0.015] | +0.003 [-0.020, +0.027] | +0.004 [-0.019, +0.027] | [-0.022, +0.022] | 0.728 / 1.000 | none detectable |
| Heart rate, late | -0.017 [-0.053, +0.018] | +0.012 [-0.015, +0.037] | +0.012 [-0.014, +0.038] | [-0.021, +0.020] | 0.274 / 1.000 | none detectable |
| Breathing rate, early | +0.058 [+0.027, +0.090] | +0.030 [+0.005, +0.057] | **+0.030 [+0.004, +0.057]** | [-0.020, +0.022] | **0.006 / 0.048** | self (marginal) |
| Breathing rate, late | +0.078 [+0.049, +0.107] | +0.013 [-0.007, +0.035] | +0.013 [-0.008, +0.034] | [-0.022, +0.023] | 0.258 / 1.000 | follows the video |
| Skin fast, early | -0.049 [-0.074, -0.020] | -0.016 [-0.040, +0.008] | -0.016 [-0.040, +0.008] | [-0.025, +0.024] | 0.211 / 1.000 | follows the video |
| Skin fast, late | +0.057 [+0.019, +0.094] | +0.018 [-0.010, +0.044] | +0.017 [-0.010, +0.043] | [-0.028, +0.026] | 0.203 / 1.000 | follows the video |

**Valence:** every double-centred slope lies between -0.011 and +0.016 and none passes Holm. The nearest is heart rate, early (+0.016 [+0.002, +0.030], p = 0.025, Holm 0.200). Its participant-centred slope is +0.053 [+0.022, +0.088], so the label "follows the video" applies (the script's label ignores that the double-centred interval just excludes 0; it does not survive correction).

**Reading.**
- Taking out each person's own level leaves slopes of -0.079 to +0.078 for EEG alpha, breathing and skin; taking out the video's level as well leaves -0.016 to +0.030. The part of these signals that goes with the rating goes with the video, not with the person's extra reaction.
- All 16 double-centred point estimates lie between -0.016 and +0.030 SD. No interval reaches beyond -0.042 or +0.057, so a personal-deviation effect larger than about 0.05 SD per SD is excluded.
- One exception under the rule written beforehand: early breathing on arousal (+0.030 [+0.004, +0.057], Holm 0.048). It is fragile: Holm is only inside one target (over both targets, 16 slopes, its p of 0.006 gives about 0.10); the interval ends at 0.004; late breathing does not repeat it (+0.013); valence does not repeat it; the effect is about 0.1% of the variance. Breathing is also the signal with the known pre-video problem in the controls (A4/B4: breathing (b) above chance on arousal, and the "pre-video" breath rate uses samples after onset). Do not call it a finding before a pre-onset placebo window gives zero.
- Skin: early is negative and late positive for the participant-centred slope. The early sign is opposite to the textbook expectation (skin conductance rises with arousal); look at the A3 skin curve before interpreting it.

## Limits to write next to the result
- Power is not the problem on discovery: 248 of 252 videos have at least 5 viewers and the average video has about 23. The interval width states what could be missed (about 0.05 SD per SD).
- Per-participant z-scoring leaves person-specific scaling of the video effect; additive centring does not remove it. This widens intervals for signals that follow the video strongly (seen in the synthetic test for heart rate).
- Discovery only. Confirmation only with the frozen choices; the features and windows here are fixed windows, not the A3 windows (use `--windows-json` for that version once the freeze decision is made).
- Rerun after the freeze (EEG rule, GSR session rule, windows).
- Next check for the one marginal result: add a pre-onset window (-3 to 0 s) of each signal as a placebo feature. If breathing there also gives about +0.03, the early-breathing result is not about the video.

## Command
```
python step_b5.py --exclude-sessions split_files/gsr_excluded_sessions.csv --out results/stepB5
```
