# B9. Do people differ in how their body relates to their ratings? (discovery, exploratory)

Clarisa, 5 Dec 2026. Script: `step_b9.py`. Results: `results/stepB9/`. **Results section below is empty until the script has been run on the discovery table.**

## Question
Is the slope between a signal and the rating the same for everyone? If it is, a person-specific correction cannot help (B6 found it does not); if it differs and is stable, personalising has something to learn (B8 would then be worth reading).

## Method (fixed before the run)
- Slope of person i = correlation r_i between the feature and the arousal rating over the person's trials (rating z-scored per participant; feature z-scored per participant-day; same 8 window features as B5). People with at least 30 usable trials, both days pooled.
- Heterogeneity: the spread of r_i is compared with the spread after shuffling the ratings within each person (1,000), because r_i differ by sampling noise even if everyone had the same slope (about 1/sqrt(n)). Statistic: weighted variance of Fisher-z (weights n - 3). tau = SD of the true slopes between people (observed variance minus mean shuffled variance), interval by resampling participants (2,000). "detectable_tau" = the spread that would just reach the 95th percentile of the shuffles, a rough guide to what could not be seen.
- Stability: slope on odd trials against slope on even trials (time order, alternating, both days), correlation across people, also Spearman-Brown; interval by resampling participants; chance band by shuffling.

## Reading rule (written before any result)
- **yes**: heterogeneity p < 0.05 and the odd-even reliability interval above 0.
- **no**: heterogeneity p >= 0.05 and the upper end of the reliability interval below 0.30.
- **cannot tell**: everything else.
- Exploratory; eight features per target, so one p below 0.05 on its own is not read as a finding.

## Results (discovery, 26 GSR-failed sessions: skin removed for those sessions) - PROVISIONAL
68 people (55 for skin) with about 83 usable trials each, both days pooled. Shuffled SD of r is 0.11 in every feature.

**Arousal:**

| Feature | verdict (rule as written) | SD of true slopes [95%] | observed SD of r | p | odd-even reliability [95%] |
|---|---|---|---|---|---|
| EEG alpha occipital, early | yes | 0.08 [0.00, 0.12] | 0.14 | 0.005 | 0.36 [0.15, 0.53] |
| EEG alpha occipital, late | yes | 0.11 [0.07, 0.14] | 0.16 | 0.001 | 0.34 [0.14, 0.53] |
| Heart rate, early | cannot tell | 0.05 [0.00, 0.09] | 0.12 | 0.117 | 0.32 [-0.02, 0.58] |
| Heart rate, late | yes | 0.11 [0.05, 0.15] | 0.16 | 0.001 | 0.41 [0.12, 0.62] |
| Breathing rate, early | yes | 0.06 [0.00, 0.09] | 0.13 | 0.035 | 0.28 [0.03, 0.51] |
| Breathing rate, late | cannot tell | 0.05 [0.00, 0.09] | 0.12 | 0.099 | 0.22 [-0.01, 0.42] |
| Skin fast, early | no | 0.00 [0.00, 0.07] | 0.11 | 0.520 | 0.04 [-0.23, 0.28] |
| Skin fast, late | cannot tell | 0.09 [0.04, 0.13] | 0.15 | 0.001 | 0.23 [-0.05, 0.46] |

**Valence:** the same pattern. EEG alpha early (0.08, reliability 0.30) and late (0.11, 0.48) and heart rate late (0.13, 0.43) are "yes"; heart rate early (tau 0.10, p = 0.001, reliability 0.15), both breathing windows and skin late are "cannot tell"; skin early is "no".

**Reading, provisional.**
- By the rule written beforehand, slopes differ between people and are partly stable for EEG alpha, heart rate (late) and early breathing. The size is small: the SD of the true slopes is about 0.1 in correlation units, against a mean slope of about -0.08 (alpha) in B5.
- This is consistent with B6. With about 41 trials in each half, a person's slope has sampling variance of about 0.026, so a true SD of 0.11 predicts an odd-even reliability of about 0.32 (observed 0.28-0.41). A slope learnt from the 20 calibration trials of B6 is only about 17% signal. So "slopes differ" and "personalising does not help at 5-20 trials" are both true.
- **Do not write "yes" as a finding yet.** The pattern is the same for arousal and valence in the same features, which points to something in the features or in the session and not in the rating. The likely cause is drift: ratings and EEG/heart rate level drift over a session, with a different sign and size in each person. The shuffle null breaks the drift, so it is too small, and odd and even trials are interleaved, so they share the same drift. Both criteria would then be met without any person-specific slope. Checks before writing it up: (1) remove a trial-position trend from feature and rating within each participant-day, (2) a circular-shift null (keeps the autocorrelation), (3) the day 1 versus day 2 reliability of the slope (drift of one session does not carry to the next day).

## Limits to write next to the result
- With about 50 trials per person the sampling SD of r_i is about 0.14, much larger than a weak true slope; "no" means no spread above `detectable_tau`, not no spread at all.
- A slope can differ between people because the signal follows the video (a person whose ratings are mostly video-driven shows a different slope); B5's three coefficients separate this.
- Trials of one session are not independent (drift, fatigue). The shuffle null does not preserve that, and interleaved odd and even trials share the same drift. The results above met the rule, so the three checks in the reading section are needed before they are used.
- Discovery only; rerun after the freeze.

## Command
```
python step_b9.py --exclude-sessions split_files/gsr_excluded_sessions.csv --out results/stepB9
```
