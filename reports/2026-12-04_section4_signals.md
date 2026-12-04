# Section 4: know each signal (one report per signal, plus the baseline decision)

Clarisa, 4 Dec 2026. Discovery participants, rebuilt feature table, 80 participants. Structural drops first: 900 trials without a recording, 137 not at 1 kHz, 7 where the file ends too early, 5,922 trials kept. Everything below comes from the feature table (`step_section4.py`, outputs in `results/section4/`), and no ratings are used. **Not done, because it needs the raw files or the marker timing:** checking detected beats by eye in the raw ECG, a full power spectrum before and during the video, and finding where the previous rating ends.

## Status against the "done when" lines

| Signal | Done when | Status |
|---|---|---|
| EEG | Rejection rule with share removed per participant; before/during PSD | Rule proposed below (needs the team); band-level before/during plot exists, no full PSD |
| ECG | Heart rate in 40-150 bpm in over 95% of trials; failures understood | Passes (99.6%); failures not yet understood (raw check pending) |
| Respiration | Rate in 6-30 per minute in over 95% of trials | Passes (99.2%) |
| GSR | Average response curve; does it return to baseline before the next video | Curve exists; skin_level does not return within the grid, skin_fast does |
| Baseline | One written decision | Drafted below |

## EEG

**Checked.** The largest absolute value per trial (-3 to +10 s, any channel), flat channels, and the change in band power from before to during the video.

**Findings.**
- The amplitude is huge and varies between participants. Median 192 µV, 75th percentile 506 µV, 95th percentile 3,368 µV, 99th percentile 20,781 µV.
- Every absolute threshold removes too much. 100 µV removes 70.2% of trials (77 participants lose more than 20%, 57 lose more than half); 300 µV removes 37.5%; 1,000 µV still removes 14.3% (18 participants lose more than 20%, 6 lose more than half). At every threshold the worst participant loses 100% of trials.
- Within a participant, the spread is moderate. A per-participant rule (median + 5 MAD of log10 amplitude) removes a median of 0.0% of a participant's trials, and 6.6% at most. So the problem is mostly participants whose whole recording is at a high level, not rare spikes.
- No trial has a flat channel (SD below 0.5 µV).
- Mean over channels, log10 power during the video (3-10 s) minus before (-3 to 0 s): theta -0.093 [-0.144, -0.051], alpha -0.174 [-0.215, -0.133], beta -0.160 [-0.208, -0.117], muscle proxy (30-45 Hz, outer ring) -0.103 [-0.157, -0.057]. Alpha and beta fall in 85% and 94% of participants.

**Interpretation.** The fall is broadband, and it includes the muscle proxy. That is not a band-specific alpha effect. It fits a "before" window that still holds movement or muscle activity from the end of the previous trial, so power is higher before the video than during it. This is an inference: it needs the rating timing, and a check on the occipital region alone, to confirm. Until then, do not describe the EEG fall as alpha desynchronisation.

**Proposed rule (decision for the team, written before looking at any rating).**
- **Trial level:** drop a trial if its log10 largest absolute value is above that participant's median + 5 MAD. Share removed per participant: median 0.0%, maximum 6.6%; overall share 0.74% of trials. The rule uses only the participant's own distribution, so it applies unchanged to confirmation.
- **Participant level, sensitivity analysis only:** repeat the main EEG results without the participants where more than half of the trials exceed 1,000 µV: P024 (median 12,180 µV), P354 (3,238), P256 (1,637), P355 (1,223) and P341 (1,125). The threshold table counted 6 participants above 50% and this list has 5, so confirm the sixth before the freeze.
- No absolute threshold, because every one of 100-1,000 µV removes 14-70% of trials.

**Features.** Band power (theta, alpha, beta) per region, as in the table, relative to the last second before onset. Report them next to the before/after change above.

**Open.** A full spectrum needs the raw EEG of a few participants. Ask the organisers or Volodya why some participants have such high amplitude (a scaling difference between recordings would explain it).

## ECG

**Checked.** The implied mean rate over -5 to +20 s (beat count x 60 / 25), the share of beat intervals outside 40-150 bpm, and missing window features.

**Findings.**
- 99.6% of trials are in range, so the rule is met. Median 76.8 bpm, 5th to 95th percentile 57.6 to 103.2. No participant has under 80% of trials in range (worst 95.7%).
- 14.5% of trials have at least one interval outside 40-150 bpm (dropped by the detector), 4.2% have over 10% of intervals outside, 1.4% have over 30%.
- `heart_rate_pre` is missing in 2.0% of trials (the first video of a file has no "before"); early and late are never missing.

**Caveat.** The implied rate is a weak test: a detector that doubles or skips beats can still land in range. The real check is the beats by eye.

**Proposed rule.** Drop the heart-rate features of a trial if the implied rate is outside 40-150 bpm (0.4%) or more than 30% of its intervals are bad (1.4%); at most 1.8% of trials in total, since the two sets overlap.

**Features.** Mean heart rate during the video (early and late windows) and the change from the last second before onset. No heart-rate variability: a 10 s video holds only 10-15 beats.

**Still to do.** Open the 30 trials in `ecg_trials_to_inspect.csv` (20 random, 10 worst) in the raw ECG and check the detected beats. That decides whether the 0.4% and the 14.5% are real failures or correct rejections.

## Respiration

**Checked.** The implied breaths per minute over -5 to +20 s, and missing window features.

**Findings.**
- 99.2% of trials are in range (6-30 per minute), so the rule is met. Median 16.8 per minute, 5th to 95th percentile 9.6 to 21.6.
- One participant, P256, has only 73.1% of trials in range. The next lowest is 94.3%.
- `breath_rate` is missing in 2.1% (before), 1.4% (early) and 0.1% (late) of trials, because it needs a breath on both sides of a point.

**Caveat.** A 10 s video holds about 2-3 breaths, so each point of the rate curve rests on one or two intervals. Rate and relative depth are weak features by construction.

**Proposed rule.** Drop respiration features if the breath count in 25 s is outside 3-12 (6-30 per minute). Look at P256's raw trace before deciding whether to exclude that participant's respiration. P256 is also on the high-amplitude EEG list above (median 1,637 µV), so the whole recording may be a problem and not just one signal.

## GSR (skin conductance)

**Checked.** The range of `skin_level` per trial, flat sensors, and the average response curve from -5 s to +20 s with the last second before onset as baseline (`gsr_response_curves.png`, five individual participants in grey).

**Findings.**
- The range is small and has a flat group. Median 0.069 µS, 25th percentile 0.013 µS, and at least 5% of trials have a range of 0.000. Trials with range below 0.01 µS: 22.9%; below 0.02: 29.6%; below 0.05: 43.3%. 16 participants have a median trial below 0.01 µS, 20 below 0.02.
- The minimum never goes to zero or below.
- The group-mean response is small: `skin_level` peaks at +0.038 µS (5.4 s), `skin_fast` at +0.008 µS (3.9 s). This is diluted by the flat participants.
- **Return to baseline.** `skin_level` is still at 0.48 x its peak at +14 to +15 s and 0.75 x at +18 to +19.75 s, so it has not returned by the end of the grid. `skin_fast` is at 0.43 x at +14 to +15 s and 0.09 x at +18 to +19.75 s, so it has.
- The next video starts at a median of +24 s (5th to 95th percentile 17 to 38 s), later than the "about 21 s" in the TODO.

**Interpretation.** A flat sensor in 16-20 participants (20-25%) means a fifth or more of the skin data is noise. This fits the low share of responders in A1 (0.59-0.62 for the skin curves). The slow level carries the previous trial into the next one, so a level before the video is not clean; `skin_fast` is.

**Proposed rule (decision for the team; check it against the rule used for D6 sessions).** Mark a participant's GSR as unusable if their median trial range is below 0.02 µS (20 participants), and drop single trials with range below 0.01 µS. Keep those participants' other signals.

**Features.** `skin_fast` in the early and late windows (rise during and just after the video), with the pre-video level as a nuisance variable.

**Open.** The deconvolution of overlapping responses (A8) is only worth doing if `skin_fast` turns out too contaminated; skin_fast has a slope before onset (see the baseline section).

## Baseline window: decision

**Decision (draft): "before the video" is the last second before onset, -1 to 0 s, for all signals and all baseline-corrected features.**

**Evidence.**
- The gap between the end of the previous video and this onset has a median of 14.0 s and is never under 3 s, so the window never contains the previous video.
- The -3 to 0 s window drifts (Volodya's check, 26 Nov, and the placebo test in A1).
- In the table's -3 to 0 s `pre` window, all EEG bands including the muscle proxy are higher than during the video (see EEG above), so that window is not quiet.
- **Not solved by the shorter window:** the slope from -5 to 0 s (SD per second, 95% interval over participants) is +0.171 [+0.137, +0.208] for EEG alpha occipital, +0.129 [+0.106, +0.150] for heart rate and -0.034 [-0.052, -0.016] for `skin_fast`, so the interval excludes 0. Breath rate (-0.021 [-0.041, +0.000]) and `skin_level` (-0.007 [-0.016, +0.002]) are flat. With a one-second window, the baseline mean sits about 0.09 SD (alpha) and 0.06 SD (heart rate) away from the value at onset, against video changes of about 0.5 and 0.7 SD in A1. That is small, not zero, and it inflates the apparent drop in alpha and the apparent deceleration of heart rate a little.

**What the A4 features use.** Levels (z-scored, no baseline); the baseline-corrected variant is a sensitivity analysis. See the freeze section.

**Not checkable from the table.** Whether the previous rating and emotion selection are finished before the -1 to 0 s window starts. That needs the rating-marker timing from the per-day metadata.
