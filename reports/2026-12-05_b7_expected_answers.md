# B7. Do people report what the video is supposed to make them feel? (discovery, exploratory)

Clarisa, 5 Dec 2026. Script: `step_b7.py` (version 2, centred shuffle null). Results: `results/stepB7/`. Exploratory, discovery participants only, ratings and labels only (no physiology).

## Question
(1) How often does the first self-reported emotion match the expected label (personalised "emotinder" label, or the default fallback) and the default label of the video, per emotion, and for personalised against default videos? (2) When the report disagrees with the expected label, is the person's rating further from the crowd's?

## Method (fixed before the run)
- Agreement = share of trials where `self_reported_emotion_1` equals the label. Intervals: participants resampled (2,000). "Chance" = agreement expected if the person's reports were unrelated to the labels of their own trials (reports shuffled within the person, computed exactly). It is conservative: people choose videos they like and report what they usually feel.
- Deviation = own z-scored rating minus the mean z-scored rating of the other participants on the same video (at least 3 others). Statistics: mean |deviation| and mean signed deviation on disagreeing minus agreeing trials, for arousal and valence, after removing each participant's mean and each expected emotion's mean. Null: the agree/disagree flag shuffled within participant and expected emotion (1,000). The additive centring leaves the shuffled differences off 0, so the reported difference is the observed one minus the mean of the shuffles (raw difference kept in the CSV), tested against the centred shuffles. Version 1 did not do this; one result changed (arousal signed: raw -0.074, p = 0.022; adjusted -0.032, interval includes 0).
- Reading rule: agreement is reported as a number with its excess over chance. Deviation is "larger (smaller) on disagreeing trials" only if the interval excludes 0 and the shuffled p < 0.05; otherwise "none detectable". Four contrasts per reference, exploratory.

## Results
**Who has self-reports.** Cohort 1 (26 participants, 2,118 trials) has none. Cohorts 2-5: 54 participants, 4,840 trials with a self-report and both labels (of 6,966 trials from 80 discovery participants).

**Agreement with the first self-report**

| Reference | Videos | trials | participants | agreement [95%] | chance | excess [95%] |
|---|---|---|---|---|---|---|
| expected label | all | 4,840 | 54 | 0.466 [0.438, 0.493] | 0.085 | 0.381 [0.353, 0.409] |
| expected label | emotinder | 4,275 | 54 | 0.505 [0.472, 0.536] | 0.092 | 0.413 [0.381, 0.443] |
| expected label | default | 565 | 52 | 0.173 [0.129, 0.213] | 0.086 | 0.087 [0.057, 0.113] |
| default label | all | 4,840 | 54 | 0.482 [0.455, 0.510] | 0.083 | 0.399 [0.372, 0.425] |
| default label | emotinder | 4,275 | 54 | 0.522 [0.492, 0.551] | 0.092 | 0.430 [0.401, 0.458] |
| default label | default | 565 | 52 | 0.181 [0.139, 0.219] | 0.088 | 0.092 [0.067, 0.116] |

Emotinder minus default videos: +0.331 [0.277, 0.382] (expected label); +0.341 [0.291, 0.392] (default label).

**Per emotion (expected label): share of trials with that label where the person reports it** (base rate of reporting it on any trial in brackets): relaxation 0.76 [0.70, 0.82] (0.10); disgust 0.74 [0.67, 0.81] (0.10); neutral 0.67 [0.60, 0.74] (0.15); joy 0.58 [0.51, 0.64] (0.11); anger 0.48 [0.41, 0.56] (0.08); sadness 0.48 [0.42, 0.54] (0.09); sensuality 0.46 [0.39, 0.54] (0.06); curiosity 0.45 [0.37, 0.52] (0.11); fear 0.43 [0.36, 0.50] (0.08); surprise 0.22 [0.16, 0.28] (0.07); excitement 0.21 [0.16, 0.25] (0.05); guilt 0.05 [0.02, 0.07] (0.01). Each emotion has 365-421 trials from 53-54 participants. Every emotion is reported more often than its base rate.

**Deviation from the crowd, disagreeing (2,582 trials) minus agreeing (2,255), 54 participants** (SD of the rating; adjusted difference [95%], shuffled p):

| Target | Statistic | difference [95%] | p | verdict |
|---|---|---|---|---|
| arousal | abs deviation | +0.011 [-0.020, +0.045] | 0.277 | none detectable |
| arousal | signed deviation | -0.032 [-0.093, +0.030] | 0.048 | none detectable |
| valence | abs deviation | +0.049 [+0.026, +0.073] | 0.001 | **larger on disagreeing trials** |
| valence | signed deviation | +0.026 [-0.007, +0.061] | 0.028 | none detectable |

## Second pass: default label as the reference (`--reference default`)
Same trials and labels part (identical agreement table). Per emotion (default label; share reported when the video's default is that emotion): relaxation 0.77, disgust 0.70, neutral 0.68, joy 0.62, sadness 0.56, fear 0.53, curiosity 0.52, sensuality 0.47, anger 0.46, surprise 0.31, excitement 0.27, guilt 0.04 (683 trials, 14% of the table; 210 to 683 trials per emotion).

Deviation, disagreeing (2,506 trials) minus agreeing (2,331), 54 participants, adjusted difference [95%], shuffled p:

| Target | Statistic | difference [95%] | p | verdict |
|---|---|---|---|---|
| arousal | abs deviation | +0.009 [-0.025, +0.043] | 0.346 | none detectable |
| arousal | signed deviation | -0.044 [-0.098, +0.005] | 0.008 | none detectable (interval just includes 0) |
| valence | abs deviation | +0.060 [+0.038, +0.084] | 0.001 | **larger on disagreeing trials** |
| valence | signed deviation | +0.053 [+0.016, +0.093] | 0.002 | **larger (more positive) on disagreeing trials** |

Reading of the second pass: the valence result repeats with the other reference and is a little larger (|deviation| +0.060 against +0.049). With the default label the signed valence difference also passes: when the report differs from the video's default emotion, the person rates valence higher than the crowd (+0.05 SD), whereas with the expected label it does not (+0.026, interval includes 0). Arousal again shows nothing in |deviation|; the arousal signed contrast is negative (-0.044, p = 0.008) with an interval that just includes 0, the same direction as in the first pass (-0.032), so treat it as a weak hint, not a finding. Both passes together are 8 contrasts, exploratory; only valence |deviation| holds in both.

Caution for the signed valence result: guilt makes up 14% of the trials and is almost never reported (4%), so many "disagreeing" trials are guilt videos where people report something less negative; the emotion means are removed, but the pattern may come mostly from a few default emotions. Check by leaving guilt out (and by emotion) before writing a sentence about direction.

## Reading (first pass, expected label)
- Agreement between the first report and the label is about 47%, far above chance (excess 0.38): this matches the 45% found earlier. It differs a lot by emotion: relaxation, disgust and neutral are reported when expected in most trials; surprise, excitement and guilt rarely (guilt almost never, so it is hardly a reportable category). Part of this is how often each emotion is chosen at all, which the base rate shows.
- **Personalised labels do not predict the report better than the default label** on the same videos (emotinder trials: expected 0.505 against default 0.522). The expected label adds nothing over the video's default label here.
- Emotinder videos agree far more than default-source videos (0.505 against 0.173). **This is not a measure of the effect of personalisation:** only 565 trials (52 participants) are default-source, and how those videos were chosen is not known to this analysis (the expected and default labels of these trials are not identical: 0.173 against 0.181). Check their emotion mix before writing a sentence about it (see next).
- Deviation: when the report disagrees with the expected label, the valence rating is further from the crowd's (about +0.05 SD, interval +0.026 to +0.073). This is a consistency check of the self-report and the rating, not physiology: someone feeling a different emotion than the video's usual one rates its valence differently. Arousal shows nothing (interval -0.02 to +0.05). The two signed contrasts have a shuffled p below 0.05 (0.048, 0.028) but their intervals include 0, so by the rule they are "none detectable"; with 4 contrasts do not read them as findings.
- No physiology comparison: B4 deviation prediction is at chance, so "is the deviation better predicted on disagreeing trials" has nothing to compare.

## Limitations
- Two references (expected and default label) give 8 contrasts; only valence |deviation| holds in both.
- Cohort 1 has no self-reports; 26 of 80 discovery participants are not in this analysis.
- Only the first self-reported emotion is used; second and third choices are ignored.
- The chance level keeps each person's reporting habits and is therefore conservative (high bar); "excess" is a lower bound on how far above a label-independent report the agreement is.
- Emotion categories differ in how often they are chosen at all (guilt 1%, neutral 15%), so per-emotion shares are not comparable across emotions without the base rate.
- Default-source videos are few (565 trials) and selected differently from emotinder videos; the difference between the two kinds is not a causal effect of personalisation.
- Deviation part: additive centring only; the shuffle null corrects the shift it causes but not other composition effects; four contrasts, exploratory.
