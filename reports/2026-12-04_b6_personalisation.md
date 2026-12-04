# B6: personalisation curve

Clarisa, 4 Dec 2026. Discovery participants, rebuilt feature table, raw ratings. Script `step_b6.py`, outputs in `results/stepB6/`. Reading rule written in the script before the run. Unit = one participant on one recording day: calibration on the first k trials (k = 0, 5, 10, 20), test on the same day's trials from the 21st on (62 participants, 1,689 test trials, videos with at least 20 training raters). Features: the 8 window levels of EEG alpha occipital, heart rate, breathing rate and skin fast (flat-GSR participants have skin missing). Models: (1) crowd rating + the person's offset, (2) crowd + deviation predicted from physiology by a ridge trained on other people + offset, (3) model 2 + a small person-specific ridge learnt on the k trials.

**Arousal, pooled R2 and gains (95% interval over participants).**

| k | (1) style only | gain 2 - 1 | gain 3 - 2 (shuffled band) |
|---|---|---|---|
| 0 | 0.273 | -0.002 [-0.012, 0.007] | none (no calibration) |
| 5 | 0.114 | -0.000 [-0.006, 0.006] | -0.043 [-0.096, -0.001] (-0.074, -0.023) |
| 10 | 0.243 | 0.001 [-0.003, 0.005] | -0.092 [-0.184, -0.029] (-0.070, -0.024) |
| 20 | 0.302 | -0.000 [-0.003, 0.003] | -0.039 [-0.065, -0.016] (-0.060, -0.019) |

**Finding 1: physiology adds nothing.** The gain 2 - 1 is 0 at every k, with intervals inside +-0.012 (valence the same). Within-participant r is identical for models 1 and 2 (0.559, the video-mean level of A4). The ridge chose the largest penalty of its grid in every fold, so the model shrank to almost no weights. This fits G2: physiology tracks neither the crowd nor the personal deviation beyond what the video explains.

**Finding 2: personalising hurts.** Model 3 is worse than model 2 by 0.04-0.09 in R² (arousal) and 0.05-0.07 (valence), and by 0.01-0.03 in correlation. The loss is as large as with shuffled physiology (grey band), so it is the cost of fitting 8 features on 5-20 trials, not a signal. For valence at k = 20 the loss is slightly larger than the shuffled band.

**Surprise: the rating-style offset barely helps.** Line 1 beats the crowd alone only at k = 20 for arousal (0.302 against 0.273) and is worse than the crowd alone at k = 5 (0.114) and for valence at every k (0.695 at k = 0, 0.662 at k = 20). An offset from 5-20 noisy ratings is too imprecise when the person explains only 9% (arousal) and 1% (valence) of rating variance. The TODO's assumption that rating style helps a lot does not hold at these trial counts.

**What this does not show.**
- It does not prove there is no personal physiological signal. It shows none that these 8 features give a model that can learn from 5-20 trials.
- Calibration standardisation is noisy: the SD is shrunk to the typical SD and the mean comes from k trials. At k = 0 the person's features cannot be standardised at all.
- Only 62 of 80 participants have a day with 30 usable trials.
- A5 found the response size stable across days, but A5 and B6 together say that stability does not translate into predicting ratings.

**Open.** Same curve across days (B8). A version with the A3 windows or the freeze features once they are decided.
