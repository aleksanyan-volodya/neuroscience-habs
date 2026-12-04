# A6: is the EEG score muscle or movement?

Clarisa, 4 Dec 2026. Discovery participants, rebuilt feature table. Script `step_a6.py`, outputs in `results/stepA6/`. Exploratory, not a main test. The reading rule was written in the script before the run.

**What I did.** Repeated the A4 ridge model for EEG band power (theta, alpha, beta in the fixed windows 1-3 s and 3-10 s) from four groups of regions: all, inner (central and parietal), outer (frontal and temporal) and occipital. Then I ran the 30-45 Hz muscle proxy alone. Same folds, intervals and chance bands as A4. Each model has a pre-video control. A3 curves for the groups are in `a6_a3_rating_arousal.png` and `a6_a3_windows_rating_arousal.csv`.

**Arousal (within-participant r, 95% interval over participants; upper edge of the chance band in brackets).**

| Model | r | Pre-video control |
|---|---|---|
| EEG all regions | 0.075 [0.034, 0.115] (0.037) | -0.000 |
| EEG inner | 0.068 [0.026, 0.107] (0.043) | -0.008 |
| EEG outer | 0.071 [0.035, 0.116] (0.030) | 0.002 |
| EEG occipital | 0.086 [0.052, 0.119] (0.028) | -0.020 |
| Muscle proxy alone | 0.020 [-0.013, 0.051] (0.029), p = 0.15 | 0.024 |

The video-mean baseline is 0.549, and pooled R² of every EEG model is below 0.006. Paired differences between the groups are in `a6_summary.json`.

**Finding.** Removing the outer ring does not remove the score: inner is above chance, and outer is not better than inner (0.071 against 0.068, intervals almost identical). The muscle proxy alone is at chance. Under the rule written beforehand, nothing points to muscle activity as the source of the EEG score. The pre-video controls are at chance, so the score is not already there before the video.

**Valence (secondary).** No group is clearly above chance. Outer reaches 0.035 (p = 0.00), but its pre-video control is 0.030, so I don't read it as a result.

** To keep in mind.**
- The scores are small (r about 0.07-0.09, far below the video-mean baseline), so this says the weak EEG signal is not carried by the outer ring or the muscle proxy. It does not say the signal is brain activity.
- Inner channels can still pick up movement and posture changes.
- Groups are region averages, not single channels, and occipital cannot be separated from the lowest row of the cap.
- The four EEG groups are strongly related, so differences between them are small and should not be over-read.
- The broadband fall of EEG power during the video (section 4) is a separate, group-level observation. It still needs the rating timing before it is called alpha desynchronisation.

**Open.** Per-channel version with the montage's outer-ring list. Rating-end timing from the marker metadata.
