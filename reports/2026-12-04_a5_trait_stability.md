# A5: is a person's response a stable trait?

Clarisa, 4 Dec 2026. Discovery participants, rebuilt feature table. Script `step_a5.py`, outputs in `results/stepA5/`. Exploratory, not a main test. The reading rule was written in the script before the run: below 0.4 = not a trait at this trial count, above 0.7 = usable for personalisation, applied to the raw correlation between halves.

**What I did.** For each participant and signal: response size (slope of the participant's mean curve on the group mean curve, 0-10.25 s) and timing (half-peak time). Reliability = correlation across participants between odd and even trials of the same day (77 participants), and between day 1 and day 2 (46 participants with two days; 42 for skin). Intervals by resampling participants.

| Signal | Size, same day | Size, across days | Timing, same day | Timing, across days |
|---|---|---|---|---|
| EEG alpha occipital | 0.89 [0.84, 0.93] | 0.72 [0.59, 0.84] | 0.40 [0.23, 0.75] | 0.23 [-0.05, 0.56] |
| Heart rate | 0.76 [0.64, 0.85] | 0.50 [0.28, 0.67] | 0.41 [0.12, 0.64] | 0.44 [0.18, 0.70] |
| Breathing rate | 0.69 [0.56, 0.79] | 0.47 [0.20, 0.68] | 0.11 [-0.13, 0.36] | 0.05 [-0.22, 0.35] |
| Skin fast | 0.61 [0.38, 0.77] | 0.54 [0.21, 0.76] | 0.02 [-0.18, 0.27] | 0.02 [-0.35, 0.41] |

**Finding.** Size is partly stable, timing is not. Across days, only EEG alpha size reaches the 0.7 line (0.72, and its interval crosses 0.7). Heart rate, breathing and skin size sit between 0.4 and 0.7. Timing is below 0.4 for EEG, breathing and skin; heart-rate timing is in between (0.41 and 0.44) with wide intervals. Per the rule, across-day timing is not interpreted where same-day timing is below 0.4.

**Timing against size.** Timing is not just a copy of size: removing |size| leaves the odd-even timing reliability unchanged (EEG 0.40 to 0.40, heart rate 0.41 to 0.40). Heart-rate responses that are larger tend to be earlier (rank correlation -0.29 [-0.50, -0.06]). For skin without flat sensors, larger responses tend to be later (0.29 [0.04, 0.51]).

**Surprised me.** Same-day values are clearly higher than across-day values for every size (EEG 0.89 against 0.72, heart rate 0.76 against 0.50), so part of the same-day stability belongs to the session, not the person. Removing the 16 flat-GSR participants does not raise skin reliability (0.63 against 0.61).

**What this does not show.**
- A stable size is a stable response to videos in general. It is not linked to the rating and does not mean the person is more emotionally responsive.
- A stable EEG size can come from the person's head and headset (hair, skull, contact), as in Domenico's example, or from how much they move.
- Only 46 participants have two days.

**For step B.** Personalisation across days (B8) is only plausible through EEG alpha size, and that needs B4's result to show a personal signal first, which it does not yet.

**Open.** Whether alpha size relates to rating style. A5 on the confirmation group is not planned.
