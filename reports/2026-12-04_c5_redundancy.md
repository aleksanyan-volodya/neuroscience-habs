# C5: redundant or complementary, measured directly (Selima, 4 Dec)

**What I did.** `python -m section10.step_c5` on the C1 opinions (discovery, 79 participants, 5,922 trials).
Per pair: (a) partial r of the two opinions after removing the rating; (b) co-information with a Gaussian copula
(> 0 redundant, < 0 complementary); (c) gain of adding the product o1×o2 to the model. 95% CI from 2,000 participant
resamples. Results: `results/step_c5_discovery.csv`, `figures/step_c5_discovery.png`.

| target | pair | partial r | co-information (bits) | interaction gain | label |
|---|---|---|---|---|---|
| arousal | EEG–Resp | −0.016 [−0.043, 0.010] | −0.00006 [−0.00024, 0.00007] | 0.000 [0.000, 0.000] | independent |
| arousal | EEG–GSR | 0.048 [0.014, 0.083] | 0.00012 [0.00001, 0.00035] | 0.005 [−0.001, 0.011] | redundant |
| arousal | Resp–GSR | −0.045 [−0.076, −0.013] | −0.00008 [−0.00023, 0.00002] | −0.001 [−0.005, 0.003] | independent |
| valence | ECG–Resp | 0.019 [−0.012, 0.052] | 0.00003 [−0.00006, 0.00014] | 0.000 [0.000, 0.000] | independent |

**What I found.** EEG and skin conductance carry the same arousal information (redundant), while breathing is
independent of both. This explains C3: removing EEG or GSR loses nothing (the other covers it), removing breathing
loses 0.036. No pair is clearly complementary and no product term helps.

**Surprising.** The amounts are tiny (1e-4 bits): each signal alone has r ≈ 0.04–0.08 with the rating, so there is
little information to share. The shuffled null (rating shuffled within participant) sits at ~0 with almost no spread,
so I used the participant intervals for the labels, not the null (written in the script).

**Still open.** Discovery only; the A3 windows were chosen on the same participants.
