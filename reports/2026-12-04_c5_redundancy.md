# C5: redundant or complementary, measured directly (Selima, 4 Dec)

**What I did.** `python -m section10.step_c5` on the C1 opinions (discovery, 79 participants, new A3 windows: arousal
EEG and Resp, valence ECG and Resp). Per pair: (a) partial r of the two opinions after removing the rating; (b)
co-information with a Gaussian copula (> 0 redundant, < 0 complementary); (c) gain of adding the product o1×o2.
95% CI from 2,000 participant resamples. Results: `results/step_c5_discovery.csv`, `figures/step_c5_discovery.png`.

| target | pair | partial r | co-information (bits) | interaction gain | label |
|---|---|---|---|---|---|
| arousal | EEG–Resp | −0.013 [−0.037, 0.011] | −0.00004 [−0.00018, 0.00006] | −0.00003 [−0.00011, 0.00005] | independent |
| valence | ECG–Resp | 0.024 [−0.009, 0.055] | 0.00005 [−0.00004, 0.00016] | 0.00006 [−0.00005, 0.00017] | independent |

**What I found.** Both pairs are independent: the two signals do not carry the same information, and no product term
helps. So G3's "no gain from combining" does not come from redundancy: each signal is weak (r ≈ 0.06–0.08), and two
weak independent signals only add a little (+0.012 for arousal, +0.016 for valence, both not significant).

**Surprising.** The amounts are tiny (1e-4 bits). The shuffled null (rating shuffled within participant) sits at ~0 with
almost no spread, so I used the participant intervals for the labels (written in the script).

**Still open.** Discovery only; the A3 windows were chosen on the same participants.
