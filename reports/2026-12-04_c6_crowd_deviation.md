# C6: step B meets step C (Selima, 4 Dec)

**What I did.** `python -m section10.step_c6`: C2–C3 again (opinions, second ridge on every subset, nested; alone /
loss when removed / Shapley, 2,000 paired participant resamples) for the two targets of B1, arousal z-scored:
crowd rating on unseen participants + unseen videos (867 test trials after the 20-rater rule) and deviation on unseen
participants (4,097). Results: `results/step_c6_discovery.csv`, `..._contributions.csv`, `figures/step_c6_discovery.png`.

| signal | crowd: alone | crowd: loss when removed | deviation: alone | deviation: loss when removed |
|---|---|---|---|---|
| EEG | 0.026 [−0.054, 0.102] | −0.003 [−0.065, 0.054] | −0.009 [−0.050, 0.030] | −0.002 [−0.022, 0.018] |
| Resp | 0.055 [−0.032, 0.135] | 0.032 [−0.020, 0.086] | −0.026 [−0.064, 0.011] | −0.020 [−0.053, 0.014] |
| GSR | 0.051 [−0.037, 0.130] | 0.000 [−0.032, 0.026] | 0.022 [−0.016, 0.060] | 0.020 [0.002, 0.041] |
| all − best single | 0.003 [−0.068, 0.076] (best Resp) | | −0.030 [−0.073, 0.013] (best GSR) | |

**What I found.** No signal clearly carries "video" (crowd) information on unseen videos, and none carries "person"
(deviation) information: every interval crosses 0, except a small loss when GSR is removed for the deviation (0.020
[0.002, 0.041]), which I would not trust alone. This matches B4 and Clarisa's B6: physiology does not track the personal
part of the rating at this reliability.

**Surprising.** "Alone" here is the second ridge on one opinion (as in C2), so it can differ from B4's direct score when
the signal is weak (e.g. Resp on deviation: −0.026 here, 0.032 in B4): the second ridge can even flip the sign.

**Still open.** The crowd case has few test trials (867), so its intervals are wide.
