# C6: step B meets step C (Selima, 4 Dec)

**What I did.** `python -m section10.step_c6`: C2–C3 again (opinions, second ridge, nested; alone / loss when removed /
Shapley, 2,000 paired participant resamples) for the B1 targets, arousal z-scored, signals with an arousal A3 window
(EEG, Resp): crowd rating on unseen participants + unseen videos (867 test trials after the 20-rater rule), deviation on
unseen participants (4,097). Results: `results/step_c6_discovery.csv`, `..._contributions.csv`, `figures/step_c6_discovery.png`.

| signal | crowd: alone | crowd: loss when removed | deviation: alone | deviation: loss when removed |
|---|---|---|---|---|
| EEG | 0.022 [−0.060, 0.100] | −0.009 [−0.080, 0.066] | −0.010 [−0.045, 0.023] | −0.002 [−0.019, 0.014] |
| Resp | 0.049 [−0.042, 0.135] | 0.019 [−0.037, 0.078] | −0.028 [−0.067, 0.009] | −0.020 [−0.061, 0.024] |
| both − best single | −0.009 [−0.080, 0.066] | | −0.020 [−0.061, 0.024] | |

**What I found.** Every interval crosses 0: no signal carries "video" (crowd) information on unseen videos, and none
carries "person" (deviation) information. Same conclusion as B4, G2 and B6 (Clarisa): not detectable at this rating
reliability (r = 0.34 from 35 neutral pairs), which is not the same as absent.

**Surprising.** "Alone" here is the second ridge on one opinion (as in C2), so it can differ from B4's direct score when
the signal is weak (the second ridge can even flip the sign).

**Still open.** The crowd case has few test trials (867), so its intervals are wide.
