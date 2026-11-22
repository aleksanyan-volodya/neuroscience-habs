# Timing sanity test, second round (22 Nov, Volodya) — still not passed

**What I did.** `python -m section3.sanity_timing`, same rule as 19 Nov (occipital mean, sign-flip max-|t| over trials, pass if p < 0.05 in 80-250 ms), on one discovery participant per cohort (P117, P159, P314, P351, P368, all their downloaded days) and P001 again. New, fixed before looking: the same test at the video's **end** (end marker in the BDF), to compare the two latencies. Results: `results/timing_sanity_summary.csv`, one figure per participant in `figures/timing_sanity_*.png`.

**What I found.**
| | P001 | P117 (c1) | P159 (c2) | P314 (c3) | P351 (c4) | P368 (c5) |
|---|---|---|---|---|---|---|
| trials | 106 | 35 | 106 | 34 | 46 | 23 |
| onset: passes / first significant | yes / 201 ms | no | no | no (490 ms) | **yes / 103 ms** | no |
| end: passes / first significant | yes / 16 ms | no | no | no | no | no |
| random times | no | no | no | no | no | no |

- P351 has the textbook response: occipital positivity peaking near 125 ms. So for this cohort 4 participant the onset markers are right to within tens of ms.
- For 4 of 5 discovery participants nothing is significant at onset or at the end. The rule set before looking says: timing stays **unproven**. P159 has 106 trials but very wide intervals (about ±5 µV), so its EEG is noisy rather than flat.
- P001's end response starts at 16 ms, too early for a visual response: something already differs before or at the end marker. Not explained.
- P001's numbers are identical to the 19 Nov run (same seed).

**What surprised me.** One participant clearly right, four silent: single-participant tests with 23-46 trials may simply lack power.

**Still open (to decide, these are new choices made after seeing the result).** A group test over discovery participants (average per participant, then sign flips over participants), which is how A1 works anyway; the 10 discovery participants of the 10-participant table are already downloaded. Ask the organisers whether a marker-to-screen delay or a fade-in is known.
