# Timing sanity test (19 Nov, Volodya) — NOT passed as the TODO means it

**What I did.** `python -m section3.sanity_timing`. The rule was written before looking: P001 days 1-2, every video onset with 200 ms of baseline (106 trials), EEG average-referenced, baseline −200-0 ms, mean of O1, O2, POz, PO7, PO8, sign-flip permutation over trials (maximum |t| over 0-500 ms, 5000 flips). Pass if p < 0.05 somewhere in 80-250 ms. Control: random times between videos. Numbers: `results/timing_sanity_P001.csv`; figure: `figures/timing_sanity_P001.png`.

**What I found.**
- The rule passes formally (p = 0.0002 in the window) and the control does not (p = 0.25). But **nothing is significant before 201 ms**. The curve is flat until about 120 ms, then rises steadily: 4.8 µV at 250 ms, 9.9 µV at 500 ms, positive at the back and negative at the front.
- There is no P1/N1-like early deflection at 100-200 ms, which is what the TODO asked for. So I do not tick the task: the test as written passes, the response we expected is not there.

**Possible reasons (none checked).** (1) A fixed delay between the marker and the moment the video really shows on screen (video loading), of about 100 ms. (2) The ramp is an eye-movement response (looking at the video) that ICA did not remove; the front-back sign pattern fits that. (3) A normal slow response to a video that fades in rather than flashing on.

**Still open.** To decide with the team: look at a longer window (to 1 s); repeat on P159 and P323 (other cohorts); use the video end as a second time landmark; ask the organisers whether a marker-to-screen delay is known. For our analyses, EEG windows start 1 s after onset (10.1), and ECG, breathing and GSR are slow, so a delay of about 100 ms would matter little; but the early EEG part of A3 depends on it.
