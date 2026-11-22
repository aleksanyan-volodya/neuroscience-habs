# Timing sanity test, group level (22 Nov, Volodya) — passes, only just

**What I did.** `python -m section3.group_timing`. All 14 downloaded discovery participants (2-3 per cohort, 23-106 onsets each, `results/timing_group_trials.csv`). Same windows, reference, baseline and occipital mean as `sanity_timing.py`; each participant-day z-scored by its own baseline SD, averaged per participant, then sign flips over **participants** with max-|t| over 0-500 ms. Pass if p < 0.05 somewhere in 80-250 ms. This group test was chosen **after** seeing the single-participant results, so it is a post-hoc choice; the rule itself was fixed before this run.

**What I found** (`results/timing_group.csv`, `figures/timing_group.png`).
- Video onset: **passes**, first significant at 172 ms, min p in 80-250 ms = 0.040 (peak t = 3.75 at 176 ms, 0.40 baseline SD).
- Video end: no (min p = 1.0). Random times: no (min p = 0.75).
- The clearest effect comes later: a sustained occipital positivity of about 1 baseline SD from about 250-300 ms to 500 ms.
- By eye, the start of the rise varies between participants from about 100 to 300 ms (right panel of the figure). Not measured.

**Conclusion.** Onset markers are right to within a few hundred ms at group level; a precision below about 100 ms is not shown. Our EEG emotion windows start 1 s after onset (`reports/evaluation_rules.md` part 3), so this is enough for them. It is not enough for latency claims below a few hundred ms (A2 on EEG): those must cite this limit.

**Still open.** Whether the spread in latency is a per-cohort delay or a slow, varying fade-in; asking the organisers about marker-to-screen delay would settle it.
