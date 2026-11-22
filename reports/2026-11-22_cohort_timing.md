# Timing of the videos per cohort (22 Nov, Volodya)

**What I did.** `python -m section3.cohort_timing` → `results/cohort_timing.csv`. Discovery participants only: onsets from the metadata of all 140 discovery sessions; measured durations (end marker − start marker) from one emotion-video recording per cohort (P117, P159, P314, P351, P368).

**What I found.**
- Video duration is the same in every cohort: median 10.24–10.36 s; a few videos are shorter (down to 7.7 s).
- Cohort 1 shows its videos closer together: onset to next onset median 18.2 s (5th percentile 15.8 s, min 13.5 s), against 24.3 / 25.9 / 26.5 / 33.5 s for cohorts 2–5.
- So 74% of cohort 1 trials reach the next video's onset before +20 s (11%, 12%, 3%, 0% in cohorts 2–5). A −5 s baseline starts inside the previous video for 2% of cohort 1 trials, almost never elsewhere.
- Sessions hold a median of 72 / 54 / 36 / 53 / 24 videos (cohorts 1–5).

**Choice for the time-course grid (10.2).** Keep −5 to +20 s, set to NaN the points after the next video's onset (already planned) and those before the previous video's end. Late windows (after ~15 s) will hold fewer cohort 1 trials: analyses report the number of trials per time point.

**Not measurable.** The time between a video's end and the first rating: neither the metadata nor the BDF markers contain rating events.
