# Talk outline (short talk, 12 slides max)

Recorded 28–29 Nov; text ready by 27 Nov. One line per slide: title — content — source. Owners are proposals by workstream (TODO section 10): confirm or swap by writing your name.

| # | Slide | Content (one line) | Source | Owner |
|---|---|---|---|---|
| 1 | What do four physiological signals know about the emotion you report? | The question in one sentence, steps A / B / C, team. | `README.md` | Volodya |
| 2 | The data | 317 participants, 5 cohorts, 27,248 rated 10 s videos, EEG + heart + breathing + skin; eye data excluded (not aligned in time). | `reports/2026-11-15_labels_counts.md`, `reports/confusions.md` | Selima |
| 3 | How we got there (1): from labels to trials | Matching labels to recordings: 16% of trials have no recording, cohort 4's "day 1" is two sessions, 263 trials without a day. | `reports/2026-11-19_trials.md` | Volodya |
| 4 | How we got there (2): rules before results | 80 discovery / 237 confirmation, folds of whole video themes, rules written 22 Nov before any result, 7 main tests; the bar to beat: video mean r = 0.55. | `reports/evaluation_rules.md`, `results/baselines.csv` | Volodya |
| 5 | Is the timing right? | Onset response at group level from 172 ms; only 2 of 6 single participants pass, so timing holds to a few hundred ms. | `reports/2026-11-22_timing_group.md`, `results/timing_sanity_summary.csv` | Volodya / Clarisa |
| 6 | Step A: do the signals respond and predict? | [TODO] Figure 1 (response curves, timing) + the four A tests. | TODO 10.3 | Clarisa |
| 7 | Step B: crowd or self? | [TODO] Figure 2 (target × situation grid) and Figure 3 (personalisation). | TODO 10.4 | Ilyass |
| 8 | Step C: do the signals add up? | [TODO] Figure 4 (combinations, contributions) + test C. | TODO 10.5 | Selima |
| 9 | What confused us | Pick 4: participant counts that disagree (355 / 383 / 317); labelled day ≠ recording day; the eye data out of sync, then banned; our own slip: exploratory models fitted on confirmation ratings (23–25 Nov). | `reports/confusions.md` | Volodya |
| 10 | Where AI helped or failed | [TODO] One line per member, from their own experience. | team decision of 14 Nov (half page in the report) | each member |
| 11 | Limitations | Self-reports only, weak rating reliability (35 pairs), 10 s videos, stimuli not controlled, placeholder signal methods, one dataset. | `paper/main.tex`, Limitations | Volodya |
| 12 | With 4 more weeks | Validate signal methods (section 4), longer videos or continuous ratings, repeated videos by design, video properties, eye data with fixed timing. | TODO 10.7 ("What HABS could do next"), section 4 | all |
