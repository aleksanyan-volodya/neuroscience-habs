# Talk outline (short talk, 12 slides max)

Recorded 28–29 Nov; text ready by 27 Nov. One line per slide: title, the one sentence the audience should remember, source, owner. Results are **discovery** numbers until the confirmation run ([TODO: confirmation]). Owners are proposals by workstream (TODO section 10): confirm or swap by writing your name.

| # | Slide | Message (one sentence) | Source | Owner |
|---|---|---|---|---|
| 1 | What do four physiological signals know about the emotion you report? | We test whether EEG, breathing, heart and skin carry the arousal people report, whether it is about the video or the person, and whether signals add up. | `README.md` | Volodya |
| 2 | The data | 317 participants in 5 cohorts rated 27,248 ten-second videos while we recorded EEG, heart, breathing and skin; eye data were unusable (timing not aligned). | `reports/2026-11-15_labels_counts.md`, `reports/confusions.md` | Selima |
| 3 | How we got there (1): from labels to trials | Matching labels to recordings showed that 16% of trials have no recording and that cohort 4's "day 1" is really two sessions. | `results/check_trials.csv` | Volodya |
| 4 | How we got there (2): rules before results | We fixed the rules before any result (80 discovery / 237 confirmation participants, unseen people and videos, 4 negative controls), and the bar to beat is high: the video alone gives r = 0.55. | `reports/evaluation_rules.md`, `results/stepA4/a4_results.csv` | Volodya |
| 5 | Is the timing right? | Video onsets are right to within a few hundred ms at group level only (first significant at 172 ms), which is enough for windows starting 1 s after onset. | `reports/2026-11-22_timing_group.md` | Volodya / Clarisa |
| 6 | Step A: do the signals predict arousal? | Each signal alone predicts arousal on unseen people only weakly (r = 0.04–0.08 against 0.55 for the video mean), and heart rate has no informative window at all. [TODO: A1 response curves; confirmation] | `results/stepA4/a4_results.csv`, `figures/a4_physiology_vs_video.png` | Clarisa |
| 7 | Step B: crowd or self? | The signals follow the crowd's rating as well as the person's own (r ≈ 0.10) and nothing of the personal deviation (r = −0.01): with a rating reliability of r = 0.34, that means "not detectable", not "absent". [TODO: confirmation] | `results/crowd_discovery.csv`, `figures/crowd_discovery.png` | Ilyass |
| 8 | Step C: do the signals add up? | Together the signals reach r = 0.10, not clearly above breathing alone (+0.02, p = 0.058): they are largely redundant. [TODO: confirmation] | `results/step_c_discovery_contributions.csv`, `figures/step_c_discovery_subsets.png` | Selima |
| 9 | What confused us | The documents disagree on participant counts (355 / 383 / 317), labelled days are not recording days, the eye data were out of sync, and we ourselves fitted exploratory models on confirmation ratings for two days. | `reports/confusions.md` | Volodya |
| 10 | Where AI helped or failed | [TODO] One line per member, from their own experience. | team decision of 14 Nov | each member |
| 11 | Limitations | One noisy self-report per 10 s video, uncontrolled stimuli and first-version signal processing may each explain the weak result; we cannot tell which. | `paper/main.tex`, section 4.1 | Volodya |
| 12 | With 4 more weeks | Validate each signal's processing, run the personalisation curve, and ask HABS for longer videos or continuous ratings, repeated videos and the clip intervals. | TODO 10.7, section 4 | all |
