# Evaluation rules written down (22 Nov, Volodya)

**What I did.** `reports/evaluation_rules.md` gathers in one file the rules of TODO section 6 and 10.1: who is analysed (discovery / confirmation, cohort 5), targets, feature standardisation, onset rule, models and cross-validation, metrics, intervals, chance, baselines, the 7 main tests with Holm, the 4 negative controls. It is written before any result on the main targets.

**What I decided where TODO left it open.**
- Within-participant correlation: participants with fewer than 5 test trials or constant ratings are left out and counted.
- Chance: 1,000 within-participant shuffles; intervals: 2,000 participant resamples.
- Main tests use metric (1); test C uses the participant-resampled difference "all signals − best single".

**What surprised me.** The current D6 scripts (`d6_01_features.py`, `d6_02_models.py`) differ from these rules on five points: features z-scored per participant instead of per participant-day; EEG window from 0 s instead of 1 s; ridge penalty chosen by leave-one-trial-out (RidgeCV default) instead of a participant-grouped inner split; pooled R² only, without the within-participant correlation; GroupKFold instead of the cohort-balanced folds of `splits.py`. The D6 docstring also still says a person can have several IDs (the organisers said no, 19 Nov).

**Still open.** All four of us read the file. Then D6 is aligned with it, or the rules are changed with a dated reason.
