# Missing data and flags (Selima, 19/11)

Notebook: notebooks/missing_data.ipynb, figure: figures/missing_data.png

**Missing values per cohort (only columns with something missing)**

| column | c1 | c2 | c3 | c4 | c5 |
|---|---|---|---|---|---|
| gender | 1.1% | 0 | 0 | 0 | 0 |
| day | 3.1% | 0 | 0 | 0 | 0 |
| valence / arousal | 0.1% | 0.0% | 0.6% | 0 | 0 |
| dominance | 100% | 100% | 0.6% | 0 | 0 |
| self_reported_emotion_1 | 100% | 0 | 0.6% | 0 | 0 |
| self_reported_emotion_2 | 100% | 41% | 44% | 44% | 35% |
| self_reported_emotion_3 | 100% | 79% | 78% | 75% | 68% |
| video_presentation_order | 100% | 0 | 0 | 0 | 0 |

- **flagged_outliers**: 0 flagged trials among the 27,248 labelled ones (it's only missing for the 2,266 unlabelled rows). So the flag removes nothing (bizarre ?).
- **Dominance**: only cohorts 3, 4, 5 (96 participants, 7,844 trials).
- 27 trials have no valence/arousal (8 in c1, 2 in c2, 17 in c3).
- 263 trials have no day (P042, P103, P130 completely, 2 trials for P118 and P204).
- Cohort 1 has no self-reports and no presentation order (so no order-effect analysis for cohort 1).

**Rule proposed (à valider):**
1. Keep all labelled trials (load_labels()). No trial is flagged, so "drop flagged trials" changes nothing, we keep the rule for later data anyway.
2. For valence/arousal targets, drop the 27 trials without a rating.
3. Keep trials without day (group with dropna=False), they are fine for labels-only work.
4. Dominance: only use it in analyses limited to cohorts 3–5, never as a main target.

Still open: why is flagged_outliers always 0? Is the flag maybe in another file? (question for the organisers)
