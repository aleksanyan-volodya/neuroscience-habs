# Rating distributions (Selima, 17/11)

Histograms of valence, arousal and dominance per cohort, using `load_labels()`.
Notebook: notebooks/rating_distributions.ipynb, figure: figures/rating_distributions.png

**Mean (std) per cohort**

| cohort | valence | arousal | dominance |
|---|---|---|---|
| 1 | 4.89 (2.72) | 5.19 (2.35) | not collected |
| 2 | 4.94 (2.54) | 5.25 (2.19) | not collected |
| 3 | 5.04 (2.52) | 5.18 (2.37) | 5.41 (2.89) |
| 4 | 5.16 (2.84) | 4.96 (2.52) | 5.42 (2.95) |
| 5 | 5.01 (2.75) | 4.94 (2.57) | 5.22 (3.15) |

**Whole numbers.** Cohort 1 only has whole numbers (1, 2, ..., 9), 0% non-integer.
Cohorts 2-5 use a continuous slider (85-94% non-integer, steps of 0.016).

**Share of ratings at 1 or 9**

| cohort | valence | arousal | dominance |
|---|---|---|---|
| 1 | 30.0% | 17.8% | - |
| 2 | 8.9% | 5.2% | - |
| 3 | 12.5% | 9.6% | 21.6% |
| 4 | 14.6% | 9.1% | 19.5% |
| 5 | 14.3% | 13.6% | 28.2% |

What I see: means and spreads are really close between cohorts (all around 5, std 2.2-2.8).
But the shapes are not the same: cohort 1 has way more ratings at the ends of the scale (30% at 1 or 9 for valence vs ~9-15% elsewhere)
and a bump at 5 for arousal (probably people choosing the middle when unsure ?). Cohort 4 is more "U-shaped" for valence.
Dominance is only in cohorts 3-5, so it can't be a main target (pas assez de données).

**Decision (proposal, à valider mardi):** pool the cohorts, but don't use raw ratings as they are:
standardise ratings within each participant (z-score per person) before modelling, so the different scales and
habits (cohort 1 whole numbers, people who always use the ends) don't drive the results.
Keep the leave-one-cohort-out check (10.1) to see if cohort 1 behaves differently.

Still open: is the arousal bump at 5 in cohort 1 just people picking the middle by default ? (question for the organisers maybe)
