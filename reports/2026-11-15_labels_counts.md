# Labels - counts (Selima, 15/11)

Re-did the loading first (same as Volodya's task): loaded labels_train.csv with na_values=["TESTSUBJECT"] and dropped the rows with no
final_emotion_label (notebook in notebooks/labels_load_and_counts.ipynb).

Got 27,248 trials and 317 participants, same as DATASET.md (ouf).
We lose 2,266 rows out of 29,514 because they have no final label.

| cohort | participants | sessions | trials |
|---|---|---|---|
| 1 | 106 | 203 | 8,353 |
| 2 | 115 | 215 | 11,034 |
| 3 | 30 | 85 | 2,742 |
| 4 | 52 | 52 | 4,811 |
| 5 | 14 | 14 | 308 |

(sessions = participant x day)

- trials per participant: ~86 on average, but goes from 18 to 108
- 252 different videos, each one seen by ~108 people (min 15, max 281)
- 247 videos seen by 20+ participants, so almost all of them (plutôt rassurant pour la baseline "video mean")

What surprised me: cohort 5 is really small, 14 people and ~22 trials each (bizarre ?).
Cohort 3 is the only one with 3 days.

Still open: do we keep cohort 5 or not? (à discuter mardi)
