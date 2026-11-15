# Labels - counts (Selima, 15/11)

Re-did the loading first (same as Volodya's task): loaded labels_train.csv with na_values=["TESTSUBJECT"]
and dropped the rows with no final_emotion_label (notebook in notebooks/labels_load_and_counts.ipynb).

Got 27,248 trials and 317 participants, same as DATASET.md (ouf).
We lose 2,266 rows out of 29,514 because they have no final label.

**Per cohort**

| cohort | participants | sessions | trials |
|---|---|---|---|
| 1 | 106 | 203 | 8,353 |
| 2 | 115 | 215 | 11,034 |
| 3 | 30 | 85 | 2,742 |
| 4 | 52 | 52 | 4,811 |
| 5 | 14 | 14 | 308 |

(sessions = participant x day)

**Trials per participant**

| mean | median | min | max |
|---|---|---|---|
| 86 | 95 | 18 | 108 |

**Videos**

| distinct videos | participants per video (mean) | median | min | max | videos seen by 20+ participants |
|---|---|---|---|---|---|
| 252 | 108 | 96.5 | 15 | 281 | 247 |

So almost all videos are seen by 20+ people (plutôt rassurant pour la baseline "video mean").

What surprised me: cohort 5 is really small, 14 people and ~22 trials each (bizarre ?).
Cohort 3 is the only one with 3 days.

Still open: do we keep cohort 5 or not? (à discuter mardi)
