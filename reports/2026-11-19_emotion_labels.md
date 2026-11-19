# Emotion labels (Selima, 19/11)

Notebook: notebooks/emotion_labels.ipynb, figure: figures/emotion_labels_confusion.png,
the 6 confusion tables as CSV in results/emotion_labels/

**Class counts (final_emotion_label, 27,248 trials):** neutral 3,058 · joy 2,833 · disgust 2,771 · relaxation 2,664 · anger 2,644 · sadness 2,458 · curiosity 2,399 · fear 2,295 · excitement 1,847 · sensuality 1,838 · surprise 1,562 · guilt 879.
Classes are rather balanced except guilt (only 3%). The full counts for the 4 label columns are in the notebook.

**Agreement between labels**

| pair | trials | agreement | kappa |
|---|---|---|---|
| default vs expected | 27,248 | 71.7% | 0.69 |
| default vs self-report 1 | 18,876 | 47.3% | 0.43 |
| default vs final | 27,248 | 60.7% | 0.57 |
| expected vs self-report 1 | 18,876 | 45.3% | 0.40 |
| expected vs final | 27,248 | 71.3% | 0.69 |
| self-report 1 vs final | 18,876 | 84.1% | 0.83 |

What I see:
- The label planned for the video (default / expected) matches what people say they felt (self-report) only ~45% of the time. People don't feel what the video is "supposed" to make them feel (assez logique en fait).
- final is very close to the self-reports: it's one of the 3 self-reports in 93.8% of trials. So final is mostly the participant's own answer.
- Cohort 1 has no self-report at all, so its final label must come from somewhere else (expected label + ratings ?).
- default has a lot of "guilt" (3,675) but final has very few (879): people rarely say they feel guilty.

Reminder: final_emotion_label is partly computed from the ratings, never use ratings to predict it.

Still open: how exactly is final built for cohort 1? (question for the organisers)
