# D4 – Number of participants per video (Ilyass, 15 Nov)

**Done:** script `d4_01_count_viewers.py` on `labels_train.csv` (trials with an arousal rating).

**Found:**
- Loading is correct: 27,248 trials and 317 participants (same as DATASET.md).
- 252 videos; 15 to 281 participants per video (median 96).
- 247 of 252 videos are rated by at least 20 participants.

**Surprising:**
- Some videos (chaise, couverts) are rated by almost all participants. They are probably the 9 neutral videos that all participants see (to check).
- Some participants saw the same video two times (example: chaise_1 has 281 participants and 285 trials).

**Open:**
- For D4, do we keep only the videos with at least 20 participants?
- Do the count again per cohort.
