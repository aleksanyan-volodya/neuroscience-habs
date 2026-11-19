# Where does rating variance come from? (Selima, 19/11)

Notebook: notebooks/rating_variance.ipynb, figure: figures/rating_variance.png

Method: adjusted R² of the video mean only, the participant mean only, and video + participant together (additive model).
rest = 1 − R²(video + participant). 95% CI from 200 bootstraps resampling participants (not trials). Raw ratings, all cohorts pooled.

| rating | video | participant | rest |
|---|---|---|---|
| arousal | 32.7% [30.8, 36.0] | 9.4% [7.7, 10.8] | 57.9% [54.9, 59.6] |
| valence | 73.8% [72.9, 75.3] | 1.0% [0.6, 1.4] | 24.7% [23.2, 25.6] |

(the three parts add up to ~100% because almost everyone sees the same videos, so video and participant barely overlap)

What it means:
- **Valence is mostly the video** (74%): knowing only which video was shown already gives most of it. Personal style almost doesn't matter.
- **Arousal is much more personal**: the video explains only one third (same as Ilyass found, ouf), the participant's style ~9%, and almost 60% is "rest" (personal reaction to that video + noise).
- So for arousal, a model knowing only the video can reach R² ≈ 0.33, only the person ≈ 0.09. To beat that, the signals have to catch the personal reaction.

Still open: redo it with per-participant z-scored ratings (our pooling decision), the participant part should drop to ~0.
