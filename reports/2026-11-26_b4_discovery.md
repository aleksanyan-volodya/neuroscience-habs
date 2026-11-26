# Crowd or self? Step B on discovery (B3, B4) (26 Nov, Volodya)

**What I did.** `python -m section10.crowd` (26 min with the controls; the main rows are identical to a first run without them), `python -m section10.figures`. Arousal z-scored over all labelled trials of the person; crowd and deviation built inside each outer fold from training participants only (B1, `reports/2026-11-25_crowd_b4.md`). Features: Clarisa's A4 (A3 windows, `section10/a4_features.py`), signals with an arousal window: EEG (occipital alpha), Resp (breath rate), GSR (fast part); no heart-rate window. Each signal alone (ridge) and all three together (second ridge of C2 on the out-of-fold opinions), folds as in `step_a4.py` (79 participants with a recording at 1 kHz). Chance: 1,000 within-participant shuffles with refit (control a). Controls (b) pre-video seconds only (−3 to 0 s, Clarisa's `pre_` features), (c) the next rated trial's features in the same recording, (d) trial position alone, with the same model and the same shuffles. Results: `results/crowd_discovery.csv`; figure `figures/crowd_discovery.png`.

**Trials.** Unseen participant: 5,922 test trials, **4,097** on a video with at least 20 training raters (69%). Unseen participant + video (participant fold k with video fold k): 1,217, **867** kept, 78 participants, about 11 trials each.

**The two main tests (all signals together, within-participant r, raw p, no Holm yet).**
| Test | Situation | r [95% interval] | p |
|---|---|---|---|
| B-crowd | unseen participant + video | 0.066 [−0.016, 0.149] | 0.055 |
| B-deviation | unseen participant | −0.008 [−0.049, 0.033] | 0.67 |

Other cells (all together): own 0.096 [0.057, 0.137] and crowd 0.101 [0.063, 0.136] on seen videos; own 0.148 [0.069, 0.222] and deviation −0.029 [−0.115, 0.067] on unseen videos. Baseline (c), video mean: own 0.57; crowd on seen videos 1.00 by construction (the crowd of a seen video *is* the training video mean); undefined on unseen videos (constant).

**Negative controls (all signals together, r and p).** Seen videos: all at chance (own −0.037 to −0.027, crowd −0.023 to 0.008, deviation −0.040 to 0.016; p ≥ 0.19). Unseen videos: own (b) 0.035 (p = 0.21), (c) 0.066 (p = 0.059); **B-crowd (b) pre-video only 0.072 [−0.010, 0.166], p = 0.053, as large as the main result**; deviation (c) 0.075, p = 0.037; position at chance everywhere (p ≥ 0.33).

**Reading (PROPOSED, you decide; G2).** Physiology follows the crowd as well as the person's own rating on seen videos, and nothing of the deviation; on unseen videos the crowd is not clearly predicted (p = 0.055, 867 trials), and the pre-video seconds alone do as well (control b), so even that weak sign cannot be credited to the response to the video. So on discovery: no sign that the body carries the personal part of arousal; the stimulus part is predicted only on seen videos, which a model can do by recognising the videos (B3). With rating reliability r = 0.34, a null deviation is "not detectable", not "absent" (G2).

**What surprised me.** (1) "All together" is below each single signal for the deviation (EEG 0.020, Resp 0.032, GSR 0.019 → −0.008; unseen videos 0.084, 0.076, 0.029 → −0.029). A possible reason, not checked: the second ridge minimises pooled error, and the deviation has a between-person part (own z has mean 0 per person, the crowd of the videos they saw does not), so it may weight the opinions for that level rather than for the within-person ups and downs. The choice was fixed before; not changed. (2) The 20-rater rule and the paired video folds leave the unseen-video cell small: its intervals are about twice as wide.

**Still open.** B2 ceilings, C6; why the pre-video seconds track the crowd rating of the next video (sequence of videos in a session, not checked). Baselines (a) and (b) per situation have no within-participant r (constant within a person); their pooled R² is not computed (B3).
