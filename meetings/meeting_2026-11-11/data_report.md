# Exploratory data analysis: P001 day 1 (meeting 11 Nov 2026)

All numbers come from `eda.py` and are written to `figures/numbers.json`.
To regenerate everything, run from the repo root:

```
.venv/bin/python meeting_2026-11-11/eda.py
cd meeting_2026-11-11 && pdflatex main.tex && pdflatex main.tex
```

## What was available

| Item | Local? | Notes |
|---|---|---|
| `sample/` (P001 day 1, resting-state and artefact, CURATED and PREPROCESSED) | yes | 4 BDF files with record maps, plus 2 metadata JSONs |
| `labels_train.csv` | **no** | Hugging Face CLI is not logged in, and an anonymous request returns HTTP 401 (the dataset is gated). Nothing was downloaded. |
| emotion-video `.bdf` | **no** | Not in `sample/` |

**Everything below is one participant on one day.** Nothing here generalises yet.

## Findings

1. **Session structure** (metadata JSON, fig1):
   - P001 day 1 has 3 segments: resting-state (95 s), emotion-video (14.3 min, 36 videos) and artefact (3.5 min). They happen about 33 min apart in the session.
   - Videos start every 21.2 s (median; range 16.5–37.6 s). The first gap is 74 s.
   - The 36 videos are 3 per emotion category, for 12 categories.
   - The "eyes open" part of resting-state is marker 10002, "quiet rest *without blinking or moving*" (30 s). Plain "eyes open" rest (10000) appears only in the artefact recording (2 × 60 s).
2. **Alignment and rates** (fig2):
   - Every signal is on one 1 kHz grid.
   - Gaze and pupil are stored at 166.36 Hz (effective), so 83.4 % of grid rows are NaN.
   - At the native rate, 0 gaze or pupil samples are NaN, even with eyes closed. The tracker keeps producing values.
3. **Alpha sanity check** (fig3, PREPROCESSED):
   - Occipital (O1, O2, POz) alpha power (8–12 Hz) is ×15.5 higher with eyes closed than eyes open, and higher in all 62 channels.
   - The largest increases are at POz, P9, P7, P8 and P10 (×18–21). The smallest are at AF8, AF7 and F9 (×2.8–4.3).
   - The alpha peak is at 8.75 Hz with eyes closed (Welch, 0.25 Hz resolution).
4. **Gaze appears misaligned with EEG and markers** (fig4, fig5b). This is the main problem found.
   - **Resting-state:** O1/O2 alpha rises in the 32–34 s window, at the eyes-closed marker (35.08 s). The pupil trace keeps an "eyes open" pattern (≈ 4 mm with blink dips; 2.7 % of samples < 2.5 mm between 35 and 70 s) until about 70 s. After that it becomes a noisy ≈ 2 mm signal (91 % < 2.5 mm).
   - **Artefact task (CURATED):** Fp1 and F7−F8 show the instructed eye movements inside the instructed 5 s windows. Gaze x and y show the same left-right and up-down patterns roughly 6–8 s later, judged by eye.
   - The apparent offset differs between the two recordings (~35 s vs ~6–8 s).
   - Two automatic lag estimates gave unstable answers, so no lag number is claimed: envelope cross-correlation peaked at the edge of the ±15 s range, and blink-to-pupil-dip matching found ≤ 0.39 match.
   - *Hypothesis:* `bdf_loader.load_bdf` places gaze samples evenly between the gaze onset and the end of the recording. Its docstring says "Gaze timestamps are estimated, not the original per-sample XDF timestamps". If the stored gaze samples do not span the same time as the EEG, that would produce an offset that varies by recording. Not verified.
5. **Other signal quality notes:**
   - Curated and preprocessed ECG both carry a DC offset of ≈ −9454 in a channel labelled mV (std ≈ 155). A 155 mV ECG would be implausible, so the unit label may be wrong (unverified).
   - Heart rate ≈ 86 bpm (rough R-peak detection, resting-state).
   - The GSR trace has a fast ripple of about ±0.02 µS on a 2.4–2.5 µS level (fig2). Its source was not checked.
   - The PREPROCESSED artefact file is 1.79 s shorter than CURATED (210 534 vs 212 323 samples). Cross-correlation of respiration shows the two are aligned (lag 0). Only the end is cut, after the last marker.
   - The CURATED artefact file itself ends 3.1 s before the requested segment end in its metadata.
6. **What preprocessing removes** (fig6, Fp1 RMS 1–40 Hz, PREPROCESSED / CURATED with average reference):
   - Kept: 40 % even during still rest, 31 % for swallowing, 46 % for blinks, 80 % for head up-down.
   - The reduction is not specific to artefacts, so this figure says little about ICA quality. It is not in the slides.
   - In PREPROCESSED artefact data, O1 still reaches ±600–870 µV.
7. **P001's ratings** (fig7; from `metadata.json`, **not** `labels_train.csv`):
   - Valence and arousal correlate at r = −0.61 (n = 36).
   - All ratings are whole numbers, and 10/36 valence ratings are at an extreme (1 or 9).
   - 4 trials have `rating_tool = default` instead of `emotinder`. What "default" means is unknown.
8. **fig5 (artefact signature heatmap):** this is in the figures folder but **not** in the slides. Its gaze columns are computed in the instructed windows, so if finding 4 is right they are wrong. For example, "eyes up-down" shows gaze x ×19.

## What could not be analysed, and why

- Everything in the brief's priority 1 (cohorts, rating distributions, `final_emotion_label`, agreement across participants per video, outlier flags). `labels_train.csv` needs approved Hugging Face access on this machine.
- Stimulus-locked responses (GSR and heart rate around video onset). There is no emotion-video file locally.
- Any comparison across participants or days.

## Problems and opportunities

- **Problem / first to-do:** check gaze–EEG alignment on more recordings, ideally with the original XDF timestamps if HABS can share them. Ask the organisers. Until this is settled, any study of time lags between signals or any gaze-based feature is at risk.
- **Opportunity:** the artefact task gives ground-truth events (blinks, saccades) that both EEG and the eye tracker see. That makes it a natural calibration for measuring and correcting the gaze lag per recording, which could be a small research contribution in its own right.
- **Opportunity:** pupil "diameter" with eyes closed is a noisy ≈ 2 mm signal rather than NaN. A simple rule could detect eyes-closed and invalid samples. Pupil features need this mask.
- **To check:** the ECG unit and offset. A high-pass filter is needed before R-peak detection.
- **Open question:** the "no blinking" eyes-open condition (10002) is not plain eyes-open rest. Comparisons with other datasets should keep this in mind.
