# Do body and brain signals follow the video or the person?

HABS Neuro-AI Hackathon 2026, team 27, Multimodal AI track.

## Research question

What do four physiological signals (EEG, heart, breathing, skin) know about the emotion that a person reports?

- **Step A:** Do the signals respond to the videos, when, and does each signal carry information about the rating?
- **Step B:** Crowd or self: how much of what we predict is the video, and how much is the person?
- **Step C and D6:** Do the signals add up? Do EEG and body signals carry the same information or different information?

Main target: the arousal rating (1 to 9). All results below come from the 80 discovery participants and are exploratory.

## Main result

The weak link between the signals and the arousal rating follows the video, not the person's own reaction.
Individual-specific information was not detectable at this rating reliability (r = 0.34 from 35 neutral pairs).

![B5: slopes of the rating on each signal feature](results/stepB5/b5_coefficients.png)

*Double centring (B5). When we remove both the person's mean and the video's mean, all 16 slopes lie between −0.016 and +0.030 SD of rating per SD of signal.*

| Step | Question | Result |
|---|---|---|
| Response curves (A1) | Do the signals change during the video? | All signals change. For EEG alpha and heart rate, the change is not larger than the drift before the video starts. |
| Prediction from each signal (A4) | Does each signal predict the rating of new participants? | Weakly: pooled R² ≤ 0.003. The video-mean baseline (mean rating of the video by other people) reaches R² = 0.30. |
| Crowd or person (B4) | Do the signals predict how a person's rating differs from the crowd? | No: r = −0.008 [−0.049, 0.033]. |
| Double centring (B5) | Is there a link when the person's mean and the video's mean are removed? | No: the slopes fall to about 0 (figure above). |
| Personalisation (B6) | Do a person's own first trials help? | No: 5 to 20 own trials do not improve the prediction. |
| Combining signals (C, gate G3) | Do EEG and breathing together beat breathing alone? | No: +0.012 [−0.008, 0.033]. The two signals are independent, but each is weak (C5). |
| EEG against body signals (D6) | Do EEG and body signals carry the same information or different information? | Body signals: R² = 0.0185 [0.0053, 0.0277], against 0.2414 for the video-mean baseline. EEG alone: no R² interval above 0. Adding EEG to the body gives no detectable gain. |

Intervals are 95 % intervals from resampling participants.

## Repository layout

| Path | Content |
|---|---|
| `labels.py`, `trials.py`, `epochs.py`, `splits.py` | Shared code: labels, trial table, signal windows, participant splits |
| `feature_table.py` | Shared feature table (one row per trial) |
| `evaluate.py`, `baselines.py` | Scores, intervals, baselines |
| `step_a*.py`, `step_section4.py` | Step A and signal checks |
| `step_b*.py`, `section10/crowd.py` | Step B |
| `section10/` | Step C |
| `d6*.py`, `D6.md` | D6 (details in `D6.md`) |
| `process.py` | Entry point of the GPU jobs (`JOB` selects the job) |
| `split_files/` | Discovery / confirmation split, video folds, excluded GSR sessions |
| `reports/` | One short note per task; `confusions.md` lists what confused us |
| `results/`, `figures/`, `logs/` | Outputs, figures and job logs |
| `paper/` | Report (LaTeX) |
| `tests/` | Tests of the shared code and of the analyses (`pytest`) |

## How to reproduce

**1. Install**
```bash
pip install -r requirements.txt
pip install "habs-hack[storage] @ git+https://github.com/HABS-BRAIN/habs-hack@main"
```
The second line installs `habs`, the command-line tool of the hackathon. It runs `process.py` on your machine
(`habs run`) and downloads the outputs of the GPU jobs (`habs get`).

**2. Get the data.** See [DATASET.md](DATASET.md).

**3. Build the feature table** (steps A, B and C read it). Set `JOB = "feature_table"` in `process.py` and run it as a
GPU job (Actions → HABS → Run workflow). The table is about 60 MB, and `habs get` refuses outputs above 25 MB,
so download it with our script:
```bash
export HABS_SAS='<results link>'
python -m section5.download_table <job_id> data/features
```

**4. Run each step**

| Step | Command |
|---|---|
| Response curves, timing (A1-A3) | `python step_a.py --out results/stepA` |
| Prediction from each signal (A4) | `python step_a4.py` |
| Stability of the response (A5) | `python step_a5.py` |
| Muscle check (A6) | `python step_a6.py` |
| Prediction ceilings (B2) | `python step_b2_ceilings.py` |
| Crowd or person (B4) | `python -m section10.crowd` |
| Double centring (B5) | `python step_b5.py` |
| Personalisation (B6) | `python step_b6.py` |
| Expected answers (B7) | `python step_b7.py` |
| Slope differences (B9) | `python step_b9.py --exclude-sessions split_files/gsr_excluded_sessions.csv` |
| Combining signals (C1-C3) | `python -m section10.step_c` |
| Timing, redundancy, crowd, coupling (C4-C7) | `python -m section10.step_c4` (and `step_c5`, `step_c6`, `step_c7`) |
| EEG against body signals (D6) | GPU jobs and local scripts: see [D6.md](D6.md) |

**5. Run the tests**
```bash
pytest
```

## Limitations

- Only the discovery participants are used, except the D6 test on 190 other participants. Some D6 experiments were first run on all participants, so these 190 participants are not untouched. No result is confirmed.
- Rating reliability is weak, so "not detectable" does not mean "absent".
- The A3 windows used in A4, B4 and step C were chosen on the same participants, so these scores are optimistic.
