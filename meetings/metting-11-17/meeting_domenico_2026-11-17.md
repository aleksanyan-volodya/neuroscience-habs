# Meeting with Domenico (HABS CSO) – 17 Nov 2026

DRAFT. Written from the notes of Ilyass. "(not sure)" = the note-taker is not sure. "(not clear)" = the note is not complete. Do not use these points as facts.

Present: Domenico, Clarisa, Volodya, Ilyass.
Slides: "HABS Neuro AIHackahton.pdf" (team update, 17 Nov, 7 pages).

## 1. Dataset in brief (slide)

- Team: we do not use the eye data.
- Addendum (Domenico): the same person can have different IDs. How to find these persons: not discussed.
- 29 held-out test participants: Domenico said that 80% or more of the data (not sure) is given to us, and we choose the train/test split. The held-out participants are for validation.
- Volodya: we do not know anything about the held-out participants.

## 2. Our approach (slide)

- Domenico: the word "Verify" is a bit misleading.
- He asked: how do we plan to explore the data (gigabytes of data, many videos and subjects)? Do we look at the raw data first to get an idea?
- Team: yes, we plan to do that.

## 3. TODO (slide)

- Domenico asked: which type of raw signal do we use, and how do we average?
- Domenico: with averages, we will not see much. These signals are small. Treat the data participant by participant.
- Example: a person without hair gives higher voltages than a person with hair. Normalize each participant (z-scoring, not sure) before averaging.
- Team plan: averages + look at each participant:
  - mean per individual,
  - mean per group,
  - mean per video,
  - compare the signal before the video and during the video (how much it changes),
  - predict some types of emotions,
  - choose a pool of participants.
- Domenico agrees. This is why HABS gives some participant files before we run jobs on the cloud.
- Domenico (critique): there is a balance between the part of the signal that is related to the stimulus and the part that is not.
- "The same video watched by the same participants" (not clear).
- A person can have a peak at the start of the video. Maybe not all persons have this peak.
- An average on 10 s gives little information. They (HABS, not sure) tried it and it did not work well.
- Try different windows: the full length, or other windows.

## 4. Main challenge (Domenico: very important)

- The EEG oscillates all the time. If we average, everything looks the same.
- Different modalities show different behaviour (not clear).
- Approaches based on means can make this problem worse (end of the sentence not clear).
- We must think about how to separate the signal of one participant from the signal of the group.
- Main goal: one script that reproduces everything.

## 5. Limitations (slide)

- There is a lot of noise.
- Pupil and gaze: we cannot align them in time with the other signals, but we can still use them alone. (Example given: not clear.)
- 10 s is too short for skin conductance, but too long for EEG.
- The 9 neutral videos are approximately the same for all participants. The other videos were chosen from the participant preferences, asked before the videos (not sure).
- Limitation 1 (expected answers): maybe people give the expected answer. Maybe some extreme videos get the expected answer, and some do not. Domenico: the idea of "expected" answer is interesting to explore.

## 6. Questions (slide)

Question texts: copied from the slides. Answers: from the notes.

1. "Does the eye-data ban cover pupil size too?"
   - The pupil values are correct, but their time position is not. We can use the pupil alone. We cannot say that there is a link between the EEG and the pupil at a given time.
2. "What are the 29 held-out participants used for? Is there any final evaluation on them?"
   - See section 1 (answer given during the "Dataset in brief" slide). Final evaluation: not noted.
3. "Is there a list of people with several participant IDs?"
   - See section 1: the same person can have different IDs. A list: not noted.
4. "PREPROCESSED: we know the ICA settings (Picard + ICLabel, thanks Kévin). Still missing: filters, reference, interpolation, resampling. Is there a written document?"
   - All the information is in the document on the repo or on the web page. Ask in the channel.
5. "What does rating_tool = default vs emotinder mean in the metadata, and is it the same thing as expected_emotion_source in the labels?"
   - A default rating means that the calibration was not good. The tool then gives a default value: the value asked before the video (not sure). Link with expected_emotion_source: not noted.
6. "ECG labelled mV but offset near −9454 and spread near 155: what is the real unit?"
   - These values seem too extreme. When we have such values: discard them, or make them useful? Real unit: not noted.
7. "Cohort 5 is really small - 14 people and ~22 trials each (bizarre ?)"
   - Sometimes a cohort is just small in number of participants (not sure).
8. "355 participants & about 27,000 trials don't match Dataset paper's 383 participants and 30,669 valid ratings??"
   - Similar to question 2 (not clear).

## 7. Videos and flashing effect

- We do not have access to the videos. Most videos come from YouTube. Because of the rights, they cannot be in the dataset, but HABS can give the links.
- Some videos are longer than 10 s, and the clip is not always the start of the video. We do not know the exact interval.
- Advice: flashing effect. The simple fact that something appears on the screen changes the EEG.
- Usually, people remove the first part to remove the flash (not sure).
- Best way: plot the summed PSD of our signals (not sure).
- There is still a gap between the activity during the video and before the video (neural activity).
- It might work with EEG only if we restrict to the occipital channels (not sure: keep only these channels, or remove them?).
- The only way: remove the flashing effect, then use the signal.
- Good approach, but we must make our questions more precise. Very time-consuming.
- ECG and respiration are slower (not clear).
- Probably enough to see something in the EEG. Very complicated.
