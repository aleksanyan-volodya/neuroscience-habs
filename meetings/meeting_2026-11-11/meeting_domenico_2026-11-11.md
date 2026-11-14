# Meeting with Domenico (HABS CSO) – 11 Nov 2026

## 1. Gaze timing problem (slides 7–8)

- He agrees it is a major problem: the gaze sampling is not constant, and not the same as the other signals.
- Possible fix: find the eye movements in the EEG (easy), then realign the gaze on them.
- He is not sure it will work for us. Alignment on blinks (< 100 ms) can work only if the gaze sampling is high enough.
- Other option: analyse all the signals except the pupil.

## 2. Brain or muscles?

- Muscle activity gives large signals in the EEG. Cleaning removes it, but residuals stay. Even with cleaning, some activity is missed (overlaps).
- Discussed: use the CURATED (raw) data to study the muscle activity.
- Questions: did the cleaning work? What is left? Is it useful for decoding?
- Between multimodal AI and preprocessing. **He said it is interesting to do.**

## 3. Crowd or self?

- Difficult question. HABS also had this problem.
- 10 s is short but enough to create an emotion. But people often give the answer they are "supposed" to give.
- Example: a video can increase arousal, but the emotion is negative because of one negative detail.
- The crowd rating follows the expected response of the video.
- HABS has no clear answer. They test new protocols to avoid the problem.
- He said: "at a single person level, we can organize the work better" (not sure what he meant – add it if you understood).
- Advice: keep this problem in mind. **If we choose it: complex and difficult.**

## 4. Redundant or complementary?

- Main question: why does combining signals help, or not?
- The signals have different speeds, from fast to slow: brain, pupil, heart, respiration, skin.
- Clarisa's idea: isolate each signal for emotion first, then test combinations.
- Questions: which combinations work? Do body and brain answer at the same time?
- He also said: some people get bored during the videos, and adding signals does not always improve the prediction.

## 5. Plan to 30 Nov

- He thinks the plan is good. He likes the independent experiments.
- He asks us to touch base with him often.
- Until 22 Nov: very iterative work, do not lose hope.

## Next steps

1. Choose the direction before 15 Nov.
2. Create `TODO.md`.
3. Fix the next meeting with Domenico (no date yet).
