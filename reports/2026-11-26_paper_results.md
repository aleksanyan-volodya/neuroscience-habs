# Paper: discovery results in, main text 4 pages (26 Nov, Volodya)

**What I did.** `paper/main.tex` restructured: main text (Abstract to Limitations) on pages 1–4, appendix on pages 5–7 (data and trial timing, feature and evaluation details, deviations and earlier versions, full step C results). Results now hold the discovery numbers of A4 (`results/stepA4/a4_results.csv`, Clarisa's A3-window features), B4 (`results/crowd_discovery.csv`) and C2–C3 (`results/step_c_discovery*.csv`), each marked "discovery" with its source; one table of the 7 main tests with an empty confirmation column; Figures 1–2 are `figures/a4_physiology_vs_video.png` and `figures/crowd_discovery.png`, the step C figure is in the appendix. Methods describe the A3 windows and the one-feature-per-signal models. `slides/outline.md`: one message sentence per slide, results marked discovery.

**What I found.** The negative story holds together on discovery: single signals r = 0.04–0.08, all together 0.10, video mean 0.55; test C p = 0.058; B-deviation −0.008; B-crowd on unseen videos p = 0.055 with its pre-video control as large. Only 6 of the 7 main tests can be run: heart rate has no arousal window, so A-ECG is "not tested".

**What surprised me.** The earlier feature set (25 Nov, fixed before any result) gave GSR r = 0.107, higher than the official A3-window version (0.039); it is disclosed in the appendix. The A4 figure's footnote says n = 80 participants; the analysis uses 79 (one has no usable recording).

**Still open.** Confirmation column and Holm; A1–A2 (waiting for the fixed A1 test); the covariate version of breathing's pre-video control; B2 ceilings; Introduction references (TODO 10.8); the freeze hash.
