# Paper and talk skeletons, Limitations paragraph (25 Nov, Volodya)

**What I did.** `paper/main.tex` (plain LaTeX, `pdflatex main.tex` twice): Abstract, Introduction, Methods, Results, Discussion, Limitations. Methods is written from the reports only. Every number carries its source file in grey (`\src{...}`), `[REF: topic]` marks a reference still to find and read, and `[TODO: ...]` marks the parts that wait for results or the freeze. `slides/outline.md` has 12 slides, one line each, with proposed owners.

**What is in it.** Methods: the dataset and cohort table, the signals, trial matching and the timing check (stated as post hoc and group-level), the discovery/confirmation split, the feature table and its discovery checks, the targets, the evaluation rules, and the all-participant runs as a deviation. Results: only the discovery baselines table (`results/baselines.csv`); placeholders for Figures 1–4, the 7 main tests and the controls. Limitations: the TODO 10.7 list, plus the placeholder signal methods, timing shown only to a few hundred ms, the missing recordings, session-wide z-scoring and the all-participant runs.

**What surprised me.**
- The `PREPROCESSED` files have 62 EEG channels; the dataset describes 64. On P001's record maps, CURATED lists 64 and PREPROCESSED lacks T9 and T10. I checked this by hand; no script saves it.
- The draft is already 7 pages for a 2–5 page limit, with Results still empty. The source tags and three figure placeholders take part of that, but Methods (about 3 pages) must shrink, or its details (trial matching, timing check, feature list) must move to a supplement.

**Still open.** The freeze hash, the columns and windows per signal, the drop rules and the C combination (all `[TODO]` until `reports/frozen_choices.md` exists). The Introduction waits for the reading of TODO 10.8. The owners of slides 1–12 must be confirmed. The "where AI helped or failed" slide is for each member to write.
