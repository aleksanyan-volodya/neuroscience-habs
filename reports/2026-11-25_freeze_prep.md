# Freeze file draft and confirmation feature table (25 Nov, Volodya)

**What I did.** `reports/frozen_choices_draft.md`: the rules of `reports/evaluation_rules.md` in short, a table of the 7 main tests with the state of their discovery analysis, and **TO DECIDE** wherever a choice is still open. `feature_table.run(data_dir, out_dir, group)` and `JOB = "feature_table_confirmation"` in `process.py` build the confirmation table with the same code, in its own folder.

**What I found.**
- Confirmation stays locked: `habs run` with the new JOB fails with `PermissionError` and writes nothing (no folder in `out` or `work`); `tests/test_feature_table.py` checks it. The discovery job is unchanged (same folder and progress file).
- The draft is not named `frozen_choices.md` on purpose: that name opens confirmation in `splits.py`, so renaming it is the freeze.
- None of the analyses that feed the 7 main tests (A4, B4, C2) exists on discovery yet, so most choices are still open.

**What surprised me.** Since 23 Nov (`ff3dc6a`) the D6 and E1–E3 jobs fitted models on the ratings of all 317 participants, confirmation included (`ALL_PARTICIPANTS = True`). Nothing recorded it. It is part 2 of the draft, to confirm with Ilyass before it goes into `reports/confusions.md`.

**Still open.** The choices marked TO DECIDE, the analysis script of the confirmation run (TODO 10.7), and the 137 cohort 1 trials at 998–999 Hz.
