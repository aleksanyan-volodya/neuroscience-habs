# Feature table on the GPU: ready, not run yet (22 Nov, Volodya)

**What I did.** `process.py` has a switch, `JOB = "d6"` (default, D6 unchanged) or `"feature_table"` (calls `feature_table.run`). Tested with `habs run` on a copy of the repo with the switch set: on `sample/` it stops with "nothing to do" (no `labels_train.csv` there); on `./data` I simulated two platform jobs sharing a `$HABS_WORK` folder. `section5/compare_tables.py` compares two builds file by file.

**What I found.**
- Job 1 found 13 of 14 participants already in `$HABS_WORK` and computed only P159; job 2 skipped all 14. The P159 file built through `habs` equals the earlier local one (same NaN positions, largest difference 0.0).
- P159 took 22.9 s this time against 88.6 s in the first build (disk cache warm, no other job running), so the earlier timing (0.63 s per trial) is an upper bound.

**What surprised me.** A platform job writes to a new `out/<job_id>/` folder each time, so "skip what is done" cannot work through `out_dir` alone. The habs-hack source describes a team folder `work/` "that carries from one job to the next", reached through `$HABS_WORK`; it is not in the README.

**Still open.** Whether `$HABS_WORK` is really set on a GPU job: the first log line says where the files go. If it is not, every job restarts from zero and the loop needs another way to know what is done. `habs get` refuses more than 25 MB; the discovery table (about 60 MB) comes through the results link.
