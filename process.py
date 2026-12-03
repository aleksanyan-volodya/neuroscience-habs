"""The only file the platform calls. JOB picks what it runs:

- "d6": the D6 feature table, then the models (below).
- "labram_embeddings": one frozen-LaBraM embedding per labelled trial (d6_labram_embeddings.run;
  task T7). Nothing below applies to it. FIRST, LIMIT and TIME_BUDGET_S are used.
- "labram_models": task T8 in one job: the D6 feature table (no covariances, no d6c models), then the
  LaBraM embeddings, then d6l_models.run (ridge on the embeddings). See d6l_models.run_in_job.
- "d6_residual": task T6 in one job: the D6 feature table and the covariance matrices, then the LaBraM
  embeddings, then d6r_models.run (ridge on arousal_z - video_mean, and Holm for 3 tests). See
  d6r_models.run_in_job. The big files are removed at the end so that `habs get` can work.
- "e1_models": experiment E1 in one job: the D6 feature table (no covariances), then the 310 EEG band
  powers of each trial (62 channels x 5 bands, d6e_features.py), then d6e1_models.run (ridge on the 310
  numbers, on the 5 EEG features, on physiology and on the fusions, two targets, video_mean). See
  d6e1_models.run_in_job. The big files are removed at the end so that `habs get` can work.
- "e2_models": experiment E2 in one job, built like "e1_models": the D6 feature table (no covariances), the 310
  EEG band powers of each trial, then d6e2_models.run (RBF kernel model on the 310 numbers, on physiology and on
  the sum of the two kernels, with the ridge models of E1 in the same job, two targets, video_mean). It needs a GPU
  (PyTorch is in the image). It stops by itself, with a message, if it would run past E2_JOB_LIMIT_S. See
  d6e2_models.run_in_job.
- "e3_models", "e3a_models" and "e3b_models": experiment E3 (XGBoost on the GPU), built like "e2_models".
  "e3_models": all the blocks in one job (XGBoost on the 310 EEG numbers, on physiology and on the fusion of
  315 columns, with the three ridge controls). "e3a_models": XGBoost on the 310 EEG numbers and on physiology,
  with the ridge controls. "e3b_models": XGBoost on the fusion (315 columns), with its ridge control. Two
  targets, video_mean. Each job saves its own files (prefix d6e3, d6e3a or d6e3b). It needs xgboost
  (requirements.txt). If the next fold could run past
  E3_JOB_LIMIT_S, it stops and SAVES the finished folds (PARTIAL in the log). See d6e3_models.run_in_job.
- "e23_models": E2 and E3 in ONE job (30 Nov, to get the predictions of both in one run): the D6 feature table (no
  covariances), the 310 EEG band powers of each trial once, then d6e2_models.run_in_job, then d6e3_models.run_in_job
  with the job "e3" (all the blocks). The 310 numbers are kept after E2 for E3. Files: d6e2_* and d6e3_*. If E2 fails,
  E3 still runs (run_in_job never raises). See d6e2_models.run_in_job and d6e3_models.run_in_job.
- "windows_models": part 1 of the plan of 28 Nov, in one job built like "e1_models": the D6 feature table (no
  covariances), then for each trial the 310 EEG numbers in five windows and 8 body numbers in two halves
  (d6w_features.py), then d6w_models.run (ridge on 12 models, two normalisations per person and per session, two
  targets, video_mean). See d6w_models.run_in_job. The big files are removed at the end so that `habs get` can work.
- "t_models": part 3 of the plan of 28 Nov, in one job: the D6 feature table and the covariance matrices, then the LaBraM
  embeddings (of the participants of the table only), then d6t_models.run: experiment B, task T8 and task T6 again on
  the same trials and folds, targets t1 and t2 (T6: t2 only), no p-value. It stops after a finished fold and SAVES the
  finished folds if the next one could run past T_JOB_LIMIT_S (PARTIAL in the log). See d6t_models.run_in_job. The big
  files are removed at the end so that `habs get` can work.
- "hrv_models": part 5 of the plan (30 Nov), in one job built like "windows_models": the D6 feature table (no
  covariances), then for each trial two heart rate variability numbers from the ECG (d6h_features.py), then
  d6h_models.run: ridge models on the body only, on one block of numbers each (the 5 body numbers, heart rate alone,
  skin level alone, breathing alone, with and without the two HRV numbers), two targets, video_mean, no p-value. See
  d6h_models.run_in_job. The big files are removed at the end so that `habs get` can work.
- "feature_table": the shared feature table of TODO section 5 (feature_table.run;
  columns in reports/feature_table_dictionary.md). Nothing below applies to it.
- "feature_table_confirmation": the same table for the confirmation participants. Refused
  (PermissionError) until reports/frozen_choices.md exists; for the confirmation run only.
- "feature_table_breath": recompute only the breathing columns of the discovery files already in
  $HABS_WORK/feature_table, with the 15 s respiration margin of the 26 Nov fix (feature_table.patch_breath).
  Skips files already patched, so it can be run again until the log says every file is done.

D6:
1. Runs d6_01_features.build_table on the chosen participants (ALL_PARTICIPANTS), one at a time.
2. When every chosen participant is done, runs d6_02_models.run on the whole table:
   ridge on EEG, on physiology and on both (GroupKFold over participants).
3. Experiment B (COVARIANCES = True): for every trial, the 62x62 covariance matrix of the EEG
   window (d6b_01_covariances.py), then d6b_02_models.run: the same models with the EEG as a
   Riemannian tangent-space vector instead of 5 band powers. Experiment A is not changed.
4. Experiment C (RUN_C = True, needs the covariance matrices of step 3): d6c_models.run, the
   models of A and B again with an inner GroupKFold for the ridge strength, one penalty per
   block in the fusion, and the same trials and folds for A and B.
   RUN_AB_MODELS = False skips the models of steps 2 and 3 (the features and matrices are
   still computed); their results of 23 Nov 2026 are in the project documents.

It writes into out_dir:

    features/P###.csv   the feature table of one participant (written as soon as it is done)
    d6_features.csv     all finished participants together
    progress.csv        one row per participant: ok, no rows, error, or not started
    removed_sessions.csv  the sessions left out, with the reason (channel not at 1 kHz,
                        GSR flat or nearly constant)
    d6_results.csv, d6_predictions.csv, d6_folds.csv   the models (step 2)
    d6b_covariances_index.csv   the trial keys of the covariance matrices (step 3)
    d6b_results.csv, d6b_predictions.csv, d6b_folds.csv   the models of experiment B (step 3)
    d6c_results.csv, d6c_predictions.csv, d6c_folds.csv   the models of experiment C (step 4)
    d6b_covariances.npy   the matrices (about 0.5 GB), kept only if KEEP_COVARIANCES is True
                        or if the models of experiment B or C failed
    d6e_eeg310.npy      (JOB "e1_models") the 310 z-scored EEG numbers of each trial, with d6e_eeg310_index.csv
                        and d6e_eeg310_columns.csv; removed after the models unless KEEP_EEG310 is True
    d6e1_results.csv, d6e1_comparisons.csv, d6e1_folds.csv, d6e1_predictions.csv   experiment E1
    d6e2_results.csv, d6e2_comparisons.csv, d6e2_folds.csv, d6e2_predictions.csv   experiment E2
    d6e2_*.csv and d6e3_*.csv together (JOB "e23_models"); d6e3_*.csv (JOB "e3_models"), d6e3a_*.csv (JOB "e3a_models") or d6e3b_*.csv (JOB "e3b_models"): results, comparisons, folds, predictions   experiment E3
    d6w_brain.npy       (JOB "windows_models") the raw EEG numbers of each trial in five windows, (n, 5, 310), with d6w_halves.npy
                        (n, 8), d6w_index.csv and d6w_columns.csv; d6w_brain.npy is removed after the models unless KEEP_WINDOWS is True
    d6w_results.csv, d6w_comparisons.csv, d6w_norm_comparisons.csv, d6w_folds.csv, d6w_nan_share.csv, d6w_predictions.csv   part 1
    d6t_results.csv, d6t_comparisons.csv, d6t_folds.csv, d6t_predictions.csv   part 3 (JOB "t_models")
    d6h_hrv.npy         (JOB "hrv_models") the HRV numbers of each trial, (n, 4), with d6h_index.csv; removed after the models
    d6h_results.csv, d6h_comparisons.csv, d6h_folds.csv, d6h_nan_share.csv, d6h_predictions.csv   part 5 (JOB "hrv_models")
    The printed report of the models is in the job log (logs/).

Why it is built like this:
- A failed job keeps NOTHING. So an error in one participant is printed and written
  in progress.csv, and the job goes on with the next one.
- A job stops after about one hour. The loop stops by itself after TIME_BUDGET_S, so
  the job ends normally and keeps what is done. Set FIRST to continue in a later job.
- A session whose channel is not at 1 kHz (P036 day 1), or whose GSR is flat or nearly
  constant, is left out of the table (all signals) and written in removed_sessions.csv.
- The models run on the participants that are in the table (status ok). The excluded
  ones (no rows, error, WARNING) are printed with their status. If a participant was NOT STARTED (time budget),
  the models are not run: the table would be incomplete for a reason that is not a
  data problem. The features are kept; run the models later on your laptop:
  python d6_02_models.py --features <d6_features.csv>. An error in the models never
  removes the features.
- A participant whose features/P###.csv already exists is skipped. This helps for a
  local run that restarts; a new platform job starts with an empty out_dir.
  Such a participant has no covariance file: experiment B is then not run (a message says so).
- An error in the covariances of one participant never removes his features: his matrices
  stay NaN (a WARNING is printed) and his trials are dropped from experiment B only.

With ALL_PARTICIPANTS = True, every labelled participant of split_files/participants.csv
is processed (exploratory run, see the constant below); with False, only the discovery
participants. Participants
whose PREPROCESSED folder is not in data_dir are skipped, so the same file runs on a
laptop with a few participants and on the platform with all of them.

Local test, then the platform:

    habs run --data ./data --out ./out_test
"""

import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # our modules sit next to this file
from d6_01_features import FEATURES, build_table  # noqa: E402
from d6h_features import join as join_hrv, save_participant as save_hrv  # noqa: E402
from d6w_features import join as join_windows, save_participant  # noqa: E402
from splits import participant_table, participants  # noqa: E402
from trials import KEY, match_trials  # noqa: E402

JOB = "feature_table_breath"  # "test190_eeg310" (ridge + nl), "test190_lab", or "test190_ridge", "test190_nl" (part 6, see d6x_test190.py), "d6", "feature_table", "feature_table_confirmation", "feature_table_breath", "labram_embeddings", "labram_models", "d6_residual", "e1_models", "e2_models", "e3_models", "e3a_models", "e3b_models", "e23_models", "windows_models", "t_models" or "hrv_models" (see the top of this file)
# D6 only. True: exploratory run on ALL labelled participants of split_files/participants.csv
# (317), discovery and confirmation together; the choices are not frozen and the numbers must
# be reported as exploratory. False: the 80 discovery participants only.
# The confirmation lock of splits.participants() is not used by this switch.
ALL_PARTICIPANTS = False  # default from 25 Nov (agreed with Ilyass): discovery only
FIRST = 0  # index of the first participant (sorted by id)
LIMIT = None  # how many participants this job processes; None = all of the chosen group.
TIME_BUDGET_S = 45 * 60  # stop starting new participants after this many seconds
RUN_MODELS = True  # step 2; needs at least 5 participants with trials
# D6 only. True: experiment B too (62-channel covariance matrices, then their models). Adds the
# time to read 62 channels for every trial and about 0.5 GB while the job runs; needs pyriemann.
COVARIANCES = True
KEEP_COVARIANCES = False  # True: keep d6b_covariances.npy (about 0.5 GB) in out_dir after the models
RUN_AB_MODELS = False  # False: skip the models of experiments A and B (steps 2 and 3), to save time
RUN_C = True  # experiment C (step 4); needs COVARIANCES = True
N_CHANNELS = 62  # EEG channels of PREPROCESSED (the size of a covariance matrix)
N_EEG310 = 310  # JOB "e1_models": 62 channels x 5 bands per trial (d6e_features.py)
KEEP_EEG310 = False  # True: keep d6e_eeg310.npy (40 to 70 MB) in out_dir after E1 or E2; then `habs get` may refuse the output
KEEP_WINDOWS = False  # True: keep d6w_brain.npy (about 60 MB) in out_dir after JOB "windows_models"; then `habs get` may refuse the output
E2_JOB_LIMIT_S = 55 * 60  # JOB "e2_models": the platform stops a job after 1 hour; E2 stops itself before this (time since the start)
E3_JOB_LIMIT_S = 55 * 60  # JOBS "e3_models", "e3a_models" and "e3b_models": same limit; E3 stops after a finished fold and saves the finished folds
T_JOB_LIMIT_S = 55 * 60  # JOB "t_models": same limit; part 3 stops after a finished fold and saves the finished folds
# Part 6 (d6x_test190.py): fit on the discovery participants, predict the others once. These jobs read the discovery AND
# the other participants through participant_table(); splits.participants("confirmation") (locked) is not used.
# ALL_PARTICIPANTS is not changed by them.
TEST190_JOBS = ("test190_eeg310", "test190_lab", "test190_ridge", "test190_nl")  # eeg310 = ridge + nl in one job
TEST190_JOB_LIMIT_S = 55 * 60  # the platform stops a job after 1 hour; the stages of part 6 check the time left


def save_covariances(data_dir: Path, table: pd.DataFrame, trials: pd.DataFrame, path: Path) -> None:
    """Experiment B: save the covariance matrix of each trial of `table` (row i = row i of the table).

    An error here must not remove the features of the participant: the matrices stay NaN.
    """
    try:
        from d6b_01_covariances import build_covariances  # needs pyriemann (requirements.txt)

        covs = build_covariances(data_dir, table, trials)
    except Exception:
        traceback.print_exc()
        print(f"WARNING: no covariance matrix for this participant, {len(table)} trials stay NaN.", flush=True)
        covs = np.full((len(table), N_CHANNELS, N_CHANNELS), np.nan)
    np.save(path, covs)


def join_covariances(per_participant: Path, ids: list, tables: list, out_dir: Path):
    """Put the matrices of all participants in out_dir/d6b_covariances.npy, in the order of d6_features.csv.

    Returns the path of the file, or None if experiment B cannot be run (a message says why).
    The per-participant files are deleted once the joint file is written.
    """
    from d6b_01_covariances import index_path

    paths = [per_participant / f"{pid}_cov.npy" for pid in ids]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        print(f"Experiment B not run: {len(missing)} participant(s) without a covariance file "
              f"(for example {missing[:3]}).", flush=True)
        return None
    covs = np.empty((sum(len(t) for t in tables), N_CHANNELS, N_CHANNELS))
    start = 0
    for path, table in zip(paths, tables):
        part = np.load(path)
        if len(part) != len(table):
            print(f"Experiment B not run: {path.name} has {len(part)} matrices for {len(table)} trials.", flush=True)
            return None
        covs[start : start + len(part)] = part
        start += len(part)
    target = out_dir / "d6b_covariances.npy"
    np.save(target, covs)
    pd.concat([t[KEY] for t in tables], ignore_index=True).to_csv(index_path(target), index=False)
    for path in paths:
        path.unlink()
    done = int(np.isfinite(covs).all(axis=(1, 2)).sum())
    print(f"Covariance matrices: {done} of {len(covs)} trials have one ({target.name}).", flush=True)
    return target


def save_eeg310(data_dir: Path, table: pd.DataFrame, trials: pd.DataFrame, path: Path) -> None:
    """JOB "e1_models": the 310 z-scored EEG numbers of each trial of `table` (row i = row i of the table).

    An error here must not remove the features of the participant: the numbers stay NaN.
    """
    try:
        from d6e_features import build_features

        values = build_features(data_dir, table, trials)
    except Exception:
        traceback.print_exc()
        print(f"WARNING: no EEG band powers for this participant, {len(table)} trials stay NaN.", flush=True)
        values = np.full((len(table), N_EEG310), np.nan)
    np.save(path, values)


def join_eeg310(per_participant: Path, ids: list, tables: list, out_dir: Path):
    """Put the 310 numbers of all participants in out_dir/d6e_eeg310.npy, in the order of d6_features.csv.

    Returns the path of the file, or None if E1 cannot be run (a message says why).
    The per-participant files are deleted once the joint file is written.
    """
    from d6e_features import channel_names_read, column_names, columns_path, index_path

    paths = [per_participant / f"{pid}_eeg310.npy" for pid in ids]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        print(f"E1 not run: {len(missing)} participant(s) without a file of 310 numbers "
              f"(for example {missing[:3]}).", flush=True)
        return None
    values = np.empty((sum(len(t) for t in tables), N_EEG310))
    start = 0
    for path, table in zip(paths, tables):
        part = np.load(path)
        if part.shape != (len(table), N_EEG310):
            print(f"E1 not run: {path.name} has shape {part.shape} for {len(table)} trials "
                  f"(expected {(len(table), N_EEG310)}).", flush=True)
            return None
        values[start : start + len(part)] = part
        start += len(part)
    target = out_dir / "d6e_eeg310.npy"
    np.save(target, values)
    pd.concat([t[KEY] for t in tables], ignore_index=True).to_csv(index_path(target), index=False)
    channels = channel_names_read()
    if channels:
        pd.Series(column_names(channels), name="column").to_csv(columns_path(target), index=False)
    for path in paths:
        path.unlink()
    done = int(np.isfinite(values).any(axis=1).sum())
    print(f"EEG band powers: {done} of {len(values)} trials have the 310 numbers ({target.name}).", flush=True)
    return target


def process(data_dir: Path, out_dir: Path) -> None:
    """Write the feature tables of the chosen participants into out_dir."""
    if JOB in ("feature_table", "feature_table_confirmation"):
        from feature_table import run

        return run(Path(data_dir), Path(out_dir), "confirmation" if JOB.endswith("confirmation") else "discovery")
    if JOB == "feature_table_breath":
        from feature_table import patch_breath

        return patch_breath(Path(data_dir), Path(out_dir))
    if JOB == "labram_embeddings":
        from d6_labram_embeddings import run as run_embeddings

        return run_embeddings(Path(data_dir), Path(out_dir), FIRST, LIMIT, TIME_BUDGET_S)
    start = time.time()
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    covariances = COVARIANCES and JOB not in ("labram_models", "e1_models", "e2_models", "e3_models", "e3a_models", "e3b_models", "e23_models", "windows_models", "hrv_models", "test190_eeg310", "test190_ridge", "test190_nl")  # T8, E1, E2, E3, part 1, part 5 and two jobs of part 6 do not need experiment B
    eeg310 = JOB in ("e1_models", "e2_models", "e3_models", "e3a_models", "e3b_models", "e23_models", "test190_eeg310", "test190_ridge", "test190_nl")
    windows = JOB == "windows_models"
    hrv = JOB in ("hrv_models", "test190_eeg310", "test190_ridge")
    per_participant = out_dir / "features"
    per_participant.mkdir(parents=True, exist_ok=True)

    test190 = JOB in TEST190_JOBS  # part 6: discovery (training) and the other participants (test), not locked
    group = "labelled (all)" if (ALL_PARTICIPANTS or test190) else "discovery"
    ids = sorted(participant_table().index) if (ALL_PARTICIPANTS or test190) else participants("discovery")
    present = [p for p in ids if (data_dir / "PREPROCESSED" / p).is_dir()]
    chosen = present[FIRST : None if LIMIT is None else FIRST + LIMIT]
    if not chosen:
        raise ValueError(f"No {group} participant in {data_dir / 'PREPROCESSED'} (FIRST={FIRST}).")
    if ALL_PARTICIPANTS:
        print("EXPLORATORY RUN: all labelled participants, choices not frozen.", flush=True)
    if test190:
        print("TEST RUN (part 6): the models are fitted on the discovery participants only and predict the others once. "
              "EXPLORATORY.", flush=True)
    print(f"{len(present)} {group} participants found, {len(chosen)} chosen "
          f"(FIRST={FIRST}, LIMIT={LIMIT}).", flush=True)

    trials = match_trials(data_dir)  # reads every metadata file once
    print(f"labels and metadata read in {time.time() - start:.0f} s", flush=True)

    progress = []
    skipped = []  # sessions left out, with the reason
    for number, participant in enumerate(chosen, start=1):
        target = per_participant / f"{participant}.csv"
        row = {"participant_id": participant, "status": "", "rows": 0, "seconds": 0.0}
        began = time.time()
        if target.is_file():
            row["status"] = "already done"
            row["rows"] = len(pd.read_csv(target))
        elif time.time() - start > TIME_BUDGET_S:
            row["status"] = "not started (time budget)"
        else:
            try:
                table = build_table(data_dir, [participant], trials=trials, skipped=skipped)
                if covariances and len(table):
                    save_covariances(data_dir, table, trials, per_participant / f"{participant}_cov.npy")
                if eeg310 and len(table):
                    save_eeg310(data_dir, table, trials, per_participant / f"{participant}_eeg310.npy")
                if windows and len(table):
                    save_participant(data_dir, table, trials, per_participant / f"{participant}_win.npz")
                if hrv and len(table):
                    save_hrv(data_dir, table, trials, per_participant / f"{participant}_hrv.npy")
                table.to_csv(target, index=False)
                row["rows"] = len(table)
                if not len(table):
                    row["status"] = "no rows (no recording, or sessions removed)"
                elif not table[FEATURES].notna().any().any():
                    row["status"] = "WARNING: no feature computed (BDF files missing?)"
                else:
                    row["status"] = "ok"
            except Exception as error:  # keep the job alive: a failed job keeps nothing
                traceback.print_exc()
                row["status"] = f"error: {type(error).__name__}: {error}"
        row["seconds"] = round(time.time() - began, 1)
        progress.append(row)
        print(f"[{number}/{len(chosen)}] {participant}: {row['status']}, {row['rows']} rows, "
              f"{row['seconds']} s (job time {time.time() - start:.0f} s)", flush=True)

    pd.DataFrame(progress).to_csv(out_dir / "progress.csv", index=False)
    removed = pd.DataFrame(skipped, columns=["participant_id", "day", "file", "trials", "reason"])
    removed.to_csv(out_dir / "removed_sessions.csv", index=False)
    if len(removed):
        print(f"\n{len(removed)} session(s) left out ({int(removed['trials'].sum())} trials):", flush=True)
        print(removed[["participant_id", "day", "trials", "reason"]].to_string(index=False), flush=True)
    # Only participants with at least one computed feature enter d6_features.csv (and the models).
    # A WARNING participant (BDF files missing) has rows full of NaN: it is left out.
    usable = {r["participant_id"] for r in progress if r["status"] in ("ok", "already done")}
    usable_ids = sorted(usable)
    loaded = [(pid, pd.read_csv(per_participant / f"{pid}.csv")) for pid in usable_ids]
    with_rows = [(pid, t) for pid, t in loaded if len(t)]
    tables = [t for _, t in with_rows]
    if tables:
        pd.concat(tables, ignore_index=True).to_csv(out_dir / "d6_features.csv", index=False)
    covariances_file = None
    if covariances and tables:
        try:
            covariances_file = join_covariances(per_participant, [pid for pid, _ in with_rows], tables, out_dir)
        except Exception:  # the features are already saved: never lose them to a covariance error
            traceback.print_exc()
            print("The covariance matrices could not be joined. Experiment B is not run. The features are kept.",
                  flush=True)
    eeg310_file = None
    if eeg310 and tables:
        try:
            eeg310_file = join_eeg310(per_participant, [pid for pid, _ in with_rows], tables, out_dir)
        except Exception:  # the features are already saved: never lose them to an error here
            traceback.print_exc()
            print("The 310 numbers could not be joined. E1 is not run. The features are kept.", flush=True)
    windows_file = None
    if windows and tables:
        try:
            windows_file = join_windows(per_participant, [pid for pid, _ in with_rows], tables, out_dir)
        except Exception:  # the features are already saved: never lose them to an error here
            traceback.print_exc()
            print("The window numbers could not be joined. Part 1 is not run. The features are kept.", flush=True)
    hrv_file = None
    if hrv and tables:
        try:
            hrv_file = join_hrv(per_participant, [pid for pid, _ in with_rows], tables, out_dir)
        except Exception:  # the features are already saved: never lose them to an error here
            traceback.print_exc()
            print("The HRV numbers could not be joined. Part 5 is not run. The features are kept.", flush=True)
    finished = [r["status"] in ("ok", "already done") or r["status"].startswith("no rows") for r in progress]
    done = sum(finished)
    problems = [r["participant_id"] for r in progress if r["status"].startswith(("error", "WARNING"))]
    if problems:
        print(f"Check these participants (see progress.csv): {problems}", flush=True)
    print(f"\n{done}/{len(chosen)} participants done, {sum(len(t) for t in tables)} trials in "
          f"d6_features.csv, {time.time() - start:.0f} s in total.", flush=True)

    if not RUN_MODELS:
        return
    not_started = [r["participant_id"] for r in progress if r["status"].startswith("not started")]
    if not tables or not_started:
        print(f"Models not run: no trials, or participants not started (time budget): {not_started}.", flush=True)
        return
    excluded = [(r["participant_id"], r["status"]) for r in progress if r["participant_id"] not in usable]
    if excluded:
        print(f"\nModels run WITHOUT {len(excluded)} participant(s):", flush=True)
        for participant, status in excluded:
            print(f"  {participant}: {status}", flush=True)
    if test190:
        from d6x_test190 import run_in_job as run_test190

        return run_test190(JOB, data_dir, out_dir, {"eeg310": eeg310_file, "hrv": hrv_file, "covariances": covariances_file},
                           TEST190_JOB_LIMIT_S - (time.time() - start))
    if JOB == "labram_models":
        from d6l_models import run_in_job

        return run_in_job(data_dir, out_dir, TIME_BUDGET_S - (time.time() - start))
    if JOB == "d6_residual":
        from d6r_models import run_in_job as run_residual

        return run_residual(data_dir, out_dir, covariances_file, TIME_BUDGET_S - (time.time() - start))
    if JOB == "e1_models":
        from d6e1_models import run_in_job as run_e1

        return run_e1(out_dir, eeg310_file, KEEP_EEG310)
    if JOB == "e2_models":
        from d6e2_models import run_in_job as run_e2  # needs torch (in the image, not in requirements.txt)

        return run_e2(out_dir, eeg310_file, KEEP_EEG310, E2_JOB_LIMIT_S - (time.time() - start))
    if JOB == "e23_models":
        from d6e2_models import run_in_job as run_e2  # needs torch (in the image, not in requirements.txt)
        from d6e3_models import run_in_job as run_e3  # needs xgboost (requirements.txt) and a GPU

        run_e2(out_dir, eeg310_file, True, E2_JOB_LIMIT_S - (time.time() - start))  # True: keep the 310 numbers for E3
        return run_e3("e3", out_dir, eeg310_file, KEEP_EEG310, E3_JOB_LIMIT_S - (time.time() - start))
    if JOB == "windows_models":
        from d6w_models import run_in_job as run_windows

        return run_windows(out_dir, windows_file, KEEP_WINDOWS)
    if JOB == "hrv_models":
        from d6h_models import run_in_job as run_hrv

        return run_hrv(out_dir, hrv_file)
    if JOB == "t_models":
        from d6t_models import run_in_job as run_t

        return run_t(data_dir, out_dir, covariances_file, T_JOB_LIMIT_S - (time.time() - start))
    if JOB in ("e3_models", "e3a_models", "e3b_models"):
        from d6e3_models import run_in_job as run_e3  # needs xgboost (requirements.txt) and a GPU

        return run_e3(JOB.split("_")[0], out_dir, eeg310_file, KEEP_EEG310, E3_JOB_LIMIT_S - (time.time() - start))
    if RUN_AB_MODELS:
        try:
            from d6_02_models import run as run_models  # needs scikit-learn (requirements.txt)

            print("\n=== Models ===", flush=True)
            run_models(out_dir / "d6_features.csv", out_dir)
        except Exception:  # the features are already saved: never lose them to a model error
            traceback.print_exc()
            print("The models failed. The features are kept.", flush=True)

    if covariances_file is None:
        return
    all_ok = True
    steps = []
    if RUN_AB_MODELS:
        steps.append(("Experiment B models", "d6b_02_models"))  # after experiment A
    if RUN_C:
        steps.append(("Experiment C models", "d6c_models"))
    for title, module in steps:
        try:
            run_step = __import__(module).run  # needs pyriemann (requirements.txt)
            print(f"\n=== {title} ===", flush=True)
            run_step(out_dir / "d6_features.csv", covariances_file, out_dir)
        except (Exception, SystemExit):  # SystemExit: the script stops itself if the files do not go together
            traceback.print_exc()
            print(f"The {title.lower()} failed. The features and the covariance matrices are kept.", flush=True)
            all_ok = False
    if all_ok and not KEEP_COVARIANCES:  # about 0.5 GB: the job recomputes it, and a big out_dir is a risk
        covariances_file.unlink()
        print(f"{covariances_file.name} deleted (KEEP_COVARIANCES = False).", flush=True)
