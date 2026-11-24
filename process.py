"""The only file the platform calls. JOB picks what it runs:

- "d6": the D6 feature table, then the models (below).
- "labram_embeddings": one frozen-LaBraM embedding per labelled trial (d6_labram_embeddings.run;
  task T7). Nothing below applies to it. FIRST, LIMIT and TIME_BUDGET_S are used.
- "labram_models": task T8 in one job: the D6 feature table (no covariances, no d6c models), then the
  LaBraM embeddings, then d6l_models.run (ridge on the embeddings). See d6l_models.run_in_job.
- "d6_residual": task T6 in one job: the D6 feature table and the covariance matrices, then the LaBraM
  embeddings, then d6r_models.run (ridge on arousal_z - video_mean, and Holm for 3 tests). See
  d6r_models.run_in_job. The big files are removed at the end so that `habs get` can work.
- "feature_table": the shared feature table of TODO section 5 (feature_table.run;
  columns in reports/feature_table_dictionary.md). Nothing below applies to it.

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
from splits import participant_table, participants  # noqa: E402
from trials import KEY, match_trials  # noqa: E402

JOB = "d6_residual"  # "d6", "feature_table", "labram_embeddings", "labram_models" or "d6_residual" (see the top of this file)
# D6 only. True: exploratory run on ALL labelled participants of split_files/participants.csv
# (317), discovery and confirmation together; the choices are not frozen and the numbers must
# be reported as exploratory. False: the 80 discovery participants only.
# The confirmation lock of splits.participants() is not used by this switch.
ALL_PARTICIPANTS = True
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


def process(data_dir: Path, out_dir: Path) -> None:
    """Write the feature tables of the chosen participants into out_dir."""
    if JOB == "feature_table":
        from feature_table import run

        return run(Path(data_dir), Path(out_dir))
    if JOB == "labram_embeddings":
        from d6_labram_embeddings import run as run_embeddings

        return run_embeddings(Path(data_dir), Path(out_dir), FIRST, LIMIT, TIME_BUDGET_S)
    start = time.time()
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    covariances = COVARIANCES and JOB != "labram_models"  # T8 does not need experiment B
    per_participant = out_dir / "features"
    per_participant.mkdir(parents=True, exist_ok=True)

    group = "labelled (all)" if ALL_PARTICIPANTS else "discovery"
    ids = sorted(participant_table().index) if ALL_PARTICIPANTS else participants("discovery")
    present = [p for p in ids if (data_dir / "PREPROCESSED" / p).is_dir()]
    chosen = present[FIRST : None if LIMIT is None else FIRST + LIMIT]
    if not chosen:
        raise ValueError(f"No {group} participant in {data_dir / 'PREPROCESSED'} (FIRST={FIRST}).")
    if ALL_PARTICIPANTS:
        print("EXPLORATORY RUN: all labelled participants, choices not frozen.", flush=True)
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
    if JOB == "labram_models":
        from d6l_models import run_in_job

        return run_in_job(data_dir, out_dir, TIME_BUDGET_S - (time.time() - start))
    if JOB == "d6_residual":
        from d6r_models import run_in_job as run_residual

        return run_residual(data_dir, out_dir, covariances_file, TIME_BUDGET_S - (time.time() - start))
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
