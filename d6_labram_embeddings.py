"""D6 task T7: LaBraM embeddings of every labelled trial (frozen pretrained model, no fine-tuning).

One embedding of 200 numbers per trial. Later (task T8) a ridge is fitted on these numbers, with the same
folds and trials as experiment C. No rating and no label is read here.

Settings, fixed BEFORE any result (same as d6_labram_probe.py, which describes the reasons):
- Window 0-10 s after the video onset, 1 kHz -> 200 Hz (epochs.downsample), no new filter.
- The data are divided by 100 (unit of 100 uV, the convention of LaBraM follow-up papers).
- Channels: our 62 names are matched to the 128 channels of the model without regard to case.
- Model: braindecode/labram-pretrained, eval mode, no gradient.
- Embedding = mean over ALL the tokens returned by the model with return_all_tokens=True (621 tokens of
  200 numbers: 62 channels x 10 patches, plus one more token). This is the plan of 23 Nov ("mean of the
  tokens"). It is not chosen from any result. Which token is the extra one is not checked.

It writes into out_dir (a failed job keeps NOTHING, so every error is caught and written in the report):

    embeddings/P###.npy          float32 (n trials, 200) of one participant, written as soon as he is done
    embeddings/P###_trials.csv   the trial keys (participant_id, start_marker, video) of these rows
    labram_embeddings.npy        all finished participants together (float32; about 14 MB for 17 000 trials)
    labram_trials.csv            the keys of its rows
    skipped_sessions.csv         sessions left out (a channel not at 1 kHz)
    progress.csv                 one row per participant: ok, no trials, error, or not started
    labram_embeddings_report.txt versions, network, device, channels, amplitude, timing

Why it is built like this (same ideas as process.py):
- An error in one participant is written in progress.csv and the job goes on.
- The loop stops starting new participants after time_budget_s, so the job ends normally and keeps what is
  done. Use `first` to continue in a later job.
- If the model cannot be loaded, nothing else can run: the report says why and the job ends normally.

Run on a computer (the participants whose PREPROCESSED folder is in --data-dir):

    python d6_labram_embeddings.py --data-dir data --out-dir out_labram

On the platform: process.py calls run(data_dir, out_dir, ...) when JOB = "labram_embeddings".
"""

import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from d6_labram_probe import (SFREQ_MODEL, UNIT_DIVISOR, WINDOW_S, Log, check_network, load_model, match_channels,
                             prepare_torchaudio, to_embedding)

EMBEDDING_OPTIONS = {"return_all_tokens": True}
KEY = ["participant_id", "start_marker", "video"]  # same as trials.KEY
REPORT_NAME = "labram_embeddings_report.txt"
LOCAL_WEIGHTS = Path(__file__).resolve().parent / "labram_weights"  # optional copy of the model, if the job has no internet


def choose_participants(trials, present, first=0, limit=None):
    """Sorted ids of the participants with trials in a file, whose folder is in data_dir, from `first`, at most `limit`."""
    usable = trials[trials["has_recording"] & trials["in_file"]]
    ids = sorted(set(usable["participant_id"]) & set(present))
    return ids[first: None if limit is None else first + limit]


def join_embeddings(directory):
    """All embeddings/P###.npy with their keys, in the order of the participant ids. Returns (array, keys)."""
    directory = Path(directory)
    arrays, keys = [], []
    for path in sorted(directory.glob("P*.npy")):
        table = pd.read_csv(path.with_name(path.stem + "_trials.csv"))
        array = np.load(path)
        if len(array) != len(table):
            raise ValueError(f"{path.name}: {len(array)} embeddings but {len(table)} trial keys.")
        arrays.append(array)
        keys.append(table)
    if not arrays:
        return np.empty((0, 0), dtype=np.float32), pd.DataFrame(columns=KEY)
    return np.concatenate(arrays).astype(np.float32), pd.concat(keys, ignore_index=True)


def read_participant_windows(data_dir, rows, skipped, log):
    """EEG windows at 200 Hz of the trials in `rows` (columns file, onset_s, KEY), session by session.

    A session where a channel is not at 1 kHz is left out and written in `skipped` (as in d6b_01_covariances.py).
    A window with NaN is dropped. Returns (windows (n, 62, 2000), names, kept rows, number of NaN windows).
    """
    from epochs import cut, downsample, eeg_channels

    windows, kept, names_first, n_nan = [], [], None, 0
    for file, group in rows.groupby("file"):
        path = Path(data_dir) / file
        names = eeg_channels(path)
        if names_first is None:
            names_first = names
        elif names != names_first:
            raise ValueError(f"{file}: the EEG channels differ from the first session of this participant.")
        session_windows, session_kept, session_nan = [], [], 0
        try:
            for index, row in group.iterrows():
                eeg = downsample(cut(path, names, row["onset_s"], row["onset_s"] + WINDOW_S), SFREQ_MODEL)
                if np.isnan(eeg).any():
                    session_nan += 1
                else:
                    session_windows.append(eeg.astype(np.float32))
                    session_kept.append(index)
        except ValueError as error:
            if "Hz channel" not in str(error):  # only the sampling-rate refusal of epochs.cut is skipped
                raise
            skipped.append({"file": file, "reason": str(error)[:150]})
            log(f"  SKIPPED (channel not at 1 kHz): {file}")
            continue  # the whole session is left out: nothing of it is kept
        windows += session_windows
        kept += session_kept
        n_nan += session_nan
    if not windows:
        return np.empty((0, 0, 0), dtype=np.float32), names_first, rows.iloc[0:0], n_nan
    return np.stack(windows), names_first, rows.loc[kept], n_nan


def embed(model, windows, index, ch_names, device, batch_size):
    """float32 array (n, dim): the embedding of each window."""
    import torch

    x = torch.from_numpy(windows[:, index, :] / UNIT_DIVISOR)
    out = []
    for start in range(0, len(x), batch_size):
        with torch.inference_mode():
            batch = x[start:start + batch_size].to(device)
            out.append(to_embedding(model(batch, ch_names=ch_names, **EMBEDDING_OPTIONS)).float().cpu().numpy())
    return np.concatenate(out)


def build_model(device, log):
    """The pretrained model: from huggingface.co, or from LOCAL_WEIGHTS if the folder exists and the network fails."""
    reachable = check_network(log)
    if reachable or not LOCAL_WEIGHTS.is_dir():
        return load_model(device)
    from braindecode.models import Labram

    log(f"Loading the model from the local folder {LOCAL_WEIGHTS}.")
    return Labram.from_pretrained(str(LOCAL_WEIGHTS)).eval().to(device)


def process_all(data_dir, out_dir, first, limit, time_budget_s, log):
    began = time.time()
    out_dir = Path(out_dir)
    (out_dir / "embeddings").mkdir(parents=True, exist_ok=True)
    prepare_torchaudio(log)
    import torch

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 32 if device == "cuda" else 8
    name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    log(f"torch {torch.__version__}, device {device} ({name}), {torch.get_num_threads()} CPU threads, batch size {batch_size}")
    try:
        import braindecode

        log(f"braindecode {braindecode.__version__}")
    except Exception as error:
        log(f"braindecode import failed: {type(error).__name__}: {str(error)[:200]}")

    t = time.time()
    model = build_model(device, log)
    log(f"Model loaded in {time.time() - t:.1f} s: n_chans={model.n_chans}, n_times={model.n_times}")
    model_names = [c["ch_name"] for c in model.chs_info]

    from trials import match_trials

    trials = match_trials(data_dir)
    present = [p.name for p in (Path(data_dir) / "PREPROCESSED").iterdir() if p.is_dir()]
    chosen = choose_participants(trials, present, first, limit)
    if not chosen:
        raise ValueError(f"No participant with trials in {Path(data_dir) / 'PREPROCESSED'} (first={first}).")
    log(f"{len(chosen)} participants chosen (first={first}, limit={limit}); labels and metadata read in {time.time() - began:.0f} s")

    progress, skipped, spreads = [], [], []
    names_ref, index, ch_names = None, None, None
    read_s = model_s = 0.0
    n_total = 0
    for number, pid in enumerate(chosen, start=1):
        row = {"participant_id": pid, "status": "", "trials": 0, "embedded": 0, "nan_windows": 0, "seconds": 0.0}
        if time.time() - began > time_budget_s:
            row["status"] = "NOT STARTED (time budget)"
            progress.append(row)
            continue
        t0 = time.time()
        try:
            rows = trials[(trials["participant_id"] == pid) & trials["has_recording"] & trials["in_file"]]
            row["trials"] = len(rows)
            windows, names, kept, n_nan = read_participant_windows(data_dir, rows, skipped, log)
            row["nan_windows"] = n_nan
            read_s += time.time() - t0
            if len(windows) == 0:
                row["status"] = "no trials"
            else:
                if names_ref is None:
                    names_ref = names
                    pairs, dropped = match_channels(names, model_names)
                    index, ch_names = [i for i, _ in pairs], [n for _, n in pairs]
                    log(f"Channels: {len(pairs)} kept of {len(names)}. Dropped: {dropped if dropped else 'none'}")
                elif names != names_ref:
                    raise ValueError("the EEG channels differ from the first participant.")
                spreads.append(float(np.median(windows.std(axis=-1))))
                t1 = time.time()
                result = embed(model, windows, index, ch_names, device, batch_size)
                model_s += time.time() - t1
                if np.isnan(result).any():
                    raise ValueError("NaN in the embeddings")
                np.save(out_dir / "embeddings" / f"{pid}.npy", result.astype(np.float32))
                kept[KEY].to_csv(out_dir / "embeddings" / f"{pid}_trials.csv", index=False)
                row.update(status="ok", embedded=len(result))
                n_total += len(result)
        except Exception as error:
            traceback.print_exc()
            row["status"] = f"ERROR: {type(error).__name__}: {str(error)[:120]}"
        row["seconds"] = round(time.time() - t0, 1)
        progress.append(row)
        log(f"{number}/{len(chosen)} {pid}: {row['status']}, {row['embedded']} of {row['trials']} trials, {row['seconds']} s "
            f"(job time {time.time() - began:.0f} s)")

    pd.DataFrame(progress).to_csv(out_dir / "progress.csv", index=False)
    pd.DataFrame(skipped, columns=["file", "reason"]).to_csv(out_dir / "skipped_sessions.csv", index=False)
    array, keys = join_embeddings(out_dir / "embeddings")
    np.save(out_dir / "labram_embeddings.npy", array)
    keys.to_csv(out_dir / "labram_trials.csv", index=False)

    status = pd.DataFrame(progress)["status"]
    log(f"\nDone: {int((status == 'ok').sum())} participants ok, {int(status.str.startswith('ERROR').sum())} errors, "
        f"{int(status.str.startswith('NOT STARTED').sum())} not started, {n_total} trials embedded.")
    if spreads:
        log(f"Median std of a channel (uV if the data are in uV): min {min(spreads):.1f}, median {np.median(spreads):.1f}, max {max(spreads):.1f}")
        if not 1 <= np.median(spreads) <= 500:
            log("WARNING: this is not the usual size of EEG in uV. Check the unit.")
    if n_total:
        log(f"Time: reading {read_s:.0f} s ({read_s / n_total:.3f} s per trial), model {model_s:.0f} s ({model_s / n_total:.4f} s per trial), "
            f"job {time.time() - began:.0f} s")
    if device == "cuda":
        log(f"GPU memory peak: {torch.cuda.max_memory_allocated() / 1024 ** 3:.2f} GB")
    log(f"Embeddings: shape {array.shape}, saved in {out_dir / 'labram_embeddings.npy'}")
    if len(status) and (status.str.startswith("ERROR")).any():
        log("Some participants failed: see progress.csv.")


def run(data_dir, out_dir, first=0, limit=None, time_budget_s=45 * 60):
    """Never raises: the report is always written (a failed job keeps nothing)."""
    log = Log()
    out_dir = Path(out_dir)
    try:
        log(f"python {sys.version.split()[0]}")
        process_all(Path(data_dir), out_dir, first, limit, time_budget_s, log)
    except Exception:
        log("\nTHE EMBEDDING JOB FAILED:")
        log(traceback.format_exc())
    finally:
        log.write(out_dir / REPORT_NAME)
        print(f"Report written: {out_dir / REPORT_NAME}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    from labels import DATA_DIR

    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=Path("out_labram"))
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--time-budget-min", type=float, default=45)
    args = parser.parse_args()
    run(args.data_dir, args.out_dir, args.first, args.limit, args.time_budget_min * 60)


if __name__ == "__main__":
    main()
