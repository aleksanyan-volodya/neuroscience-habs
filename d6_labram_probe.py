"""D6 task T5: LaBraM probe. Can the frozen pretrained LaBraM embed our EEG trials, how fast, how much memory?

This is a TEST of 100 trials, not an analysis. It uses no rating and no label. It answers these questions:
1. Can the computer reach huggingface.co, and does the model load?
2. Do the 62 channel names match the 128 channels of the pretrained model? Which ones are dropped?
3. Does the model accept our 10 s window (2000 samples = 10 patches), and what does it return?
4. How long does one trial take? Extrapolated time for all trials, and peak memory.

Two ways to run it:
- On a computer (CLI):  python d6_labram_probe.py --n-trials 100
- On the platform: process.py calls run_on_platform(data_dir, out_dir) when JOB = "labram_probe".
  A failed job keeps NOTHING, so every error is caught and written in out_dir/labram_probe_report.txt.

Input to the model (decided from the LaBraM sources, see the notes below):
- Window: 0 to 10 s after the video onset, same window as experiments A and B (epochs.cut).
- 1 kHz -> 200 Hz with epochs.downsample (mean over blocks of 5 samples). PREPROCESSED is already
  band-passed 0.5-48 Hz, so there is no aliasing. We do NOT filter again: the pretraining used 0.1-75 Hz
  and a 50 Hz notch, our data have 0.5-48 Hz. This difference is a limit to write in the report.
- Unit: the data are divided by 100 (the LaBraM convention is "0.1 mV" = 100 uV). The README of LaBraM
  says "uV"; the "0.1 mV" convention comes from papers that follow LaBraM, not from the official code
  that I could read. The script prints the amplitude of the data to check that they are in uV.
  The scale is NOT chosen from the results.
- Channels: names are compared with the 128 channels of the model without regard to case. A channel with
  no match is dropped and listed.
- The model is frozen (eval mode, no gradient). One embedding per trial = mean over the tokens.
  WHICH output of the model to use (all tokens, features) is NOT decided: the script tries the
  options in order and prints the shape of each.
- braindecode imports torchaudio when a model loads, and Labram does not use it. If torchaudio cannot be
  imported (its version does not match torch), a stub is used and the report says so.
"""

import argparse
import resource
import sys
import time
import traceback
import types
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_ID = "braindecode/labram-pretrained"
CONFIG_URL = f"https://huggingface.co/{MODEL_ID}/resolve/main/config.json"
SFREQ_MODEL = 200  # Hz, the sampling rate of the pretraining
WINDOW_S = 10.0
UNIT_DIVISOR = 100.0  # uV -> units of 100 uV (0.1 mV)
N_ALL_TRIALS = 17114  # trials of the D6 models (d6c_predictions.csv)
JOB_LIMIT_MIN = 50  # plan of 23 Nov: LaBraM is dropped if one job would take more than this
OUTPUT_OPTIONS = [{"return_all_tokens": True}, {"return_features": True}, {}]
REPORT_NAME = "labram_probe_report.txt"


class Log:
    """Print each line and keep it, to write the report file at the end."""

    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        print(text, flush=True)
        self.lines.append(str(text))

    def write(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def match_channels(our_names, model_names):
    """Channels of ours that exist in the model, without regard to case.

    Returns (kept, dropped): kept is a list of (index in our_names, name in the model);
    dropped is the list of our names with no match. Two of our names that map to the same
    model channel keep only the first one.
    """
    by_upper = {name.upper(): name for name in model_names}
    kept, dropped, used = [], [], set()
    for index, name in enumerate(our_names):
        model_name = by_upper.get(name.upper())
        if model_name is None or model_name in used:
            dropped.append(name)
        else:
            kept.append((index, model_name))
            used.add(model_name)
    return kept, dropped


def install_torchaudio_stub():
    """Replace a torchaudio that cannot be imported by an empty module with a Resample that refuses to run."""
    for name in [k for k in sys.modules if k == "torchaudio" or k.startswith("torchaudio.")]:
        del sys.modules[name]  # a half-imported torchaudio

    class Resample:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("torchaudio stub: Resample is not available")

    stub = types.ModuleType("torchaudio")
    transforms = types.ModuleType("torchaudio.transforms")
    transforms.Resample = Resample
    stub.transforms = transforms
    sys.modules["torchaudio"] = stub
    sys.modules["torchaudio.transforms"] = transforms


def prepare_torchaudio(log):
    try:
        import torchaudio

        log(f"torchaudio {torchaudio.__version__} imports.")
    except Exception as error:
        log(f"torchaudio cannot be imported ({type(error).__name__}: {str(error)[:150]}). Using a stub: Labram does not use it.")
        install_torchaudio_stub()


def check_network(log):
    """Can this computer reach huggingface.co? Reads the 5 kB config file of the model."""
    began = time.perf_counter()
    try:
        with urllib.request.urlopen(CONFIG_URL, timeout=20) as answer:
            size = len(answer.read())
        log(f"huggingface.co: reachable (HTTP {answer.status}, {size} bytes in {time.perf_counter() - began:.1f} s).")
        return True
    except Exception as error:
        log(f"huggingface.co: NOT reachable ({type(error).__name__}: {str(error)[:200]}).")
        return False


def pick_trials(data_dir, n_trials, seed):
    """n_trials random trials whose BDF file is in data_dir. No rating is read."""
    from trials import match_trials

    trials = match_trials(data_dir)
    ok = trials[trials["has_recording"] & trials["in_file"]].copy()
    present = {f: (Path(data_dir) / f).is_file() for f in ok["file"].unique()}
    ok = ok[ok["file"].map(present)]
    if len(ok) < n_trials:
        raise ValueError(f"Only {len(ok)} trials with a file, {n_trials} asked.")
    chosen = ok.sample(n=n_trials, random_state=seed)
    return chosen.sort_values(["file", "onset_s"]).reset_index(drop=True)


def read_windows(data_dir, chosen):
    """EEG windows at 200 Hz, array (n, n_channels, 2000), and the channel names. A window with NaN is dropped."""
    from epochs import cut, downsample, eeg_channels

    windows, rows, names_first = [], [], None
    for file, group in chosen.groupby("file"):
        path = Path(data_dir) / file
        names = eeg_channels(path)
        if names_first is None:
            names_first = names
        elif names != names_first:
            raise ValueError(f"{file}: the EEG channels differ from the first file read.")
        for index, row in group.iterrows():
            raw = cut(path, names, row["onset_s"], row["onset_s"] + WINDOW_S)
            eeg = downsample(raw, SFREQ_MODEL)
            if not np.isnan(eeg).any():
                windows.append(eeg.astype(np.float32))
                rows.append(index)
    return np.stack(windows), names_first, chosen.loc[rows].reset_index(drop=True)


def describe(out):
    if isinstance(out, dict):
        return "dict " + ", ".join(f"{k}: {tuple(v.shape) if hasattr(v, 'shape') else type(v).__name__}" for k, v in out.items())
    return f"tensor {tuple(out.shape)}" if hasattr(out, "shape") else type(out).__name__


def to_embedding(out):
    """(batch, dim) from the output of the model: mean over the tokens if there are several."""
    if isinstance(out, dict):
        out = next((v for v in out.values() if hasattr(v, "ndim") and v.ndim in (2, 3)), None)
        if out is None:
            raise ValueError("no 2D or 3D tensor in the output")
    if out.ndim == 3:
        return out.mean(dim=1)
    if out.ndim == 2:
        return out
    raise ValueError(f"unexpected output shape {tuple(out.shape)}")


def load_model(device, **overrides):
    from braindecode.models import Labram

    return Labram.from_pretrained(MODEL_ID, **overrides).eval().to(device)


def first_working_call(model, x, ch_names, log):
    """Try the output options in order; log the shape of each. Returns (options, embedding) or (None, None)."""
    import torch

    for options in OUTPUT_OPTIONS:
        try:
            with torch.inference_mode():
                out = model(x, ch_names=ch_names, **options)
            log(f"  option {options or 'default'}: {describe(out)}")
            return options, to_embedding(out)
        except Exception as error:  # a probe: show the reason and try the next option
            log(f"  option {options or 'default'}: FAILED, {type(error).__name__}: {str(error)[:300]}")
    return None, None


def run_probe(data_dir, out_dir, n_trials=100, batch_size=None, seed=0, log=None):
    """The whole probe. Writes the lines in `log` and the small output files in out_dir."""
    log = log or Log()
    prepare_torchaudio(log)
    import torch

    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = batch_size or (32 if device == "cuda" else 8)
    name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    log(f"torch {torch.__version__}, device {device} ({name}), {torch.get_num_threads()} CPU threads, batch size {batch_size}")
    check_network(log)

    began = time.perf_counter()
    chosen = pick_trials(data_dir, n_trials, seed)
    windows, names, chosen = read_windows(data_dir, chosen)
    read_s = time.perf_counter() - began
    log(f"\n{len(windows)} windows read in {read_s:.1f} s ({read_s / len(windows):.2f} s per trial); "
        f"shape {windows.shape}; {chosen['participant_id'].nunique()} participants")

    spread = float(np.median(windows.std(axis=-1)))
    log(f"Median std of a channel in the window: {spread:.1f} (uV if the data are in uV; EEG is usually 5-100 uV)")
    if not 1 <= spread <= 500:
        log("WARNING: this is not the usual size of EEG in uV. Check the unit before going on.")

    t = time.perf_counter()
    model = load_model(device)
    log(f"\nModel loaded in {time.perf_counter() - t:.1f} s: n_chans={model.n_chans}, n_times={model.n_times}")
    model_names = [c["ch_name"] for c in model.chs_info]
    kept, dropped = match_channels(names, model_names)
    log(f"Channels: {len(kept)} kept of {len(names)}. Dropped: {dropped if dropped else 'none'}")
    index = [i for i, _ in kept]
    ch_names = [n for _, n in kept]
    x_all = torch.from_numpy(windows[:, index, :] / UNIT_DIVISOR).to(device)

    log("\nOne batch of 2 trials, window of 2000 samples with the model as saved:")
    options, test = first_working_call(model, x_all[:2], ch_names, log)
    if options is None:
        log("The model as saved (n_times=3000) refuses 2000 samples. Trying n_times=2000:")
        try:
            model = load_model(device, n_times=2000, sfreq=SFREQ_MODEL)
            options, test = first_working_call(model, x_all[:2], ch_names, log)
        except Exception as error:
            log(f"  FAILED: {type(error).__name__}: {str(error)[:300]}")
    if options is None:
        log("\nNO-GO for now: no way found to run the model on our window.")
        return log
    log(f"Embedding per trial: dimension {test.shape[1]}")

    log(f"\nTiming (batch size {batch_size}, first batch not counted):")
    embeddings, times = [], []
    for start in range(0, len(x_all), batch_size):
        batch = x_all[start:start + batch_size]
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.inference_mode():
            result = to_embedding(model(batch, ch_names=ch_names, **options))
        if device == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t, len(batch)))
        embeddings.append(result.float().cpu().numpy())
    embeddings = np.concatenate(embeddings)
    counted = times[1:] if len(times) > 1 else times
    per_trial = sum(s for s, _ in counted) / sum(n for _, n in counted)
    model_min = per_trial * N_ALL_TRIALS / 60
    read_min = read_s / len(windows) * N_ALL_TRIALS / 60
    log(f"  {per_trial:.4f} s per trial for the model alone; plus {read_s / len(windows):.3f} s per trial to read the file")
    log(f"  Extrapolation to {N_ALL_TRIALS} trials on THIS computer: model {model_min:.1f} min, reading {read_min:.1f} min "
        f"(total {model_min + read_min:.0f} min)")
    log(f"  Peak memory of the process: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2:.1f} GB"
        + (f"; GPU {torch.cuda.max_memory_allocated() / 1024 ** 3:.2f} GB" if device == "cuda" else ""))
    log(f"  Embeddings: shape {embeddings.shape}, NaN: {int(np.isnan(embeddings).sum())}, "
        f"std over trials (mean of dimensions): {embeddings.std(axis=0).mean():.4f}")
    if model_min + read_min > JOB_LIMIT_MIN:
        log(f"  Above {JOB_LIMIT_MIN} min on this computer: a job would be too long, or it must be split.")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "embeddings.npy", embeddings.astype(np.float32))
    chosen[["participant_id", "start_marker", "video"]].to_csv(out_dir / "trials.csv", index=False)
    pd.DataFrame({"kept": ch_names}).to_csv(out_dir / "channels_kept.csv", index=False)
    log(f"\nSaved in {out_dir}: embeddings.npy, trials.csv, channels_kept.csv")
    return log


def run_on_platform(data_dir, out_dir):
    """Called by process.py. Never raises: the report is always written (a failed job keeps nothing)."""
    log = Log()
    out_dir = Path(out_dir)
    try:
        log(f"python {sys.version.split()[0]}")
        run_probe(Path(data_dir), out_dir, log=log)
    except Exception:
        log("\nTHE PROBE FAILED:")
        log(traceback.format_exc())
    finally:
        log.write(out_dir / REPORT_NAME)
        print(f"Report written: {out_dir / REPORT_NAME}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    from labels import DATA_DIR

    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--n-trials", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=Path("results") / "labram_probe")
    args = parser.parse_args()
    log = run_probe(args.data_dir, args.out_dir, args.n_trials, args.batch_size, args.seed)
    log.write(args.out_dir / REPORT_NAME)


if __name__ == "__main__":
    main()
