"""d6w_features.py: the five windows, the two halves, the same numbers as E1, the files of one job (fake signals, no BDF)."""

import numpy as np
import pandas as pd
import pytest

import d6_01_features
import d6e_features
import d6w_features as w
from epochs import TARGET_HZ, downsample
from trials import KEY

CHANNELS = [f"ch{i}" for i in range(62)]


def ecg_signal(bpm=75, seconds=10, fs=1000, seed=0):
    """Narrow R peaks every 60 / bpm seconds on a small noise, with the large offset of the real files."""
    rng = np.random.default_rng(seed)
    t = np.arange(seconds * fs) / fs
    beats = np.arange(0.3, seconds, 60.0 / bpm)
    signal = sum(np.exp(-0.5 * ((t - b) / 0.015) ** 2) for b in beats)
    return -9454 + 155 * signal + 2 * rng.normal(size=len(t))


def resp_signal(per_minute=15, seconds=10, fs=1000):
    t = np.arange(seconds * fs) / fs
    return np.sin(2 * np.pi * per_minute / 60 * t)


def gsr_signal(slope=0.1, level=5.0, seconds=10, fs=1000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(seconds * fs) / fs
    return level + slope * t + 0.001 * rng.normal(size=len(t))


def test_halves_give_the_two_heart_rates_the_two_levels_and_one_breathing():
    out = dict(zip(w.HALF_COLUMNS, w.body_halves(ecg_signal(), resp_signal(), gsr_signal())))
    assert out["ecg_hr_h1"] == pytest.approx(75, abs=3) and out["ecg_hr_h2"] == pytest.approx(75, abs=3)
    assert out["gsr_scl_slope_h1"] == pytest.approx(0.1, abs=0.01) and out["gsr_scl_slope_h2"] == pytest.approx(0.1, abs=0.01)
    assert out["gsr_scl_mean_h2"] - out["gsr_scl_mean_h1"] == pytest.approx(0.5, abs=0.01)  # the ramp climbs 0.1 uS/s for 5 s
    assert out["resp_rate"] == pytest.approx(15, abs=3) and out["resp_amp"] > 0


def test_the_mean_of_the_two_half_levels_is_the_level_of_the_ten_seconds():
    gsr = gsr_signal(seed=3)
    out = dict(zip(w.HALF_COLUMNS, w.body_halves(ecg_signal(), resp_signal(), gsr)))
    mean_10, _ = d6_01_features.scl_features(downsample(gsr[None, :], TARGET_HZ["GSR"])[0], TARGET_HZ["GSR"])
    assert (out["gsr_scl_mean_h1"] + out["gsr_scl_mean_h2"]) / 2 == pytest.approx(mean_10, abs=1e-9)


def test_a_missing_channel_only_removes_its_own_numbers():
    nan_ecg = np.full(10000, np.nan)
    out = dict(zip(w.HALF_COLUMNS, w.body_halves(nan_ecg, resp_signal(), gsr_signal())))
    assert np.isnan(out["ecg_hr_h1"]) and np.isnan(out["ecg_hr_h2"])
    assert np.isfinite(out["gsr_scl_mean_h1"]) and np.isfinite(out["resp_rate"])


def test_a_gsr_with_no_change_gives_nan_never_a_fake_value():
    out = dict(zip(w.HALF_COLUMNS, w.body_halves(ecg_signal(), resp_signal(), np.full(10000, 4.2))))
    assert all(np.isnan(out[c]) for c in ("gsr_scl_mean_h1", "gsr_scl_mean_h2", "gsr_scl_slope_h1", "gsr_scl_slope_h2"))
    assert np.isfinite(out["ecg_hr_h1"]) and np.isfinite(out["resp_rate"])


def eeg_with_alpha_between(start_s, end_s, seed=0):
    """62 channels at 250 Hz, 10 s: noise everywhere, and a 10 Hz wave on channel 0 between start_s and end_s."""
    rng = np.random.default_rng(seed)
    fs = TARGET_HZ["EEG"]
    eeg = rng.normal(size=(62, 10 * fs))
    t = np.arange(10 * fs) / fs
    eeg[0] += 30 * np.sin(2 * np.pi * 10 * t) * ((t >= start_s) & (t < end_s))
    return eeg


def test_the_alpha_wave_shows_in_the_windows_that_contain_it_only():
    numbers = w.brain_windows(eeg_with_alpha_between(4, 7))
    alpha = {name: numbers[k, 0 * 5 + 2] for k, name in enumerate(w.BRAIN_WINDOWS)}  # channel 0, band 2 = alpha
    assert alpha["4_7"] > alpha["1_4"] + 1 and alpha["4_7"] > alpha["7_10"] + 1  # 1 = a factor 10 in power
    assert alpha["0_10"] > alpha["1_4"] and alpha["1_10"] > alpha["7_10"]
    assert numbers.shape == (5, 310) and np.isfinite(numbers).all()


def test_the_window_0_10_is_the_numbers_of_e1():
    eeg = eeg_with_alpha_between(0, 10, seed=2)
    np.testing.assert_array_equal(w.brain_windows(eeg)[0], d6e_features.log_band_powers(eeg, 250).reshape(-1))


def test_a_window_of_3_seconds_has_the_same_columns_as_the_window_of_10():
    """310 numbers whatever the window: channel by channel, 5 bands each (same order as d6e_features.column_names)."""
    numbers = w.brain_windows(eeg_with_alpha_between(0, 10, seed=4))
    assert numbers.shape[1] == len(d6e_features.column_names(CHANNELS)) == 310


def test_a_nan_in_the_eeg_removes_all_the_windows_but_not_the_body():
    window = np.vstack([np.random.default_rng(0).normal(size=(62, 10000)), ecg_signal(), resp_signal(), gsr_signal()])
    window[5, 400] = np.nan
    brain, halves = w.trial_numbers(window, 62)
    assert np.isnan(brain).all() and brain.shape == (5, 310)
    assert np.isfinite(halves[[0, 2, 6]]).all()


# --- the same numbers as E1, on fake files ---------------------------------------------------------------------

def fake_files(monkeypatch):
    """Replace the BDF reading of both modules: a trial has the same 62 EEG rows whoever asks, and 3 more rows for the body."""
    def fake_cut(path, channels, start_s, end_s):
        rng = np.random.default_rng(round(start_s * 1000) + 7)
        full = rng.normal(size=(65, round((end_s - start_s) * 1000)))
        full[62] = ecg_signal(seed=int(start_s))
        full[63] = resp_signal()
        full[64] = gsr_signal(seed=int(start_s))
        if start_s > 100:  # a trial cut by the end of the file
            full[:, -1000:] = np.nan
        return full[: len(channels)]

    for module in (w, d6e_features):
        monkeypatch.setattr(module, "cut", fake_cut)
        monkeypatch.setattr(module, "eeg_channels", lambda path: list(CHANNELS))
    d6e_features._first_channels[:] = [list(CHANNELS)]


def fake_table():
    table = pd.DataFrame({"participant_id": "P001", "start_marker": np.arange(6), "video": [f"v{i}.mp4" for i in range(6)],
                          "onset_s": [10.0, 30.0, 50.0, 70.0, 120.0, 130.0], "in_file": [True, True, True, True, True, False]})
    trials = table[KEY].assign(file="PREPROCESSED/P001/emotion_video.bdf")
    return table, trials


def test_every_window_is_computed_for_the_same_trials_as_e1_and_0_10_is_e1(monkeypatch, tmp_path):
    fake_files(monkeypatch)
    table, trials = fake_table()
    (tmp_path / "PREPROCESSED" / "P001").mkdir(parents=True)
    (tmp_path / "PREPROCESSED" / "P001" / "emotion_video.bdf").touch()
    e1 = d6e_features.build_log_powers(tmp_path, table, trials)
    brain, halves, files = w.build_windows(tmp_path, table, trials)
    np.testing.assert_array_equal(brain[:, 0], e1)  # window 0_10 = E1, NaN at the same places
    has = np.isfinite(e1).any(axis=1)
    assert has.tolist() == [True, True, True, True, False, False]  # cut by the end of the file; not inside the file
    assert all(np.isfinite(brain[has, k]).any(axis=1).all() for k in range(5))  # the other windows have these trials
    assert not np.isfinite(brain[~has]).any()  # and no other trial
    assert np.isfinite(halves[[0, 1, 2, 3], 0]).all() and np.isnan(halves[5]).all()
    assert list(files) == ["PREPROCESSED/P001/emotion_video.bdf"] * 6


def test_a_channel_not_at_1khz_leaves_the_session_empty(monkeypatch, tmp_path, capsys):
    fake_files(monkeypatch)

    def refuse(path, channels, start_s, end_s):
        raise ValueError("ch3 is not a 1000 Hz channel (gaze and pupil are not used).")

    monkeypatch.setattr(w, "cut", refuse)
    table, trials = fake_table()
    (tmp_path / "PREPROCESSED" / "P001").mkdir(parents=True)
    (tmp_path / "PREPROCESSED" / "P001" / "emotion_video.bdf").touch()
    brain, halves, _ = w.build_windows(tmp_path, table, trials)
    assert np.isnan(brain).all() and np.isnan(halves).all()
    assert "SKIPPED (channel not at 1 kHz)" in capsys.readouterr().out


# --- the files of one job --------------------------------------------------------------------------------------

def two_participants():
    tables = []
    for k, pid in enumerate(("P000", "P001")):
        n = 4 + k
        tables.append(pd.DataFrame({"participant_id": pid, "start_marker": np.arange(n), "video": [f"v{i}.mp4" for i in range(n)]}))
    return tables


def write_participant(per, pid, table, value):
    np.savez(per / f"{pid}_win.npz", brain=np.full((len(table), 5, 310), value), halves=np.full((len(table), 8), value),
             files=np.array([f"PREPROCESSED/{pid}/s.bdf"] * len(table)))


def test_join_keeps_the_order_the_index_and_the_session_of_each_trial(tmp_path):
    tables = two_participants()
    per = tmp_path / "features"
    per.mkdir()
    for k, (pid, table) in enumerate(zip(("P000", "P001"), tables)):
        write_participant(per, pid, table, float(k + 1))
    d6e_features._first_channels[:] = [list(CHANNELS)]
    target = w.join(per, ["P000", "P001"], tables, tmp_path)
    brain, halves = np.load(target), np.load(w.halves_path(target))
    assert brain.shape == (9, 5, 310) and halves.shape == (9, 8)
    assert (brain[:4] == 1).all() and (brain[4:] == 2).all() and (halves[:4] == 1).all() and (halves[4:] == 2).all()
    index = pd.read_csv(w.index_path(target))
    assert index[KEY].equals(pd.concat(tables, ignore_index=True)[KEY])
    assert index["file"].tolist() == ["PREPROCESSED/P000/s.bdf"] * 4 + ["PREPROCESSED/P001/s.bdf"] * 5
    assert pd.read_csv(w.columns_path(target))["column"].iloc[0] == "eeg_ch0_delta_log"
    assert not list(per.glob("*_win.npz"))  # per-participant files deleted


def test_join_without_a_participant_file_or_with_a_wrong_shape_does_not_run_part_1(tmp_path, capsys):
    tables = two_participants()
    per = tmp_path / "features"
    per.mkdir()
    write_participant(per, "P000", tables[0], 1.0)  # the file of P001 is missing
    assert w.join(per, ["P000", "P001"], tables, tmp_path) is None
    assert "Part 1 not run: 1 participant(s)" in capsys.readouterr().out
    assert (per / "P000_win.npz").exists()  # nothing deleted when the join is not done
    write_participant(per, "P001", tables[1].iloc[:4], 1.0)  # one row short
    assert w.join(per, ["P000", "P001"], tables, tmp_path) is None
    assert "has shape (4, 5, 310) for 5 trials" in capsys.readouterr().out


def test_an_error_while_building_keeps_the_participant_with_nan(monkeypatch, tmp_path, capsys):
    def broken(*args):
        raise ValueError("a channel is missing")

    monkeypatch.setattr(w, "build_windows", broken)
    table = two_participants()[0]
    w.save_participant(tmp_path, table, None, tmp_path / "P000_win.npz")
    part = np.load(tmp_path / "P000_win.npz")
    assert np.isnan(part["brain"]).all() and part["brain"].shape == (4, 5, 310) and np.isnan(part["halves"]).all()
    assert "WARNING: no window numbers for this participant, 4 trials stay NaN." in capsys.readouterr().out
