"""d6h_features.py: HRV numbers from the ECG, the same beats as the heart rate, the files (synthetic ECG, no BDF)."""

import numpy as np
import pandas as pd
import pytest

import d6h_features as h
from d6_01_features import heart_rate
from epochs import downsample
from trials import KEY


def synthetic_ecg(rr, fs=1000, length=10.0, start=0.3, offset=5000.0, seed=0, noise=0.02, sign=1.0):
    """An ECG made of narrow R waves; rr: the intervals (s) between beats; a large constant offset, as in the data."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(length * fs)) / fs
    x = np.zeros_like(t)
    position = start
    for step in [0.0, *rr]:
        position += step
        x += np.exp(-0.5 * ((t - position) / 0.012) ** 2)
    return sign * x + noise * rng.normal(size=len(t)) + offset


def test_alternating_intervals_give_the_rmssd_and_the_sdnn_of_the_intervals():
    """0.80 s and 0.90 s alternate: every difference of neighbours is 100 ms; SDNN of {800, 900} is 52.7 ms."""
    out = h.trial_hrv(synthetic_ecg([0.8, 0.9] * 5))
    assert out[2] == 1.0
    assert np.exp(out[0]) == pytest.approx(100.0, rel=0.1)
    assert np.exp(out[1]) == pytest.approx(np.std([800, 900] * 5, ddof=1), rel=0.1)
    assert out[3] == pytest.approx(60.0 / 0.85, rel=0.02)


def test_a_dropped_interval_breaks_the_chain_of_successive_beats():
    """The interval of 1700 ms is not valid: its two neighbours are not successive beats and make no pair."""
    ms = np.array([800, 840, 800, 840, 800, 1700, 1000, 1040, 1000, 1040], dtype=float)
    valid = np.ones(len(ms), dtype=bool)
    valid[5] = False
    # pairs: 4 before the gap and 3 after it, all with a difference of 40 ms; a pair across the gap would add 200 ms
    assert h.successive_rmssd(ms, valid) == pytest.approx(40.0)
    valid[:] = True
    assert h.successive_rmssd(ms, valid) > 100.0  # without the break, the 900 ms jumps count


def test_fewer_than_three_pairs_give_nan():
    ms = np.array([800, 840, 800, 840], dtype=float)  # 3 intervals form 2 pairs when the 4th is invalid
    assert np.isnan(h.successive_rmssd(ms, np.array([True, True, True, False])))
    assert h.successive_rmssd(ms, np.array([True, True, True, True])) == pytest.approx(40.0)


def test_the_beats_are_those_of_the_heart_rate_and_nan_goes_with_nan():
    """On many signals (regular, irregular, with a missed beat, noise only, upside down): same heart rate, NaN together."""
    rng = np.random.default_rng(1)
    cases = 0
    for seed in range(60):
        kind = seed % 6
        if kind == 0:
            rr = list(0.8 + 0.04 * rng.normal(size=11))
        elif kind == 1:
            rr = list(0.8 + 0.3 * rng.normal(size=11).clip(-1, 1))
        elif kind == 2:
            rr = [0.8] * 4 + [1.6] + [0.8] * 5  # a missed beat
        elif kind == 3:
            rr = list(rng.uniform(0.5, 1.9, size=7))
        elif kind == 4:
            rr = [0.8, 0.9] * 5
        else:
            rr = [0.8] * 3  # too few beats
        rr = [float(max(r, 0.35)) for r in rr]
        x = synthetic_ecg(rr, seed=seed, sign=-1.0 if seed % 4 == 3 else 1.0, noise=0.02 if kind != 3 else 0.3)
        if kind == 5 and seed % 12 == 5:
            x = 5000.0 + np.random.default_rng(seed).normal(size=len(x))  # noise only
        ecg = downsample(x[None, :], 250)[0]
        expected = heart_rate(ecg, 250)[0]
        got = h.hrv_numbers(ecg, 250)[2]
        assert np.isnan(got) == np.isnan(expected), seed
        if np.isfinite(expected):
            assert got == pytest.approx(expected, rel=1e-12, abs=1e-12), seed
            cases += 1
    assert 15 < cases < 60  # some cases pass the tests and some do not: the comparison is not empty


def test_the_numbers_do_not_depend_on_the_offset_or_the_sign_of_the_ecg():
    x = synthetic_ecg([0.8, 0.9] * 5)
    base = h.trial_hrv(x)
    np.testing.assert_allclose(h.trial_hrv(x + 1e5), base, rtol=1e-6)
    inverted = h.trial_hrv(2 * np.median(x) - x)  # R waves upside down around the same baseline
    np.testing.assert_allclose(inverted, base, rtol=1e-6)


def test_constant_intervals_give_nan_not_a_fake_value():
    """Exact intervals of 800 ms on the 4 ms grid: RMSSD and SDNN are 0, and the logarithm of 0 is not defined."""
    ecg = downsample(synthetic_ecg([0.8] * 11, noise=0.0)[None, :], 250)[0]
    ln_rmssd, ln_sdnn, rate = h.hrv_numbers(ecg, 250)
    assert rate == pytest.approx(75.0, rel=0.01)
    assert np.isnan(ln_rmssd) or ln_rmssd < np.log(20.0)
    assert np.isnan(ln_sdnn) or ln_sdnn < np.log(20.0)


def test_a_window_with_a_nan_is_flagged_incomplete_and_a_flat_ecg_gives_nan():
    x = synthetic_ecg([0.8, 0.9] * 5)
    x[9000:] = np.nan  # cut by the end of the file
    out = h.trial_hrv(x)
    assert out[2] == 0.0 and np.isnan(out[[0, 1, 3]]).all()
    flat = h.trial_hrv(np.full(10000, 5000.0))
    assert flat[2] == 1.0 and np.isnan(flat[[0, 1, 3]]).all()  # complete window, no beat


def fake_cut_factory(windows, calls):
    def fake_cut(path, channels, start, end):
        calls.append((str(path), tuple(channels), start))
        if "bad" in str(path):
            raise ValueError("ECG is not a 1000 Hz channel (gaze and pupil are not used).")
        return windows[round(start)][None, :]

    return fake_cut


def test_build_hrv_reads_only_the_ecg_and_keeps_nan_where_it_cannot_compute(tmp_path, monkeypatch):
    data_dir = tmp_path
    for name in ("good.bdf", "bad.bdf"):
        (data_dir / "PREPROCESSED").mkdir(exist_ok=True)
        (data_dir / "PREPROCESSED" / name).write_bytes(b"x")
    table = pd.DataFrame({"participant_id": "P000", "start_marker": [1, 2, 3, 4, 5], "video": [f"v{k}" for k in range(5)],
                          "onset_s": [10.0, 30.0, 50.0, 70.0, 90.0], "in_file": [True, True, False, True, True]})
    files = ["PREPROCESSED/good.bdf", "PREPROCESSED/good.bdf", "PREPROCESSED/good.bdf", "PREPROCESSED/bad.bdf",
             "PREPROCESSED/missing.bdf"]
    trials = table[KEY].assign(file=files)
    cut_windows = {10: synthetic_ecg([0.8, 0.9] * 5), 30: np.where(np.arange(10000) > 9000, np.nan, synthetic_ecg([0.8] * 11))}
    calls = []
    monkeypatch.setattr(h, "cut", fake_cut_factory(cut_windows, calls))
    out = h.build_hrv(data_dir, table, trials)
    assert out.shape == (5, 4)
    assert out[0, 2] == 1.0 and np.isfinite(out[0, 0])  # a good trial
    assert out[1, 2] == 0.0 and np.isnan(out[1, 0])  # window cut by the end of the file
    assert out[2, 2] == 0.0 and np.isnan(out[2, 0])  # not inside its file: never read
    assert out[3, 2] == 0.0 and np.isnan(out[3, 0])  # session whose channel is not at 1 kHz
    assert out[4, 2] == 0.0 and np.isnan(out[4, 0])  # file not found
    assert all(channels == ("ECG",) for _, channels, _ in calls)  # only the ECG is read
    assert sorted(start for path, _, start in calls if "good" in path) == [10.0, 30.0]


def test_build_hrv_does_not_hide_other_errors(tmp_path, monkeypatch):
    (tmp_path / "PREPROCESSED").mkdir()
    (tmp_path / "PREPROCESSED" / "a.bdf").write_bytes(b"x")
    table = pd.DataFrame({"participant_id": "P000", "start_marker": [1], "video": ["v"], "onset_s": [1.0], "in_file": [True]})
    trials = table[KEY].assign(file="PREPROCESSED/a.bdf")

    def broken(*args):
        raise ValueError("another problem")

    monkeypatch.setattr(h, "cut", broken)
    with pytest.raises(ValueError, match="another problem"):
        h.build_hrv(tmp_path, table, trials)


def test_save_participant_keeps_going_after_an_error(tmp_path, monkeypatch, capsys):
    table = pd.DataFrame({"participant_id": "P000", "start_marker": [1, 2], "video": ["a", "b"], "onset_s": [1.0, 2.0], "in_file": True})
    monkeypatch.setattr(h, "build_hrv", lambda *args: 1 / 0)
    path = tmp_path / "P000_hrv.npy"
    h.save_participant(tmp_path, table, pd.DataFrame(), path)
    values = np.load(path)
    assert values.shape == (2, 4) and np.isnan(values[:, [0, 1, 3]]).all() and (values[:, 2] == 0).all()
    assert "WARNING: no HRV number for this participant" in capsys.readouterr().out


def test_join_puts_the_participants_in_the_order_of_the_table_and_checks_the_shapes(tmp_path, capsys):
    tables = [pd.DataFrame({"participant_id": p, "start_marker": range(n), "video": "v"}) for p, n in (("P001", 3), ("P002", 2))]
    per = tmp_path / "features"
    per.mkdir()
    np.save(per / "P001_hrv.npy", np.full((3, 4), 1.0))
    np.save(per / "P002_hrv.npy", np.full((2, 4), 2.0))
    target = h.join(per, ["P001", "P002"], tables, tmp_path)
    values = np.load(target)
    assert values.shape == (5, 4) and values[:3].mean() == 1.0 and values[3:].mean() == 2.0
    assert list(pd.read_csv(h.index_path(target))["participant_id"]) == ["P001"] * 3 + ["P002"] * 2
    assert not list(per.glob("*.npy"))  # the per-participant files are gone
    assert "HRV numbers: 5 of 5 trials have a RMSSD" in capsys.readouterr().out

    np.save(per / "P001_hrv.npy", np.full((3, 4), 1.0))  # P002 has no file any more
    assert h.join(per, ["P001", "P002"], tables, tmp_path) is None
    assert "Part 5 not run: 1 participant(s) without a file of HRV numbers" in capsys.readouterr().out
    np.save(per / "P002_hrv.npy", np.full((9, 4), 2.0))  # wrong number of rows
    assert h.join(per, ["P001", "P002"], tables, tmp_path) is None
    assert "has shape (9, 4)" in capsys.readouterr().out
