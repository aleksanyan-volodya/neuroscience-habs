"""d6e_features.py: band powers of 62 channels, column order, z-score, and the session loop (fake files)."""

import numpy as np
import pandas as pd
import pytest
from scipy import signal

import d6e_features as m

FS = 250


def sine(freq, amplitude=1.0, seconds=10, fs=FS):
    t = np.arange(seconds * fs) / fs
    return amplitude * np.sin(2 * np.pi * freq * t)


def test_power_of_a_sine():
    """A sine of amplitude A at 10 Hz has power A^2 / 2, found in alpha and far smaller elsewhere."""
    out = m.log_band_powers(sine(10, amplitude=3.0)[None, :], FS)
    assert out.shape == (1, 5)
    assert out[0, 2] == pytest.approx(np.log10(3.0**2 / 2), abs=0.02)  # alpha
    assert out[0, [0, 1, 3, 4]].max() < out[0, 2] - 4  # at least 4 decades below


def test_each_channel_finds_its_band():
    """Channels with 2, 6, 10, 20 and 40 Hz: the biggest band of channel c is band c; names follow the order."""
    eeg = np.stack([sine(f) for f in (2, 6, 10, 20, 40)])
    flat = m.log_band_powers(eeg, FS).reshape(-1)
    names = m.column_names(["A", "B", "C", "D", "E"])
    assert len(names) == len(flat) == 25
    bands = list(m.BANDS_HZ)
    for c, channel in enumerate("ABCDE"):
        values = flat[c * 5 : (c + 1) * 5]
        assert names[c * 5 + int(np.argmax(values))] == f"eeg_{channel}_{bands[c]}_log"


def test_310_names():
    names = m.column_names([f"ch{i}" for i in range(62)])
    assert len(names) == 310 and len(set(names)) == 310
    assert names[0] == "eeg_ch0_delta_log" and names[4] == "eeg_ch0_gamma_log" and names[5] == "eeg_ch1_delta_log"


def test_no_bin_is_counted_twice():
    """The 5 bands together hold exactly the bins from 0.5 Hz up to (not including) 45 Hz."""
    rng = np.random.default_rng(0)
    eeg = rng.normal(size=(3, 10 * FS))
    freqs, psd = signal.welch(eeg, fs=FS, nperseg=500, noverlap=250, axis=-1)
    total = psd[:, (freqs >= 0.5) & (freqs < 45)].sum(axis=-1) * (freqs[1] - freqs[0])
    got = (10 ** m.log_band_powers(eeg, FS)).sum(axis=1)
    np.testing.assert_allclose(got, total, rtol=1e-10)


def test_flat_channel_gives_nan_only_for_itself():
    rng = np.random.default_rng(1)
    eeg = rng.normal(size=(3, 10 * FS))
    eeg[1] = 0.0
    out = m.log_band_powers(eeg, FS)
    assert np.isnan(out[1]).all()
    assert np.isfinite(out[[0, 2]]).all()


def test_zscore_by_participant():
    rng = np.random.default_rng(2)
    values = np.vstack([rng.normal(5, 2, size=(40, 4)), rng.normal(-3, 0.1, size=(30, 4)), rng.normal(size=(1, 4))])
    people = np.array(["P1"] * 40 + ["P2"] * 30 + ["P3"])
    values[:, 3] = np.where(people == "P2", 7.0, values[:, 3])  # a constant column for P2
    values[5, 0] = np.nan
    z = m.zscore_by_participant(values, people)
    for person in ("P1", "P2"):
        rows = people == person
        for col in range(3):
            assert np.nanmean(z[rows, col]) == pytest.approx(0, abs=1e-12)
            assert np.nanstd(z[rows, col], ddof=1) == pytest.approx(1, abs=1e-12)
    assert np.isnan(z[people == "P2", 3]).all()  # constant column: NaN, not 0 and not inf
    assert np.isnan(z[people == "P3"]).all()  # one trial: no standard deviation
    assert np.isnan(z[5, 0]) and np.isfinite(z[6, 0])  # a NaN stays NaN and does not spread


def test_zscore_does_not_mix_participants():
    """Changing the values of one participant does not change the z-scores of another."""
    rng = np.random.default_rng(3)
    values = rng.normal(size=(60, 6))
    people = np.array(["A"] * 30 + ["B"] * 30)
    first = m.zscore_by_participant(values, people)
    values[30:] = values[30:] * 50 + 1000
    second = m.zscore_by_participant(values, people)
    np.testing.assert_allclose(first[:30], second[:30])


# --- the loop over sessions, with fake BDF files ------------------------------------------------

CHANNELS = ["Fp1", "Fz", "Cz"]


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """Three channels instead of 62; cut() returns a noise window whose scale depends on the file."""
    monkeypatch.setattr(m, "N_CHANNELS", 3)
    monkeypatch.setattr(m, "_first_channels", [])
    calls = []
    behaviour = {"nan_onsets": set(), "bad_files": set(), "channels": {}}

    def fake_cut(path, channels, start_s, end_s):
        calls.append((path.name, list(channels), start_s, end_s))
        if path.name in behaviour["bad_files"] and start_s > 15:  # fails in the middle of a session
            raise ValueError("Fz is not a 1000 Hz channel (gaze and pupil are not used).")
        rng = np.random.default_rng(int(start_s * 10) + len(path.name))
        window = rng.normal(size=(len(channels), round((end_s - start_s) * 1000))) * (1 + start_s)
        if start_s in behaviour["nan_onsets"]:
            window[:, -300:] = np.nan  # the file stops before the end of the window
        return window

    monkeypatch.setattr(m, "cut", fake_cut)
    monkeypatch.setattr(m, "eeg_channels", lambda path: behaviour["channels"].get(path.name, list(CHANNELS)))
    for sub in ("P1", "P2"):
        (tmp_path / "PREPROCESSED" / sub).mkdir(parents=True)
        for name in ("a.bdf", "b.bdf"):
            (tmp_path / "PREPROCESSED" / sub / f"{sub}_{name}").touch()
    return tmp_path, calls, behaviour


def tables():
    rows = []
    for person, file in [("P1", "P1_a.bdf"), ("P1", "P1_b.bdf"), ("P2", "P2_a.bdf")]:
        for k in range(4):
            rows.append({"participant_id": person, "start_marker": f"{file}-{k}", "video": f"v{k}.mp4",
                         "onset_s": 10.0 * (k + 1) + (5 if file.endswith("b.bdf") else 0),
                         "in_file": True, "file": f"PREPROCESSED/{person}/{file}"})
    trials = pd.DataFrame(rows)
    table = trials.drop(columns="file").copy()
    return table, trials


def test_build_features_shape_and_zscore(fake):
    data_dir, calls, _ = fake
    table, trials = tables()
    table.loc[5, "in_file"] = False
    values = m.build_features(data_dir, table, trials)
    assert values.shape == (12, 3 * 5)
    assert np.isnan(values[5]).all()  # not in the file
    ok = np.delete(np.arange(12), 5)
    assert np.isfinite(values[ok]).all()
    assert np.nanmean(values[:8], axis=0) == pytest.approx(np.zeros(15), abs=1e-12)  # P1, both sessions together
    assert all(c[1] == CHANNELS and c[3] - c[2] == 10.0 for c in calls)  # the 3 channels, a 10 s window
    assert len(calls) == 11  # the trial outside the file is never read


def test_window_cut_by_the_end_of_the_file_is_nan(fake):
    data_dir, _, behaviour = fake
    table, trials = tables()
    behaviour["nan_onsets"].add(20.0)  # row 1
    values = m.build_features(data_dir, table, trials)
    assert np.isnan(values[1]).all()
    assert np.isfinite(values[[0, 2, 3]]).all()


def test_session_with_a_refused_channel_is_all_nan(fake):
    """The error comes after the first trials of the session: none of them may be kept."""
    data_dir, _, behaviour = fake
    table, trials = tables()
    behaviour["bad_files"].add("P1_b.bdf")  # onsets 15, 25, 35, 45: fails from the second trial on
    values = m.build_features(data_dir, table, trials)
    assert np.isnan(values[4:8]).all()
    assert np.isfinite(values[[0, 1, 2, 3, 8, 9, 10, 11]]).all()


def test_other_value_errors_are_not_hidden(fake, monkeypatch):
    data_dir, _, _ = fake
    table, trials = tables()

    def broken(path, channels, start_s, end_s):
        raise ValueError("something else")

    monkeypatch.setattr(m, "cut", broken)
    with pytest.raises(ValueError, match="something else"):
        m.build_features(data_dir, table, trials)


def test_channels_must_match_between_sessions(fake):
    data_dir, _, behaviour = fake
    table, trials = tables()
    behaviour["channels"]["P2_a.bdf"] = ["Fp1", "Cz", "Fz"]  # same names, other order
    with pytest.raises(ValueError, match="differ"):
        m.build_features(data_dir, table, trials)


def test_wrong_number_of_channels(fake):
    data_dir, _, behaviour = fake
    table, trials = tables()
    behaviour["channels"]["P1_a.bdf"] = ["Fp1", "Fz"]
    with pytest.raises(ValueError, match="2 EEG channels"):
        m.build_features(data_dir, table, trials)


def test_missing_file_stays_nan(fake):
    data_dir, _, _ = fake
    table, trials = tables()
    (data_dir / "PREPROCESSED" / "P2" / "P2_a.bdf").unlink()
    values = m.build_features(data_dir, table, trials)
    assert np.isnan(values[8:]).all() and np.isfinite(values[:8]).all()


def test_channel_names_read(fake):
    data_dir, _, _ = fake
    assert m.channel_names_read() == []  # nothing read yet
    table, trials = tables()
    m.build_features(data_dir, table, trials)
    assert m.channel_names_read() == CHANNELS
    m.channel_names_read().append("X")  # a copy: the stored list is not changed
    assert m.channel_names_read() == CHANNELS
