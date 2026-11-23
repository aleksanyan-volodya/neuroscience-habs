"""Tests for the parts of d6_labram_probe.py that need no torch: channel names, torchaudio stub, report file."""

import sys

import pytest

from d6_labram_probe import Log, install_torchaudio_stub, match_channels

MODEL = ["FP1", "FPZ", "FP2", "AF7", "CZ", "CPZ", "O1"]


def test_matching_ignores_case_and_keeps_the_order_of_our_channels():
    kept, dropped = match_channels(["Fp1", "Cz", "O1"], MODEL)
    assert kept == [(0, "FP1"), (1, "CZ"), (2, "O1")]
    assert dropped == []


def test_unknown_channels_are_dropped_and_listed():
    kept, dropped = match_channels(["Fp1", "M1", "Oz", "CPz"], MODEL)
    assert [name for _, name in kept] == ["FP1", "CPZ"]
    assert dropped == ["M1", "Oz"]


def test_indices_point_to_our_list():
    kept, _ = match_channels(["X", "Cz", "Y", "Fp2"], MODEL)
    assert kept == [(1, "CZ"), (3, "FP2")]


def test_a_model_channel_is_used_once():
    kept, dropped = match_channels(["Cz", "CZ"], MODEL)
    assert kept == [(0, "CZ")] and dropped == ["CZ"]


def test_torchaudio_stub_gives_a_resample_that_refuses_to_run(monkeypatch):
    monkeypatch.setitem(sys.modules, "torchaudio", None)  # restored at the end of the test
    monkeypatch.setitem(sys.modules, "torchaudio.transforms", None)
    install_torchaudio_stub()
    from torchaudio.transforms import Resample

    with pytest.raises(RuntimeError):
        Resample(16000, 8000)


def test_log_keeps_the_lines_and_writes_the_report(tmp_path, capsys):
    log = Log()
    log("first")
    log("second")
    log.write(tmp_path / "sub" / "report.txt")
    assert (tmp_path / "sub" / "report.txt").read_text(encoding="utf-8") == "first\nsecond\n"
    assert "first" in capsys.readouterr().out
