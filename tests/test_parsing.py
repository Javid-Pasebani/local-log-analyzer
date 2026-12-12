"""Tests for reading log files."""

import pandas as pd
import pytest

from loganalyzer.parsing import load_log, parse_text_log


def test_bgl_file_is_recognised(sample_log):
    log = load_log(sample_log)
    assert list(log.columns) == ["timestamp", "message", "label"]
    assert len(log) == 500
    assert log["label"].sum() == 20


def test_bgl_label_is_not_part_of_the_message(sample_log):
    log = load_log(sample_log)
    # The label column says "SAMPLEMEM" or "SAMPLENET" for alerts. A detector
    # must never see it, or it could simply read the answer.
    assert not log["message"].str.contains("SAMPLE").any()


def test_max_lines(sample_log):
    assert len(load_log(sample_log, max_lines=50)) == 50


def test_continuation_lines_are_joined(write_log):
    path = write_log(
        "2025-08-12 15:01:22,123 - ERROR job failed\n"
        "Traceback (most recent call last):\n"
        "  ValueError: bad input\n"
        "2025-08-12 15:01:23 - INFO job restarted\n"
    )
    log = parse_text_log(path)
    assert len(log) == 2
    assert log["message"][0].endswith("ValueError: bad input")


def test_lines_stay_separate_without_joining(write_log):
    path = write_log(
        "2025-08-12 15:01:22 - INFO one\n"
        "2025-08-12 15:01:23 - INFO two\n"
        "2025-08-12 15:01:24 - INFO three\n"
    )
    assert len(parse_text_log(path, join_continuations=False)) == 3


def test_mixed_time_formats(write_log):
    path = write_log(
        "2025-08-12 15:01:22,123 - first\n"
        "2025-08-12T15:01:23Z second\n"
        "12/08/2025 15:01:24 - third\n"
        "081109 203615 148 INFO fourth\n"
    )
    log = parse_text_log(path)
    assert len(log) == 4
    assert log["timestamp"].notna().all()
    assert log["timestamp"][3] == pd.Timestamp("2008-11-09 20:36:15", tz="UTC")


def test_line_without_time_keeps_empty_time(write_log):
    log = parse_text_log(write_log("no time here\n"))
    assert log["message"].tolist() == ["no time here"]
    assert log["timestamp"].isna().all()


def test_empty_log_gives_empty_table(write_log):
    log = load_log(write_log(""))
    assert log.empty
    assert list(log.columns) == ["timestamp", "message"]


def test_csv_with_semicolons(write_log):
    path = write_log("Time;Message\n2025-08-12 15:01:22;disk full\n", name="test.csv")
    log = load_log(path)
    assert log["message"].tolist() == ["disk full"]
    assert log["timestamp"].notna().all()


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_log(tmp_path / "missing.log")


def test_unsupported_file_type(write_log):
    with pytest.raises(ValueError, match="Unsupported"):
        load_log(write_log("{}", name="test.json"))
