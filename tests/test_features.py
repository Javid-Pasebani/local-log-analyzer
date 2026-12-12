"""Tests for turning messages into numbers and templates."""

import pandas as pd
import pytest

from loganalyzer.features import FEATURE_NAMES, message_features, to_template


def test_feature_values():
    features = message_features(pd.Series(["AB 12 error", ""]))
    assert features.shape == (2, len(FEATURE_NAMES))
    length, digits, uppercase, has_error = features[0]
    assert (length, digits, has_error) == (11, 2, 1)
    assert uppercase == pytest.approx(2 / 11)
    # An empty message must not divide by zero.
    assert features[1].tolist() == [0, 0, 0, 0]


def test_error_words_are_whole_words():
    has_error = message_features(pd.Series(["Connection TIMEOUT", "errorless"]))[:, 3]
    assert has_error.tolist() == [1, 0]


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("job 12 started", "job 99 started"),
        ("memory error at 0x0000ff1a", "memory error at 0x00000001"),
        ("Job 12 Started", "job 7 started"),
    ],
)
def test_same_template(first, second):
    assert to_template(first) == to_template(second)


def test_different_template():
    assert to_template("job 12 started") != to_template("job 12 failed")


def test_words_with_hex_letters_stay():
    assert to_template("face added") == "face added"
