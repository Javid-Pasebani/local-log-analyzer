"""Describe log messages with numbers (features) or with a general pattern (template)."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

FEATURE_NAMES = ("length", "digit_count", "uppercase_ratio", "has_error")
_ERROR_WORDS = r"\b(?:error|fail|exception|critical|fatal|denied|timeout)\b"
_NUMBER = re.compile(r"\b(?:0x)?[0-9a-f]*\d[0-9a-f]*\b")


def message_features(messages: pd.Series) -> np.ndarray:
    """Return one row of four numbers per message, in the order of FEATURE_NAMES."""
    text = messages.astype(str)
    length = text.str.len()
    return np.column_stack(
        [
            length,
            text.str.count(r"\d"),
            text.str.count(r"[A-Z]") / length.clip(lower=1),
            text.str.contains(_ERROR_WORDS, case=False, regex=True),
        ]
    ).astype(np.float32)


def to_template(message: str) -> str:
    """Replace numbers, so "job 12 started" and "job 99 started" look the same."""
    return _NUMBER.sub("<num>", message.lower()).strip()
