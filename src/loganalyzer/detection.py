"""Anomaly detectors. Every detector gives each message a score: higher = more unusual."""

from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from loganalyzer.features import message_features

DETECTORS = ("isolation-forest", "lstm", "transformer")


class Detector(Protocol):
    """What every detector can do."""

    def fit(self, messages: pd.Series) -> Detector: ...

    def score(self, messages: pd.Series) -> np.ndarray: ...


class IsolationForestDetector:
    """Find messages whose features are easy to separate from all the others."""

    def __init__(self, seed: int = 42) -> None:
        self._forest = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1)

    def fit(self, messages: pd.Series) -> IsolationForestDetector:
        """Learn what usual messages look like."""
        self._forest.fit(message_features(messages))
        return self

    def score(self, messages: pd.Series) -> np.ndarray:
        """Return one score per message."""
        # scikit-learn gives normal rows a high value, so we flip the sign.
        return -self._forest.score_samples(message_features(messages))


def create_detector(name: str, seed: int = 42) -> Detector:
    """Create a detector by its command line name."""
    if name == "isolation-forest":
        return IsolationForestDetector(seed)
    if name in ("lstm", "transformer"):
        from loganalyzer.sequence import SequenceDetector  # PyTorch is slow to import

        return SequenceDetector(name, seed=seed)
    raise ValueError(f"Unknown detector '{name}'. Choose from: {', '.join(DETECTORS)}")


def top_anomalies(scores: np.ndarray, contamination: float) -> np.ndarray:
    """Return the row numbers of the highest scores, most unusual first.

    contamination is the share of rows to flag: 0.02 means 2 percent. Rows with the
    lowest score are never flagged, so a log of identical lines has no anomalies.
    """
    if not 0 < contamination < 1:
        raise ValueError("contamination must be between 0 and 1")
    if len(scores) == 0:
        return np.array([], dtype=int)
    count = int(np.ceil(contamination * len(scores)))
    order = np.argsort(-scores, kind="stable")[:count]
    return order[scores[order] > scores.min()]
