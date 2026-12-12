"""Tests for the anomaly detectors."""

import numpy as np
import pandas as pd
import pytest

from loganalyzer.detection import create_detector, top_anomalies
from loganalyzer.parsing import load_log


def test_top_anomalies_order():
    scores = np.array([0.1, 0.9, 0.5, 0.2])
    assert top_anomalies(scores, 0.5).tolist() == [1, 2]


def test_top_anomalies_rounds_up():
    # 1% of 10 rows is 0.1 rows, which still flags one row.
    assert len(top_anomalies(np.arange(10.0), 0.01)) == 1


def test_identical_scores_are_not_anomalies():
    assert top_anomalies(np.ones(100), 0.1).size == 0


def test_top_anomalies_empty():
    assert top_anomalies(np.array([]), 0.1).size == 0


@pytest.mark.parametrize("contamination", [0, 1, -0.1, 1.5])
def test_contamination_must_be_a_share(contamination):
    with pytest.raises(ValueError):
        top_anomalies(np.ones(3), contamination)


def test_unknown_detector():
    with pytest.raises(ValueError, match="Unknown detector"):
        create_detector("magic")


def test_isolation_forest_finds_the_alerts(sample_log):
    log = load_log(sample_log)
    scores = create_detector("isolation-forest").fit(log["message"]).score(log["message"])
    flagged = top_anomalies(scores, 0.04)  # 4% = 20 rows, the number of alerts
    # Most of the flagged rows should be real alerts. 0.5 leaves room for randomness.
    assert log["label"].iloc[flagged].mean() >= 0.5


def test_isolation_forest_is_repeatable(sample_log):
    messages = load_log(sample_log)["message"]
    first = create_detector("isolation-forest", seed=1).fit(messages).score(messages)
    second = create_detector("isolation-forest", seed=1).fit(messages).score(messages)
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("kind", ["lstm", "transformer"])
def test_sequence_detector_flags_a_new_line(kind):
    # A repeating pattern, then one line the model has never seen.
    normal = pd.Series(["job 1 started", "job 1 running", "job 1 done"] * 100)
    detector = create_detector(kind, seed=0)
    detector.epochs = 1  # keep the test fast
    detector.fit(normal)
    scores = detector.score(pd.Series([*normal[:30], "disk on fire"]))
    assert scores.shape == (31,)
    assert scores.argmax() == 30


def test_sequence_detector_needs_training():
    from loganalyzer.sequence import SequenceDetector

    with pytest.raises(RuntimeError, match="fit"):
        SequenceDetector("lstm").score(pd.Series(["a"]))


def test_sequence_detector_rejects_empty_log():
    with pytest.raises(ValueError, match="empty"):
        create_detector("lstm").fit(pd.Series([], dtype=object))
