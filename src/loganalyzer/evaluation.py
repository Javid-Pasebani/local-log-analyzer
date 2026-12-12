"""Measure the detectors on a labelled log, without letting them see the future."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)

from loganalyzer.detection import DETECTORS, create_detector
from loganalyzer.features import message_features

logger = logging.getLogger(__name__)


def split_by_time(log: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """First 60% for training, next 20% to choose a threshold, last 20% for the test."""
    a, b = int(len(log) * 0.6), int(len(log) * 0.8)
    return log.iloc[:a], log.iloc[a:b], log.iloc[b:]


def best_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Return the score limit with the best F1. Use validation data here, never test data."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def measure(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    """Compute the test metrics for one run."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, scores >= threshold, average="binary", zero_division=0
    )
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "auroc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
    }


def _train(name: str, seed: int, train: pd.DataFrame, max_train: int) -> Callable:
    """Train one model and return its score function."""
    if name == "random-forest":
        sample = train.sample(min(len(train), max_train), random_state=seed)
        forest = RandomForestClassifier(
            n_estimators=100, random_state=seed, n_jobs=-1, class_weight="balanced"
        ).fit(message_features(sample["message"]), sample["label"])
        return lambda messages: forest.predict_proba(message_features(messages))[:, 1]

    normal = train.loc[train["label"] == 0, "message"]
    if name == "isolation-forest":
        normal = normal.sample(min(len(normal), max_train), random_state=seed)
    # LSTM and Transformer need neighbouring lines, so they choose their own sample.
    return create_detector(name, seed).fit(normal).score


def evaluate(
    log: pd.DataFrame, seeds: tuple[int, ...] = (0, 1, 2), max_train: int = 200_000
) -> list[dict]:
    """Run every detector once per seed and return one result per run.

    Random Forest is the supervised reference: it is the only model that learns from
    alert lines. The other detectors train on normal lines only.
    """
    if "label" not in log:
        raise ValueError("Evaluation needs a log with labels, such as BGL")
    train, validation, test = split_by_time(log)
    for name, part in (("train", train), ("validation", validation), ("test", test)):
        if part["label"].nunique() < 2:
            raise ValueError(f"The {name} part needs both normal and alert lines")
        logger.info("%s: %d lines, %.2f%% alerts", name, len(part), 100 * part["label"].mean())

    results = []
    for name in (*DETECTORS, "random-forest"):
        for seed in seeds:
            start = time.perf_counter()
            score = _train(name, seed, train, max_train)
            train_seconds = time.perf_counter() - start
            threshold = best_threshold(validation["label"].to_numpy(), score(validation["message"]))
            start = time.perf_counter()
            test_scores = score(test["message"])
            test_seconds = time.perf_counter() - start
            results.append(
                {
                    "detector": name,
                    "seed": seed,
                    **measure(test["label"].to_numpy(), test_scores, threshold),
                    "train_seconds": train_seconds,
                    "test_seconds": test_seconds,
                }
            )
            logger.info("%s", results[-1])
    return results


def summarise(results: list[dict]) -> pd.DataFrame:
    """Average the runs of each detector and show how much F1 changes between seeds."""
    groups = pd.DataFrame(results).groupby("detector", sort=False)
    table = groups.mean().drop(columns="seed")
    table.insert(3, "f1_std", groups["f1"].std(ddof=0))
    return table
