"""Tests for settings and for the safe download helper."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

from loganalyzer.config import load_config
from loganalyzer.download import download
from loganalyzer.evaluation import best_threshold, measure, split_by_time


@pytest.fixture(autouse=True)
def no_env(monkeypatch):
    for key in ("DATA_DIR", "MODEL_PATH", "EMBEDDER_PATH", "KNOWLEDGE_DIR", "THREADS"):
        monkeypatch.delenv(f"LOGANALYZER_{key}", raising=False)


def test_defaults_without_file(tmp_path):
    config = load_config(tmp_path / "missing.yaml")
    assert config.knowledge_dir == Path("knowledge")
    assert config.threads is None
    assert "~" not in str(config.data_dir)


def test_yaml_then_environment(tmp_path, monkeypatch):
    file = tmp_path / "config.yaml"
    file.write_text("data_dir: /from/yaml\nthreads: 2\n", encoding="utf-8")
    assert load_config(file).data_dir == Path("/from/yaml")
    monkeypatch.setenv("LOGANALYZER_DATA_DIR", "/from/env")
    monkeypatch.setenv("LOGANALYZER_THREADS", "8")
    config = load_config(file)
    assert config.data_dir == Path("/from/env")
    assert config.threads == 8


def test_unknown_setting(tmp_path):
    file = tmp_path / "config.yaml"
    file.write_text("modle_path: typo\n", encoding="utf-8")
    with pytest.raises(ValueError, match="modle_path"):
        load_config(file)


def test_download_checks_the_hash(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"hello")
    good = hashlib.sha256(b"hello").hexdigest()
    target = tmp_path / "out" / "file.bin"

    download(source.as_uri(), target, good)
    assert target.read_bytes() == b"hello"

    with pytest.raises(ValueError, match="Wrong sha256"):
        download(source.as_uri(), tmp_path / "bad.bin", "0" * 64)
    # Neither the broken file nor its ".part" file may stay behind.
    assert not (tmp_path / "bad.bin").exists()
    assert not (tmp_path / "bad.bin.part").exists()


def test_split_by_time_keeps_order():
    import pandas as pd

    train, validation, test = split_by_time(pd.DataFrame({"x": range(10)}))
    assert (train["x"].tolist(), validation["x"].tolist(), test["x"].tolist()) == (
        list(range(6)),
        [6, 7],
        [8, 9],
    )


def test_threshold_and_metrics():
    labels = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    threshold = best_threshold(labels, scores)
    assert 0.3 < threshold <= 0.8
    result = measure(labels, scores, threshold)
    assert result["precision"] == result["recall"] == result["f1"] == 1.0
    assert result["auroc"] == 1.0
