"""Shared test helpers. Nothing here needs the network, the LLM or the embedding model."""

from __future__ import annotations

import re
import zlib
from pathlib import Path

import numpy as np
import pytest

FIXTURES = Path(__file__).parent / "fixtures"
REPO = Path(__file__).parents[1]


def fake_embed(texts: list[str]) -> np.ndarray:
    """A tiny stand-in for the real embedding model.

    Each word adds 1 to one of 64 slots, so texts that share words get similar
    vectors. It is fast and gives the same result on every computer.
    """
    vectors = np.zeros((len(texts), 64), dtype=np.float32)
    for row, text in enumerate(texts):
        for word in re.findall(r"[a-z]+", text.lower()):
            vectors[row, zlib.crc32(word.encode()) % 64] += 1
    return vectors


@pytest.fixture
def sample_log() -> Path:
    """The synthetic BGL log: 500 lines, 20 of them alerts."""
    return FIXTURES / "sample_bgl.log"


@pytest.fixture
def write_log(tmp_path: Path):
    """Write text to a temporary log file and return its path."""

    def write(text: str, name: str = "test.log") -> Path:
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        return path

    return write
