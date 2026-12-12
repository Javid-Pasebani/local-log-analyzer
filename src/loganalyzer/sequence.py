"""LSTM and Transformer detectors.

Both learn which kind of line usually comes next. A line that the model did not expect
gets a high score ("surprise").
"""

from __future__ import annotations

import logging
from collections import Counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from loganalyzer.features import to_template

logger = logging.getLogger(__name__)
_START, _UNKNOWN = 0, 1  # ids for "before the first line" and "template not in the vocabulary"
_UNKNOWN_SCORE = 100.0  # higher than any normal surprise value


class _NextLineModel(nn.Module):
    """Read the ids of the last few lines and predict the id of the next line."""

    def __init__(self, kind: str, vocab_size: int, context: int, width: int = 64) -> None:
        super().__init__()
        self.kind = kind
        self.embed = nn.Embedding(vocab_size, width)
        if kind == "lstm":
            self.body = nn.LSTM(width, width, batch_first=True)
        else:
            # A Transformer does not know the order of its input, so we add positions.
            self.position = nn.Parameter(torch.randn(context, width) * 0.02)
            layer = nn.TransformerEncoderLayer(
                width, nhead=4, dim_feedforward=128, dropout=0.1, batch_first=True
            )
            self.body = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Linear(width, vocab_size)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(ids)
        x = self.body(x)[0] if self.kind == "lstm" else self.body(x + self.position)
        return self.head(x[:, -1])


class SequenceDetector:
    """Train on (mostly) normal logs, then score how surprising each line is."""

    def __init__(
        self,
        kind: str,
        seed: int = 42,
        context: int = 10,
        epochs: int = 3,
        max_vocab: int = 1000,
        max_train_windows: int = 200_000,
        batch_size: int = 256,
    ) -> None:
        if kind not in ("lstm", "transformer"):
            raise ValueError("kind must be 'lstm' or 'transformer'")
        self.kind, self.seed, self.context, self.epochs = kind, seed, context, epochs
        self.max_vocab, self.max_train_windows = max_vocab, max_train_windows
        self.batch_size = batch_size
        self._vocab: dict[str, int] = {}
        self._model: _NextLineModel | None = None

    def _ids(self, templates: list[str]) -> np.ndarray:
        return np.array([self._vocab.get(t, _UNKNOWN) for t in templates], dtype=np.int64)

    def _windows(self, ids: np.ndarray) -> np.ndarray:
        """Row i holds the lines before line i, and line i itself in the last column."""
        padded = np.concatenate([np.full(self.context, _START, dtype=np.int64), ids])
        return np.lib.stride_tricks.sliding_window_view(padded, self.context + 1)

    def fit(self, messages: pd.Series) -> SequenceDetector:
        """Train the model to predict the next line."""
        if len(messages) == 0:
            raise ValueError("Cannot train on an empty log")
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        templates = [to_template(str(m)) for m in messages]
        # Templates seen only once stay "unknown". This teaches the model that
        # unknown lines are possible but rare.
        common = [t for t, n in Counter(templates).most_common(self.max_vocab) if n > 1]
        self._vocab = {t: i for i, t in enumerate(common, start=2)}

        windows = self._windows(self._ids(templates))
        self._model = _NextLineModel(self.kind, len(self._vocab) + 2, self.context)
        optimizer = torch.optim.Adam(self._model.parameters(), lr=1e-3)
        loss_function = nn.CrossEntropyLoss()

        count = min(len(windows), self.max_train_windows)
        chosen = rng.choice(len(windows), count, replace=False)
        self._model.train()
        for epoch in range(self.epochs):
            rng.shuffle(chosen)
            total = 0.0
            for start in range(0, count, self.batch_size):
                batch = torch.from_numpy(windows[chosen[start : start + self.batch_size]])
                loss = loss_function(self._model(batch[:, :-1]), batch[:, -1])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item() * len(batch)
            logger.info("%s epoch %d: loss %.3f", self.kind, epoch + 1, total / count)
        return self

    def score(self, messages: pd.Series) -> np.ndarray:
        """Return the surprise of each line, given the lines before it."""
        if self._model is None:
            raise RuntimeError("Call fit() before score()")
        ids = self._ids([to_template(str(m)) for m in messages])
        windows = self._windows(ids)
        scores = np.empty(len(messages), dtype=np.float32)
        self._model.eval()
        with torch.inference_mode():
            for start in range(0, len(messages), 4096):
                batch = torch.from_numpy(windows[start : start + 4096].copy())
                surprise = nn.functional.cross_entropy(
                    self._model(batch[:, :-1]), batch[:, -1], reduction="none"
                )
                scores[start : start + len(batch)] = surprise.numpy()
        # Unknown lines often come in groups, so the model learns to expect them after each
        # other. A new kind of line must still count as unusual.
        scores[ids == _UNKNOWN] = _UNKNOWN_SCORE
        return scores
