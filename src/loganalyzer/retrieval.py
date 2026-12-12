"""Find the troubleshooting notes that fit a question (the "R" in RAG)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# An embedder turns texts into vectors. Texts with a similar meaning get similar vectors.
Embedder = Callable[[list[str]], np.ndarray]


@dataclass(frozen=True)
class Note:
    """One section of a knowledge file."""

    source: str
    title: str
    text: str


def load_notes(folder: Path) -> list[Note]:
    """Split every Markdown file into notes. Each "## " heading starts a new note."""
    notes = []
    for file in sorted(folder.glob("*.md")):
        for section in ("\n" + file.read_text(encoding="utf-8")).split("\n## ")[1:]:
            title, _, text = section.partition("\n")
            notes.append(Note(file.name, title.strip(), text.strip()))
    if not notes:
        raise FileNotFoundError(f"No notes found in {folder}")
    return notes


def load_embedder(path: Path) -> Embedder:
    """Load the embedding model from disk. It never uses the network."""
    if not path.is_dir():
        raise FileNotFoundError(
            f"Embedding model not found: {path}\nRun: python scripts/download_embedder.py"
        )
    from sentence_transformers import SentenceTransformer  # slow to import

    model = SentenceTransformer(str(path), device="cpu", local_files_only=True)
    return lambda texts: model.encode(texts, show_progress_bar=False)


class Retriever:
    """Compare a question with all notes and return the closest ones."""

    def __init__(self, notes: list[Note], embed: Embedder) -> None:
        self._notes, self._embed = notes, embed
        self._vectors = self._unit_vectors([f"{n.title}\n{n.text}" for n in notes])

    def _unit_vectors(self, texts: list[str]) -> np.ndarray:
        vectors = np.asarray(self._embed(texts), dtype=np.float32)
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)

    def search(self, query: str, top_k: int = 3) -> list[tuple[Note, float]]:
        """Return the best notes with their cosine similarity (1.0 = same direction)."""
        similarity = self._vectors @ self._unit_vectors([query])[0]
        best = np.argsort(-similarity, kind="stable")[:top_k]
        return [(self._notes[i], float(similarity[i])) for i in best]
