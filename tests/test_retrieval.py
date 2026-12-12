"""Tests for finding notes (retrieval) and building the LLM prompt."""

from pathlib import Path

import pytest

from conftest import REPO, fake_embed
from loganalyzer.assistant import LocalLLM, build_prompt
from loganalyzer.retrieval import Note, Retriever, load_embedder, load_notes


@pytest.fixture
def notes() -> list[Note]:
    return load_notes(REPO / "knowledge")


def test_knowledge_notes_load(notes):
    assert len(notes) >= 3
    assert all(note.title and note.text for note in notes)
    assert {note.source for note in notes} >= {"network.md"}


def test_notes_split_at_headings(tmp_path):
    (tmp_path / "a.md").write_text("# Title\n\n## First\none\n\n## Second\ntwo\n", "utf-8")
    assert load_notes(tmp_path) == [Note("a.md", "First", "one"), Note("a.md", "Second", "two")]


def test_empty_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_notes(tmp_path)


def test_missing_embedder_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_embedder"):
        load_embedder(tmp_path / "missing")


def test_search_finds_the_matching_note(notes):
    matches = Retriever(notes, fake_embed).search("network link failed, packet loss", top_k=2)
    assert len(matches) == 2
    assert matches[0][0].title == "Network link failures"
    assert matches[0][1] >= matches[1][1]


def test_similarity_is_cosine():
    retriever = Retriever([Note("x.md", "disk", "disk full")], fake_embed)
    _, similarity = retriever.search("disk full disk")[0]
    assert similarity == pytest.approx(1.0)


def test_prompt_contains_everything():
    prompt = build_prompt("Why did it fail?", [Note("n.md", "Disk", "Check space.")], ["x" * 1000])
    assert "[Disk] Check space." in prompt
    assert "Question: Why did it fail?" in prompt
    # Long log lines are cut so the prompt fits into the model.
    assert "x" * 500 in prompt and "x" * 501 not in prompt


def test_prompt_without_log_lines():
    assert "Unusual log lines" not in build_prompt("q", [], [])


def test_missing_model_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_model"):
        LocalLLM(Path(tmp_path / "missing.gguf"))
