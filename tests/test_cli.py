"""Tests for the command line tool. The LLM and the embedding model are replaced by fakes."""

import json

import pytest

from conftest import REPO, fake_embed
from loganalyzer import cli


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Run each test in an empty folder, with settings that point into the repo."""
    monkeypatch.chdir(tmp_path)
    for key in ("DATA_DIR", "MODEL_PATH", "EMBEDDER_PATH", "THREADS"):
        monkeypatch.delenv(f"LOGANALYZER_{key}", raising=False)
    monkeypatch.setenv("LOGANALYZER_KNOWLEDGE_DIR", str(REPO / "knowledge"))
    monkeypatch.setattr(cli, "load_embedder", lambda path: fake_embed)


class FakeLLM:
    """Remembers the prompt and returns a fixed answer, like a very fast LLM."""

    prompts: list[str] = []

    def __init__(self, model_path, threads=None):
        pass

    def ask(self, prompt):
        FakeLLM.prompts.append(prompt)
        return "Likely cause: a broken network cable."


def test_detect(sample_log, capsys):
    assert cli.main(["detect", str(sample_log), "--limit", "3"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].endswith("of 500 entries look unusual (isolation-forest)")
    assert len(lines) == 4


def test_detect_saves_csv(sample_log, tmp_path):
    output = tmp_path / "found.csv"
    assert cli.main(["detect", str(sample_log), "--output", str(output)]) == 0
    assert output.read_text(encoding="utf-8").startswith("row,timestamp,message,label,score")


def test_detect_missing_file(capsys):
    assert cli.main(["detect", "missing.log"]) == 1
    assert "Log file not found" in capsys.readouterr().err


def test_detect_empty_file(tmp_path, capsys):
    (tmp_path / "empty.log").write_text("", encoding="utf-8")
    assert cli.main(["detect", "empty.log"]) == 1
    assert "empty" in capsys.readouterr().err


def test_ask_without_llm(capsys):
    assert cli.main(["ask", "Why did the network link fail?", "--no-llm"]) == 0
    output = capsys.readouterr().out
    assert output.startswith("Notes used:")
    assert "Network link failures" in output


def test_ask_with_llm(sample_log, monkeypatch, capsys):
    monkeypatch.setattr(cli, "LocalLLM", FakeLLM)
    FakeLLM.prompts.clear()
    assert cli.main(["ask", "What went wrong?", "--log", str(sample_log)]) == 0
    assert "broken network cable" in capsys.readouterr().out
    prompt = FakeLLM.prompts[0]
    assert "Question: What went wrong?" in prompt
    assert "Unusual log lines:" in prompt and "FATAL" in prompt


def test_ask_with_missing_model(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("LOGANALYZER_MODEL_PATH", str(tmp_path / "missing.gguf"))
    assert cli.main(["ask", "Why?"]) == 1
    assert "Model not found" in capsys.readouterr().err


def test_evaluate_needs_labels(write_log, capsys):
    path = write_log("2025-08-12 15:01:22 - INFO one\n")
    assert cli.main(["evaluate", str(path)]) == 1
    assert "labels" in capsys.readouterr().err


@pytest.mark.slow
def test_evaluate_on_sample(sample_log, tmp_path, monkeypatch):
    from loganalyzer import evaluation

    # One seed instead of three keeps the test short.
    original = evaluation.evaluate
    monkeypatch.setattr(evaluation, "evaluate", lambda log: original(log, seeds=(0,)))
    output = tmp_path / "results.json"
    assert cli.main(["evaluate", str(sample_log), "--output", str(output)]) == 0
    results = json.loads(output.read_text(encoding="utf-8"))
    names = {result["detector"] for result in results}
    assert names == {"isolation-forest", "lstm", "transformer", "random-forest"}
    assert all(0 <= result["f1"] <= 1 for result in results)
