"""Read settings from config.yaml, with environment variables taking priority."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

_CACHE = "~/.cache/loganalyzer"
_DEFAULTS = {
    "data_dir": f"{_CACHE}/data",
    "model_path": f"{_CACHE}/models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
    "embedder_path": f"{_CACHE}/models/all-MiniLM-L6-v2",
    "knowledge_dir": "knowledge",
    "threads": None,
}


@dataclass(frozen=True)
class Config:
    """Where files live, and how many CPU threads the LLM may use (None = automatic)."""

    data_dir: Path
    model_path: Path
    embedder_path: Path
    knowledge_dir: Path
    threads: int | None


def load_config(path: str | Path = "config.yaml") -> Config:
    """Load settings. Priority: environment variable, then YAML file, then default."""
    file = Path(path)
    from_yaml = yaml.safe_load(file.read_text(encoding="utf-8")) if file.is_file() else None
    values = {**_DEFAULTS, **(from_yaml or {})}

    unknown = set(values) - set(_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown setting in {file}: {', '.join(sorted(unknown))}")

    for key in _DEFAULTS:
        values[key] = os.environ.get(f"LOGANALYZER_{key.upper()}") or values[key]
    threads = values.pop("threads")
    paths = {key: Path(value).expanduser() for key, value in values.items()}
    return Config(**paths, threads=int(threads) if threads else None)
