"""Turn log files into a table with the columns timestamp, message and (for BGL) label."""

from __future__ import annotations

import re
from itertools import islice
from pathlib import Path

import pandas as pd

# Each pattern splits a line into a time and a message.
_TIME_PATTERNS = [
    # 2025-08-12 15:01:22,123 - message   or   2025-08-12T15:01:22Z message
    re.compile(
        r"^(?P<ts>\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[.,]\d{1,9})?(?:Z|[+-]\d{2}:\d{2})?)"
        r"(?:\s*[-:]\s*|\s+|$)(?P<msg>.*)$"
    ),
    # 12/08/2025 15:01:22 - message
    re.compile(
        r"^(?P<ts>\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\s+\d{2}:\d{2}:\d{2})"
        r"(?:\s*[-:]\s*|\s+|$)(?P<msg>.*)$"
    ),
    # Aug 12 15:01:22 host app: message (syslog, has no year)
    re.compile(r"^(?P<ts>[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})\s+(?P<msg>.*)$"),
    # 081109 203615 148 INFO ... (HDFS)
    re.compile(r"^(?P<ts>\d{6} \d{6}) (?P<msg>.*)$"),
]
_BGL_LINE = re.compile(r"^\S+ \d{9,10} \d{4}\.\d{2}\.\d{2} \S+ \d{4}(?:-\d{2}){3}\.\d{2}\.\d{2}")

_TIME_COLUMNS = ("timestamp", "time", "date", "datetime", "logtime")
_MESSAGE_COLUMNS = ("message", "msg", "text", "log", "content", "event")


def load_log(path: str | Path, max_lines: int | None = None) -> pd.DataFrame:
    """Load a .csv, .log or .txt file. BGL files are recognised automatically."""
    file = Path(path)
    if not file.is_file():
        raise FileNotFoundError(f"Log file not found: {file}")
    suffix = file.suffix.lower()
    if suffix == ".csv":
        return _load_csv(file, max_lines)
    if suffix not in (".log", ".txt"):
        raise ValueError(f"Unsupported file type '{suffix}'. Use .csv, .log or .txt.")

    with file.open(encoding="utf-8", errors="replace") as stream:
        first_line = next((line for line in stream if line.strip()), "")
    if _BGL_LINE.match(first_line):
        return _load_bgl(file, max_lines)
    return parse_text_log(file, max_lines=max_lines)


def parse_text_log(
    path: str | Path, join_continuations: bool = True, max_lines: int | None = None
) -> pd.DataFrame:
    """Parse a plain text log.

    A line without a time usually belongs to the entry above it (a stack trace, for
    example), so it is joined to that entry unless join_continuations is False.
    """
    times: list[str | None] = []
    messages: list[list[str]] = []
    with Path(path).open(encoding="utf-8", errors="replace") as stream:
        for raw in islice(stream, max_lines):
            line = raw.rstrip("\r\n")
            match = next((m for p in _TIME_PATTERNS if (m := p.match(line))), None)
            if match:
                times.append(match["ts"])
                messages.append([match["msg"]])
            elif join_continuations and times and times[-1] is not None:
                messages[-1].append(line)
            elif line.strip():
                times.append(None)
                messages.append([line.strip()])
    return pd.DataFrame(
        {
            "timestamp": _to_datetime(pd.Series(times, dtype=object)),
            "message": pd.Series(["\n".join(m).strip() for m in messages], dtype=object),
        }
    )


def _to_datetime(values: pd.Series) -> pd.Series:
    """Convert mixed time formats to UTC. Times that cannot be read become NaT."""
    text = values.astype("string").str.replace(",", ".", regex=False)
    is_hdfs = text.str.fullmatch(r"\d{6} \d{6}").fillna(False).astype(bool)
    hdfs = pd.to_datetime(text.where(is_hdfs), format="%y%m%d %H%M%S", errors="coerce", utc=True)
    other = pd.to_datetime(text.mask(is_hdfs), format="mixed", errors="coerce", utc=True)
    return hdfs.fillna(other)


def _load_csv(file: Path, max_lines: int | None) -> pd.DataFrame:
    try:
        table = pd.read_csv(file, nrows=max_lines)
        if len(table.columns) == 1 and ";" in str(table.columns[0]):
            table = pd.read_csv(file, sep=";", nrows=max_lines)
    except pd.errors.ParserError:
        table = pd.read_csv(file, sep=";", nrows=max_lines)

    names = {str(column).lower(): column for column in table.columns}
    time = next((names[c] for c in _TIME_COLUMNS if c in names), None)
    message = next((names[c] for c in _MESSAGE_COLUMNS if c in names), None)
    if message is not None:
        messages = table[message].fillna("").astype(str)
    else:
        messages = table.astype(str).agg(" ".join, axis=1)
    times = table[time] if time is not None else pd.Series(None, index=table.index, dtype=object)
    return pd.DataFrame({"timestamp": _to_datetime(times), "message": messages})


def _load_bgl(file: Path, max_lines: int | None) -> pd.DataFrame:
    """Read a BGL file.

    The first column is the answer ("-" means normal), so it must never become part of
    the message. Otherwise a detector could simply read the answer.
    """
    labels, times, messages = [], [], []
    with file.open(encoding="utf-8", errors="replace") as stream:
        for line in islice(stream, max_lines):
            # label, unix time, date, node, full time, node, type, rest
            parts = line.rstrip("\r\n").split(" ", 7)
            if len(parts) < 8:
                continue
            labels.append(int(parts[0] != "-"))
            times.append(int(parts[1]))
            messages.append(parts[7])
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(times, unit="s", utc=True),
            "message": messages,
            "label": labels,
        }
    )
