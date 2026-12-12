"""Download a file safely: check its fingerprint before accepting it."""

from __future__ import annotations

import hashlib
import logging
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)
_CHUNK = 1024 * 1024


def file_hash(path: Path, algorithm: str) -> str:
    """Return the hash (fingerprint) of a file, reading it in small pieces."""
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, target: Path, expected_hash: str, algorithm: str = "sha256") -> Path:
    """Download url to target, unless a correct copy is already there.

    The data goes to a temporary ".part" file first. It only gets its real name
    after the hash matches, so a broken download is never used by mistake.
    """
    if target.is_file() and file_hash(target, algorithm) == expected_hash:
        logger.info("Already downloaded: %s", target)
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    logger.info("Downloading %s", url)
    try:
        with urllib.request.urlopen(url, timeout=60) as response, part.open("wb") as out:
            total = int(response.headers.get("Content-Length") or 0)
            done, next_report = 0, 10
            while chunk := response.read(_CHUNK):
                out.write(chunk)
                done += len(chunk)
                if total and done * 100 // total >= next_report:
                    logger.info("%d%%", done * 100 // total)
                    next_report = done * 100 // total // 10 * 10 + 10
        actual = file_hash(part, algorithm)
        if actual != expected_hash:
            raise ValueError(f"Wrong {algorithm} for {url}: expected {expected_hash}, got {actual}")
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
    return target
