"""Download the small embedding model (about 90 MB) that finds matching notes."""

import logging

from sentence_transformers import SentenceTransformer

from loganalyzer.config import load_config

MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # Apache 2.0 licence
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"  # one fixed version
logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    path = load_config().embedder_path
    SentenceTransformer(MODEL, revision=REVISION, device="cpu").save(str(path))
    logger.info("Embedding model ready: %s", path)


if __name__ == "__main__":
    main()
