"""Download the quantised Llama 3.1 8B model (4.9 GB) to the configured path."""

import argparse
import logging

from loganalyzer.config import load_config
from loganalyzer.download import download

# The URL names one fixed commit, so everybody gets exactly the same file.
URL = (
    "https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/"
    "bf5b95e96dac0462e2a09145ec66cae9a3f12067/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
)
SHA256 = "7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c"
LICENCE = "https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/LICENSE"
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--accept-license",
        action="store_true",
        help=f"confirm that you accept the Llama 3.1 Community License: {LICENCE}",
    )
    if not parser.parse_args().accept_license:
        parser.error(f"read {LICENCE} and run again with --accept-license")

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    path = download(URL, load_config().model_path, SHA256)
    logger.info("Model ready: %s", path)


if __name__ == "__main__":
    main()
