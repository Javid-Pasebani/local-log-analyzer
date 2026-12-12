"""Download the public BGL log dataset (57 MB zip) and unpack BGL.log."""

import logging
import shutil
import zipfile

from loganalyzer.config import load_config
from loganalyzer.download import download

URL = "https://zenodo.org/api/records/8196385/files/BGL.zip/content"
MD5 = "4452953c470f2d95fcb32d5f6e733f7a"  # published by Zenodo
logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    data_dir = load_config().data_dir
    archive = download(URL, data_dir / "BGL.zip", MD5, algorithm="md5")

    target = data_dir / "BGL.log"
    part = data_dir / "BGL.log.part"
    with zipfile.ZipFile(archive) as bundle:
        info = bundle.getinfo("BGL.log")
        if not target.is_file() or target.stat().st_size != info.file_size:
            with bundle.open(info) as source, part.open("wb") as out:
                shutil.copyfileobj(source, out)
            part.replace(target)
    logger.info("Dataset ready: %s", target)


if __name__ == "__main__":
    main()
