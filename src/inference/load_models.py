"""Download of the GLOBIO model weights from Zenodo.

Nothing is downloaded at import time. Run `python -m inference.load_models`
(from `src/`) to fetch all the weights, or let GlobioPredictor download the
missing file on first use.
"""
import logging
from pathlib import Path
from typing import Iterable

from zenodo_get import download

logger = logging.getLogger(__name__)

WEIGHTS_DOI = "10.5281/zenodo.24165609"
WEIGHTS_DIR = Path(__file__).parent / "models" / "weights"


def download_weights(files: Iterable[str] | None = None,
                     output_dir: Path = WEIGHTS_DIR, force: bool = False) -> list[Path]:
    """Download the given weight files (all of the record if None) into `output_dir`.
    Files already present are skipped unless `force` is True."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if files is None:
        logger.info("Downloading all weights from %s into %s", WEIGHTS_DOI, output_dir)
        download(WEIGHTS_DOI, output_dir=output_dir)
        return sorted(output_dir.glob("*.pt"))

    paths = [output_dir / f for f in files]
    missing = [p.name for p in paths if force or not p.exists()]
    if missing:
        logger.info("Downloading %s from %s into %s", missing, WEIGHTS_DOI, output_dir)
        download(WEIGHTS_DOI, output_dir=output_dir, file_glob=tuple(missing))
        still_missing = [p.name for p in paths if not p.exists()]
        if still_missing:
            raise FileNotFoundError(f"{still_missing} not found in Zenodo record {WEIGHTS_DOI}")
    return paths


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    download_weights()
