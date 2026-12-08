"""Download raw international match data from GitHub."""

from pathlib import Path

import httpx

from wc_predictor.config import settings

# Public dataset: all FIFA-recognized international "A" matches since 1872
RESULTS_URL = (
    "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
)


def download_file(url: str, dest: Path) -> Path:
    """Stream a URL to ``dest``, creating parent directories as needed."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        response = client.get(url)
        response.raise_for_status()
        dest.write_bytes(response.content)
    return dest


def download_results(force: bool = False) -> Path:
    """Download the main results CSV to ``data/raw/results.csv``.

    Skips download if the file already exists unless ``force=True``.
    """
    dest = settings.raw_data_dir / "results.csv"
    if dest.exists() and not force:
        return dest
    return download_file(RESULTS_URL, dest)
