"""Download step: fetch train.csv, test.csv, ground_truth.csv and manifest.json of a dataset
from Hugging Face (zuzaj/ADB) into /data/<dataset>/ and print the size and sha256 of train.csv.

Only needed locally: on the course server the files are already in ~ads/ADS.

    docker compose run --rm download cohere-small-100k
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse  # noqa: E402

from wvbench import settings  # noqa: E402
from wvbench.cliargs import main  # noqa: E402
from wvbench.download import download  # noqa: E402


def run() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", nargs="?", default=settings.default_dataset())
    args = p.parse_args()
    if not args.dataset:
        p.error("dataset is required (argument or $WVB_DATASET)")
    download(args.dataset)


if __name__ == "__main__":
    main(run)
