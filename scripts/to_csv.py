"""TEMPORARY: download a dataset and convert it to CSV, to see how much space it takes as text.

No Weaviate involved. Output: /results/csv/<dataset>.csv (one row per train vector:
`id,v0,v1,...`), written in chunks, then prints the .hdf5 and .csv sizes.

    docker compose run --rm --no-deps benchmark python scripts/to_csv.py glove-200-cosine
    ... to_csv.py glove-200-cosine --limit 10000     # only the first 10000 rows
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from wvbench import dataset as ds, settings  # noqa: E402
from wvbench.cliargs import main  # noqa: E402
from wvbench.download import download  # noqa: E402


def run() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", nargs="?", default=settings.default_dataset())
    p.add_argument("--limit", type=int, default=0, help="convert only the first N rows (0 = all)")
    p.add_argument("--chunk", type=int, default=50_000)
    args = p.parse_args()
    if not args.dataset:
        p.error("dataset is required (argument or $WVB_DATASET)")

    path = ds.dataset_path(args.dataset)
    if not path.exists():
        path = download(args.dataset)
    info = ds.info(args.dataset)
    out = settings.RESULTS_DIR / "csv" / f"{args.dataset}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = min(info.rows, args.limit) if args.limit else info.rows

    done = 0
    with open(out, "w") as f:
        f.write("id," + ",".join(f"v{i}" for i in range(info.dim)) + "\n")
        for start, chunk in ds.iter_train(path, args.chunk):
            chunk = chunk[: rows - done]
            for i, vec in enumerate(chunk):
                f.write(f"{start + i}," + ",".join(np.format_float_positional(x, trim="-") for x in vec) + "\n")
            done += len(chunk)
            print(f"{done:,}/{rows:,} rows", flush=True)
            if done >= rows:
                break

    mb = lambda q: q.stat().st_size / 1e6  # noqa: E731
    print(f"{info.rows:,} x {info.dim}: hdf5 {mb(path):.1f} MB | csv ({done:,} rows) {mb(out):.1f} MB -> {out}")


if __name__ == "__main__":
    main(run)
