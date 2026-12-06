"""Populate (Common Baseline §5): schema -> load -> wait until searchable -> check, then build.csv.

Runs on the client side: train.csv is read from /data in chunks of ~50,000 rows and sent
to Weaviate in the database container. Re-running it drops and recreates the collection.

    docker compose run --rm populate cohere-small-100k                    # flat (no index), client-side batches
    docker compose run --rm populate cohere-small-100k --ingest server    # Weaviate server-side batching
    docker compose run --rm populate cohere-small-100k --index hnsw       # extra experiment: HNSW index
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wvbench import cliargs, pipeline  # noqa: E402


def run() -> None:
    p = cliargs.parser(__doc__)
    cliargs.add_ingest(p)
    args = cliargs.parse(p)
    with pipeline.Run(cliargs.resolved(args)) as run_:
        pipeline.step_schema(run_)
        pipeline.step_load(run_)
        pipeline.step_index(run_)
        pipeline.step_check(run_)
        pipeline.finalize(run_)


if __name__ == "__main__":
    cliargs.main(run)
