"""Wait step: until the data can be searched (HNSW: until the graph is built); records times and sizes.

    docker compose run --rm populate python scripts/index.py glove-200-angular
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wvbench import cliargs, pipeline  # noqa: E402


def run() -> None:
    args = cliargs.parse(cliargs.parser(__doc__))
    with pipeline.Run(cliargs.resolved(args)) as run_:
        pipeline.step_index(run_)


if __name__ == "__main__":
    cliargs.main(run)
