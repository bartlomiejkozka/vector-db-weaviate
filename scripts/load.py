"""Load step: insert all train vectors (chunks of ~50,000 rows). Requires the DDL step.

    docker compose run --rm populate python scripts/load.py glove-200-angular [--ingest server]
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
        pipeline.step_load(run_)


if __name__ == "__main__":
    cliargs.main(run)
