"""Benchmark of the goals (Common Baseline §3 protocol, §7 parameter sets) -> results/search.csv.

Goal 1: 200 warm-up queries, then the first 1,000 test queries x 3 (k = 10 and 100), recall@k.
Goals 2-7, 10, 11: their parameter set once as warm-up, then 3 times. Query time = mean of one
call, measured by the client around the whole call; db_* columns = time inside the database container.

    docker compose run --rm benchmark cohere-small-100k
    docker compose run --rm benchmark cohere-small-100k --goals 1,2,5
    docker compose run --rm benchmark cohere-small-100k --sweep 16,32,64,128     # HNSW only: ef sweep of goal 1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wvbench import benchmark, settings  # noqa: E402
from wvbench.cliargs import main  # noqa: E402


def _ints(s: str | None) -> list[int] | None:
    return [int(x) for x in s.split(",") if x.strip()] if s else None


def run() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", nargs="?", default=settings.default_dataset())
    p.add_argument("--goals", help="comma-separated goals (default: all: 1,2,3,4,5,6,7,10,11)")
    p.add_argument("--k", help="comma-separated k values (default: 10,100)")
    p.add_argument("--queries", type=int, default=1000, help="goal 1: number of test queries (default 1000)")
    p.add_argument("--warmup", type=int, default=200, help="goal 1: warm-up queries (default 200)")
    p.add_argument("--passes", type=int, default=3, help="timed passes (default 3)")
    p.add_argument("--sweep", help="HNSW only: comma-separated ef values for goal 1")
    p.add_argument("--full-check", action="store_true",
                   help="goal 1: also check the recall of the whole test set (not timed)")
    args = p.parse_args()
    if not args.dataset:
        p.error("dataset is required (argument or $WVB_DATASET)")
    goals = tuple(_ints(args.goals) or benchmark.ALL_GOALS)
    unknown = set(goals) - set(benchmark.ALL_GOALS)
    if unknown:
        p.error(f"unknown goals {sorted(unknown)}; known: {benchmark.ALL_GOALS}")
    benchmark.run(args.dataset, goals=goals, ks=_ints(args.k), n_queries=args.queries, warmup=args.warmup,
                  passes=args.passes, sweep=_ints(args.sweep), full_check=args.full_check)


if __name__ == "__main__":
    main(run)
