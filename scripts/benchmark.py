"""Search benchmark.

Protocol:
  1. 200 warm-up queries (ignored).
  2. 1,000 queries x 3 passes (3,000 timed queries) per accuracy setting and k.
  3. Measures Recall@k, p50/p95/p99 latency (ms), QPS, and 100 ms psutil RSS.
  4. Appends to results/search.csv and outputs the headline number (latency at lowest setting with Recall@10 >= 0.95).

Usage:
  python scripts/benchmark.py cohere-small-100k
  python scripts/benchmark.py cohere-small-100k --values 16,32,64,128,256
  python scripts/benchmark.py cohere-small-100k --k 10 --queries 1000
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wvbench import benchmark, cliargs  # noqa: E402


def run() -> None:
    p = cliargs.parser(__doc__)
    p.add_argument("--k", help="comma-separated k values, e.g. 10,100")
    p.add_argument("--values", help="comma-separated sweep values, e.g. 16,32,64,128,256")
    p.add_argument("--queries", type=int, default=1000, help="number of test queries (default: 1000)")
    p.add_argument("--warmup", type=int, default=200, help="number of warm-up queries (default: 200)")
    p.add_argument("--passes", type=int, default=3, help="number of passes over test queries (default: 3)")
    args = cliargs.parse(p)

    k_values = [int(x.strip()) for x in args.k.split(",") if x.strip()] if args.k else None
    sweep_values = [int(x.strip()) if x.strip().isdigit() else x.strip() for x in args.values.split(",") if x.strip()] if args.values else None

    r = cliargs.resolved(args)
    benchmark.run_benchmark(
        r,
        k_values=k_values,
        sweep_values=sweep_values,
        n_queries=args.queries,
        warmup_n=args.warmup,
        n_passes=args.passes,
    )


if __name__ == "__main__":
    cliargs.main(run)
