"""db <goal> <params...>

Goals:
  1  KNN              db 1 <id> <k>                 k nearest neighbors of stored vector <id>
  2  Radius           db 2 <id> <radius>            all vectors within cosine distance <radius>
  4  K-means          db 4 <clusters> <iterations>  spherical K-means, stores cluster_id per vector
  5  Cluster          db 5 <id>                     cluster id of stored vector <id>
  6  Cluster KNN      db 6 <id> <k>                 k nearest neighbors inside the vector's cluster
  7  Distance         db 7 <id_a> <id_b>            cosine distance between two stored vectors
  8  Benchmark Query  db 8 <n_queries> <k>          Recall@k of first n queries against ground truth

The dataset comes from --dataset or $WVB_DATASET.
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

from wvbench import settings
from wvbench.cliargs import main as run_main
from wvbench.goals import (
    benchmark_query,
    cluster,
    cluster_knn,
    distance,
    kmeans,
    knn,
    radius,
)

GOALS = {
    1: ("KNN", knn.USAGE, knn.run),
    2: ("Radius", radius.USAGE, radius.run),
    4: ("K-means", kmeans.USAGE, kmeans.run),
    5: ("Cluster", cluster.USAGE, cluster.run),
    6: ("Cluster KNN", cluster_knn.USAGE, cluster_knn.run),
    7: ("Distance", distance.USAGE, distance.run),
    8: ("Benchmark Query", benchmark_query.USAGE, benchmark_query.run),
}


def format_and_print(result: Any) -> None:
    if result is None:
        return
    if isinstance(result, (int, str)):
        print(result)
    elif isinstance(result, float):
        print(f"{result:.6f}")
    elif isinstance(result, list):
        for item in result:
            if isinstance(item, tuple) and len(item) == 2:
                a, b = item
                if isinstance(b, float):
                    print(f"{a} {b:.6f}")
                else:
                    print(f"{a} {b}")
            else:
                print(item)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="db", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("goal", type=int, help="goal number")
    p.add_argument("params", nargs="*", help="goal parameters")
    p.add_argument("--dataset", default=settings.default_dataset(), help="dataset name (default: $WVB_DATASET)")
    args = p.parse_intermixed_args(argv)

    if args.goal not in GOALS:
        known = "; ".join(f"{n}: {name} ({usage})" for n, (name, usage, _) in GOALS.items())
        print(f"error: unknown goal {args.goal}. Known goals: {known}", file=sys.stderr)
        sys.exit(2)
    if not args.dataset:
        print("error: no dataset; pass --dataset or set WVB_DATASET", file=sys.stderr)
        sys.exit(2)

    _, _, fn = GOALS[args.goal]

    def go() -> None:
        res = fn(args.params, args.dataset)
        format_and_print(res)

    run_main(go)


if __name__ == "__main__":
    main()
