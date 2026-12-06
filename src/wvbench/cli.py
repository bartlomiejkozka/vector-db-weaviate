"""db <goal> <params...>   (Common Baseline §6/§7)

Goals:
  1   Ground-truth check   db 1 <n_queries> <k>          recall@k of the first n test queries
  2   KNN                  db 2 <id> <k>                 k nearest neighbors of a stored vector
  3   KNN of each member   db 3 <ids> <k>                k nearest neighbors of every member of a set
  4   KNN of a set         db 4 <ids> <k>                k nearest neighbors of the set, k in total
  5   Sphere               db 5 <id> <radius>            all vectors within the radius (at most 100)
  6   Union of spheres     db 6 <ids> <radius>           number of vectors within the radius of any member
  7   Midpoint KNN         db 7 <id_a> <id_b> <k>        k nearest neighbors of the midpoint of two vectors
  10  Donut                db 10 <id> <r_min> <r_max>    all vectors with r_min <= distance <= r_max (at most 100)
  11  Batch analytics      db 11 <ids> <radius>          count mean median stddev variance of the distances

<ids> is a comma-separated list without spaces, e.g. 0,10000,20000. Distances are cosine
distances (0..2). Results go to stdout ("id distance", nearest first); --time adds the
latency to stderr. Exit code: 0 ok, 2 invalid parameters, 1 any other failure.

The dataset comes from --dataset or $WVB_DATASET; the server from $WVB_SERVER_URL.
"""

from __future__ import annotations

import argparse
import sys

from wvbench import dataset as ds
from wvbench import metrics, settings
from wvbench.cliargs import main as run_main
from wvbench.client import goal1
from wvbench.client.api import Api
from wvbench.queries import GOALS


def _latency(label: str, client_ms: list[float], db_ms: list[float]) -> None:
    c = metrics.latency_stats(client_ms)
    d = metrics.latency_stats(db_ms)
    print(f"{label}: n={len(client_ms)} | client mean {c['mean_ms']:.3f} ms p50 {c['p50_ms']:.3f} "
          f"p99 {c['p99_ms']:.3f} | db mean {d['mean_ms']:.3f} ms p50 {d['p50_ms']:.3f}", file=sys.stderr)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="db", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("goal", type=int, help="goal number")
    p.add_argument("params", nargs="*", help="goal parameters")
    p.add_argument("--dataset", default=settings.default_dataset(), help="dataset name (default: $WVB_DATASET)")
    p.add_argument("--time", type=int, nargs="?", const=3, default=0, metavar="N",
                   help="also time the call: 1 warm-up + N timed repeats (default N=3), latency to stderr")
    args = p.parse_intermixed_args(argv)

    if args.goal != 1 and args.goal not in GOALS:
        known = "; ".join(f"{n}: {usage}" for n, (_, usage, _) in GOALS.items())
        print(f"error: unknown goal {args.goal}. Known goals: 1: {goal1.USAGE}; {known}", file=sys.stderr)
        sys.exit(2)
    if not args.dataset:
        print("error: no dataset; pass --dataset or set WVB_DATASET", file=sys.stderr)
        sys.exit(2)

    def go() -> None:
        with Api() as api:
            api.wait_ready(timeout_s=60)
            if args.goal == 1:
                info = ds.info(args.dataset)
                n, k = goal1.parse(args.params, info)
                data = goal1.load(info, n, k)
                res = goal1.run(api, info, data, n, k, passes=max(1, args.time),
                                warmup=min(200, n) if args.time else 0)
                print(f"{res.recall:.6f}")
                print(f"recall@{k} over {res.n} queries: {res.recall:.6f}", file=sys.stderr)
                if args.time:
                    _latency("query time", res.client_ms, res.db_ms)
                return

            ans, _ = api.goal(args.dataset, args.goal, args.params)
            for line in ans["lines"]:
                print(line)
            if args.time:
                client_ms, db_ms = [], []
                for _ in range(args.time):
                    a, t = api.goal(args.dataset, args.goal, args.params)
                    client_ms.append(t)
                    db_ms.append(float(a["db_ms"]))
                _latency("call time", client_ms, db_ms)

    run_main(go)


if __name__ == "__main__":
    main()
