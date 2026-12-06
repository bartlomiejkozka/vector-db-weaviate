"""Goal 1 - check against the ground truth: db 1 <n_queries> <k>

The client reads the first n test queries (test.csv) and their true neighbors
(ground_truth.csv) from /data, sends each query vector to the database (one call per
query), and computes recall@k. A returned id that is not a true neighbor still counts
when its distance equals the distance of the true neighbor of the same rank within
1e-5 (ties, Common Baseline §3). With the flat index (exact search) recall must be ~1.0.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from wvbench import dataset as ds, metrics
from wvbench.client.api import Api
from wvbench.queries import GoalError

USAGE = "db 1 <n_queries> <k>"


@dataclass
class Goal1Data:
    queries: np.ndarray
    gt_ids: np.ndarray
    gt_dists: np.ndarray


@dataclass
class Goal1Result:
    n: int
    k: int
    recall: float
    client_ms: list[float] = field(default_factory=list)
    db_ms: list[float] = field(default_factory=list)
    returned: int = 0


def parse(params: list[str], info: ds.DatasetInfo) -> tuple[int, int]:
    if len(params) != 2:
        raise GoalError(f"usage: {USAGE}")
    try:
        n, k = int(params[0]), int(params[1])
    except ValueError as e:
        raise GoalError(f"usage: {USAGE} (integers expected)") from e
    n_max = info.n_queries or n
    if not 1 <= n <= n_max:
        raise GoalError(f"n_queries must be between 1 and {n_max}")
    max_k = min(100, info.gt_k or 100)
    if not 1 <= k <= max_k:
        raise GoalError(f"k must be between 1 and {max_k}")
    return n, k


def load(info: ds.DatasetInfo, n: int, max_k: int) -> Goal1Data:
    q = ds.queries(info.path, n=n)
    gt_ids, gt_dists = ds.ground_truth_with_distances(info.path, n_queries=len(q), max_k=max_k)
    return Goal1Data(q, gt_ids, gt_dists)


def run(api: Api, info: ds.DatasetInfo, data: Goal1Data, n: int, k: int,
        passes: int = 1, warmup: int = 0) -> Goal1Result:
    """warmup queries (ignored), then the first n queries `passes` times.
    Recall is taken from the first pass (exact search gives the same answer every time)."""
    n = min(n, len(data.queries))
    for i in range(min(warmup, len(data.queries))):
        api.search(info.name, data.queries[i], k)
    client_ms: list[float] = []
    db_ms: list[float] = []
    recalls: list[float] = []
    returned = 0
    for p in range(passes):
        for i in range(n):
            ans, ms = api.search(info.name, data.queries[i], k)
            client_ms.append(ms)
            db_ms.append(float(ans["db_ms"]))
            if p == 0:
                returned += len(ans["ids"])
                recalls.append(metrics.recall_at_k(ans["ids"], ans["dists"], data.gt_ids[i], data.gt_dists[i], k))
    return Goal1Result(n, k, float(np.mean(recalls)) if recalls else float("nan"), client_ms, db_ms, returned)
