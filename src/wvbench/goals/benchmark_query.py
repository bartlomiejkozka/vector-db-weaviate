"""Goal 8 - Benchmark query: db 8 <n_queries> <k>

Runs the first n test queries against the database and computes Recall@k against ground_truth.csv.
Measured with n_queries = 1000 and k = 10 and 100.
"""

from __future__ import annotations

import sys
import numpy as np

from wvbench import dataset as ds
from wvbench.settings import ConfigError, ProfileConfig

USAGE = "db 8 <n_queries> <k>"


def run(params: list[str], dataset_name: str) -> float:
    if len(params) < 1 or len(params) > 2:
        raise ConfigError(f"usage: {USAGE}")
    try:
        n_queries = int(params[0])
        k = int(params[1]) if len(params) >= 2 else 10
    except ValueError as e:
        raise ConfigError(f"usage: {USAGE} (integers expected)") from e
    if n_queries < 1:
        raise ConfigError("n_queries must be >= 1")
    if k < 1 or k > 100:
        raise ConfigError("k must be between 1 and 100")

    info = ds.info(dataset_name)
    vector_name = ProfileConfig().raw.get("schema", {}).get("vector_name", "vector")

    # Load test queries and ground truth
    test_vecs = ds.queries(info.path, n=n_queries)
    actual_n = len(test_vecs)
    if actual_n == 0:
        raise ConfigError(f"no test queries found in {info.path}")

    gt = ds.ground_truth(info.path, n_queries=actual_n, max_k=k)

    from wvbench import client as wclient
    client = wclient.connect(wait_s=10)
    try:
        if not client.collections.exists(info.collection):
            raise ConfigError(f"collection {info.collection} does not exist; load {dataset_name} first")
        coll = client.collections.use(info.collection)

        overlaps = []
        for i in range(actual_n):
            res = coll.query.near_vector(
                near_vector=test_vecs[i],
                target_vector=vector_name,
                limit=k,
                return_properties=[],
            )
            ret_ids = set(ds.uuid_row(o.uuid) for o in res.objects)
            true_ids = set(gt[i, :k])
            # If true_ids contains -1 (padded), discard -1
            true_ids.discard(-1)
            denominator = min(k, len(true_ids)) if true_ids else k
            overlap = len(ret_ids & true_ids) / denominator if denominator > 0 else 0.0
            overlaps.append(overlap)

    finally:
        client.close()

    avg_recall = float(np.mean(overlaps))
    print(f"Recall@{k} over {actual_n} queries: {avg_recall:.6f}", file=sys.stderr)
    return avg_recall
