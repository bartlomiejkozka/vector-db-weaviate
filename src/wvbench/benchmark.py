"""Search benchmark (Section 3: Measurements).

Protocol:
  1. Run 200 warm-up queries (ignored) so Weaviate loads vectors/index into memory.
  2. For every accuracy setting (e.g. ef in HNSW) and every k (10 and 100):
     - Run the first 1,000 test queries 3 times (3,000 timed queries total).
     - One query at a time, single thread, returning IDs only.
     - Measure client end-to-end latency per query -> p50, p95, p99 (ms) and QPS.
     - Compute Recall@k against ground_truth.csv.
     - Sample peak RSS every 100 ms with psutil / cgroup.
     - Append row to results/search.csv and save full run JSON log.
  3. Report headline number: latency at lowest setting with Recall@10 >= 0.95.
"""

from __future__ import annotations

import sys
import time
from typing import Any

import numpy as np

from wvbench import dataset as ds, metrics, results
from wvbench.resolve import Resolved
from wvbench.settings import ConfigError


def apply_setting(collection, param: str, value: Any, vector_name: str = "vector") -> None:
    """Dynamically update search accuracy setting (e.g. ef in HNSW)."""
    if param == "ef":
        from weaviate.classes.config import Reconfigure
        val = int(value)
        try:
            collection.config.update(
                vector_config=Reconfigure.Vectors.update(
                    name=vector_name,
                    vector_index_config=Reconfigure.VectorIndex.hnsw(ef=val)
                )
            )
        except Exception:
            collection.config.update(
                vector_index_config=Reconfigure.VectorIndex.hnsw(ef=val)
            )


def restore_default_setting(collection, param: str, vector_name: str = "vector") -> None:
    """Restore default dynamic setting (ef = -1)."""
    if param == "ef":
        apply_setting(collection, "ef", -1, vector_name)


def run_benchmark(
    r: Resolved,
    k_values: list[int] | None = None,
    sweep_values: list[Any] | None = None,
    n_queries: int = 1000,
    warmup_n: int = 200,
    n_passes: int = 3,
    log=print,
) -> list[dict[str, Any]]:
    info = r.info
    vector_name = r.section("schema")["vector_name"]
    group = r.section("run")["group"]
    system = r.section("run")["system"]
    sweep_param = r.index.get("sweep_param", "ef")

    if sweep_values is None:
        sweep_values = r.index.get("sweep_values", [16, 32, 64, 128, 256, 512])

    # Datasets with <= 10 neighbors (e.g. uform-wiki-1m) only use k=10
    if k_values is None:
        if info.gt_k is not None and info.gt_k < 100:
            k_values = [10]
        else:
            k_values = [10, 100]

    log(f"\n========================================================")
    log(f"Benchmark: {info.name}")
    log(f"  k values:        {k_values}")
    log(f"  Sweep param:     {sweep_param} = {sweep_values}")
    log(f"  Protocol:        {warmup_n} warm-up queries -> {n_queries} queries x {n_passes} passes ({n_queries * n_passes} timed searches/setting)")
    log(f"========================================================\n")

    # 1. Load test queries and ground truth
    all_queries = ds.queries(info.path, n=n_queries)
    actual_n = len(all_queries)
    if actual_n == 0:
        raise ConfigError(f"no test queries found in {info.path}")

    warmup_queries = all_queries[:min(warmup_n, actual_n)]
    gt_map = {k: ds.ground_truth(info.path, n_queries=actual_n, max_k=k) for k in k_values}

    # Connect to Weaviate
    from wvbench import client as wclient
    client = wclient.connect()
    try:
        if not client.collections.exists(info.collection):
            raise ConfigError(f"collection {info.collection} does not exist; run setup first")
        coll = client.collections.use(info.collection)
        server_ver = wclient.server_version(client)
        container = metrics.WeaviateContainer()
        sys_info = metrics.system_info(container)

        all_rows: list[dict[str, Any]] = []

        for k in k_values:
            log(f"\n--- Benchmarking k = {k} ---")
            gt_k = gt_map[k]

            for val in sweep_values:
                # Apply accuracy setting
                apply_setting(coll, sweep_param, val, vector_name)

                # Warm-up pass (200 queries, ignored)
                for q in warmup_queries:
                    coll.query.near_vector(near_vector=q, target_vector=vector_name, limit=k, return_properties=[])

                # Timed queries with 100 ms psutil RSS sampling
                sampler = metrics.RssSampler(interval_s=0.1, enabled=True, container=container)
                client_latencies_ms: list[float] = []
                query_overlaps: list[float] = []

                with sampler:
                    for pass_idx in range(n_passes):
                        for i in range(actual_n):
                            q_vec = all_queries[i]
                            t0 = time.perf_counter()
                            res = coll.query.near_vector(
                                near_vector=q_vec,
                                target_vector=vector_name,
                                limit=k,
                                return_properties=[],
                            )
                            dt_ms = (time.perf_counter() - t0) * 1000.0
                            client_latencies_ms.append(dt_ms)

                            # Calculate recall overlap on the first pass
                            if pass_idx == 0:
                                ret_ids = set(ds.uuid_row(o.uuid) for o in res.objects)
                                true_ids = set(gt_k[i, :k])
                                true_ids.discard(-1)
                                denom = min(k, len(true_ids)) if true_ids else k
                                overlap = len(ret_ids & true_ids) / denom if denom > 0 else 0.0
                                query_overlaps.append(overlap)

                # Calculate metrics
                p50 = round(float(np.percentile(client_latencies_ms, 50)), 3)
                p95 = round(float(np.percentile(client_latencies_ms, 95)), 3)
                p99 = round(float(np.percentile(client_latencies_ms, 99)), 3)
                mean_lat = float(np.mean(client_latencies_ms))
                qps = round(1000.0 / mean_lat, 1) if mean_lat > 0 else 0.0
                recall = round(float(np.mean(query_overlaps)), 4)
                peak_mem = round(sampler.peak / metrics.MB, 1) if sampler.peak else None

                row = {
                    "group": group,
                    "system": system,
                    "version": server_ver,
                    "dataset": info.name,
                    "k": k,
                    "setting_name": sweep_param,
                    "setting_value": str(val),
                    "recall": recall,
                    "p50_ms": p50,
                    "p95_ms": p95,
                    "p99_ms": p99,
                    "db_p50_ms": None,
                    "db_p95_ms": None,
                    "db_p99_ms": None,
                    "qps": qps,
                    "peak_mem_mb": peak_mem,
                }
                all_rows.append(row)
                results.append_csv("search.csv", results.SEARCH_COLUMNS, row)

                log(f"  {sweep_param}={val:<4} | Recall@{k}={recall:.4f} | p50={p50:.2f}ms p95={p95:.2f}ms p99={p99:.2f}ms | QPS={qps:,.0f} | peak RAM={peak_mem}MB")

        # Restore default dynamic ef setting
        restore_default_setting(coll, sweep_param, vector_name)

        # Write full run log
        run_log = results.write_run_log(
            info.name,
            "search",
            {
                "dataset": info.name,
                "config": r.as_dict(),
                "system": sys_info,
                "rows": all_rows,
            },
        )
        log(f"\nSaved results to results/search.csv and {run_log}")

        # Compute Headline Number for k=10: lowest setting reaching Recall@10 >= 0.95
        k10_rows = [r for r in all_rows if r["k"] == 10]
        qualifying = [r for r in k10_rows if r["recall"] >= 0.95]
        log(f"\n========================================================")
        log(f"HEADLINE NUMBER (Section 3)")
        if qualifying:
            best = min(qualifying, key=lambda x: int(x["setting_value"]) if str(x["setting_value"]).isdigit() else x["p50_ms"])
            log(f"  Lowest setting reaching Recall@10 >= 0.95: {sweep_param}={best['setting_value']}")
            log(f"  Headline Latency: p50={best['p50_ms']}ms | p95={best['p95_ms']}ms | p99={best['p99_ms']}ms (Recall@10={best['recall']})")
        else:
            log(f"  No setting reached Recall@10 >= 0.95 (highest recall was {max(r['recall'] for r in k10_rows) if k10_rows else 'N/A'})")
        log(f"========================================================\n")

        return all_rows

    finally:
        client.close()
