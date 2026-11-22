"""Goal 6 - Filtered KNN inside cluster: db 6 <id> <k>

The k nearest neighbors of the vector inside its own cluster, excluding the vector itself.
Measured with k = 10. If the cluster has fewer than k other vectors, all of them are returned.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from wvbench import dataset as ds, settings
from wvbench.goals import cluster
from wvbench.settings import ConfigError, ProfileConfig

USAGE = "db 6 <id> <k>"


def run(params: list[str], dataset_name: str) -> list[tuple[int, float]]:
    if len(params) < 1 or len(params) > 2:
        raise ConfigError(f"usage: {USAGE}")
    try:
        stored_id = int(params[0])
        k = int(params[1]) if len(params) >= 2 else 10
    except ValueError as e:
        raise ConfigError(f"usage: {USAGE} (integers expected)") from e
    if k < 1:
        raise ConfigError("k must be >= 1")

    info = ds.info(dataset_name)
    if not (0 <= stored_id < info.rows):
        raise ConfigError(f"id {stored_id} out of range 0..{info.rows - 1}")

    # 1. Get vector's cluster id
    cid = cluster.get_cluster_id(stored_id, dataset_name)

    # 2. Try Weaviate filtered search first
    vector_name = ProfileConfig().raw.get("schema", {}).get("vector_name", "vector")
    try:
        from weaviate.classes.query import Filter, MetadataQuery
        from wvbench import client as wclient

        client = wclient.connect(wait_s=5)
        try:
            if client.collections.exists(info.collection):
                coll = client.collections.use(info.collection)
                # Fetch vector
                vec_obj = coll.query.fetch_object_by_id(ds.row_uuid(stored_id), include_vector=True)
                if vec_obj and vec_obj.vector:
                    vec = vec_obj.vector.get(vector_name) or list(vec_obj.vector.values())[0]
                else:
                    vec = ds.read_rows(info.path, "train", [stored_id])[0]

                res = coll.query.near_vector(
                    near_vector=vec,
                    target_vector=vector_name,
                    filters=Filter.by_property("cluster_id").equal(cid),
                    limit=k + 1,
                    return_properties=[],
                    return_metadata=MetadataQuery(distance=True),
                )
                results: list[tuple[int, float]] = []
                for o in res.objects:
                    rid = ds.uuid_row(o.uuid)
                    if rid == stored_id:
                        continue
                    results.append((rid, float(o.metadata.distance)))
                    if len(results) == k:
                        break
                if results:
                    return results
        finally:
            client.close()
    except Exception:
        pass

    # 3. Fallback: compute exact nearest neighbors among cluster members using local files
    npy_path = settings.RESULTS_DIR / "clusters" / f"{dataset_name}.npy"
    if not npy_path.exists():
        raise ConfigError(f"no cluster data available; run 'db 4 100 20' first")

    labels = np.load(npy_path)
    member_ids = np.where(labels == cid)[0].tolist()
    # Filter out stored_id
    member_ids = [m for m in member_ids if m != stored_id]
    if not member_ids:
        return []

    query_vec = ds.read_rows(info.path, "train", [stored_id])[0]
    member_vecs = ds.read_rows(info.path, "train", member_ids)

    # Compute cosine distances: 1 - dot(u, v) / (norm(u) * norm(v))
    norm_q = np.linalg.norm(query_vec)
    norms_m = np.linalg.norm(member_vecs, axis=1)
    sims = (member_vecs @ query_vec) / (np.maximum(norms_m * norm_q, 1e-12))
    distances = np.maximum(0.0, 1.0 - sims)

    order = np.argsort(distances)[:k]
    return [(member_ids[idx], float(distances[idx])) for idx in order]
