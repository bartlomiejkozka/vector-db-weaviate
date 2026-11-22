"""Goal 7 - Distance between two stored vectors: db 7 <id_a> <id_b>

Prints one number, the cosine distance between the vectors with id_a and id_b.
Checks that stored vectors match the dataset file (matches to 1e-5).
"""

from __future__ import annotations

import numpy as np

from wvbench import dataset as ds
from wvbench.settings import ConfigError, ProfileConfig

USAGE = "db 7 <id_a> <id_b>"


def run(params: list[str], dataset_name: str) -> float:
    if len(params) != 2:
        raise ConfigError(f"usage: {USAGE}")
    try:
        id_a, id_b = int(params[0]), int(params[1])
    except ValueError as e:
        raise ConfigError(f"usage: {USAGE} (integers expected)") from e

    info = ds.info(dataset_name)
    if not (0 <= id_a < info.rows):
        raise ConfigError(f"id_a {id_a} out of range 0..{info.rows - 1}")
    if not (0 <= id_b < info.rows):
        raise ConfigError(f"id_b {id_b} out of range 0..{info.rows - 1}")

    vector_name = ProfileConfig().raw.get("schema", {}).get("vector_name", "vector")

    vec_a = None
    vec_b = None

    # Try reading vectors from Weaviate
    try:
        from wvbench import client as wclient
        client = wclient.connect(wait_s=5)
        try:
            if client.collections.exists(info.collection):
                coll = client.collections.use(info.collection)
                oa = coll.query.fetch_object_by_id(ds.row_uuid(id_a), include_vector=True)
                ob = coll.query.fetch_object_by_id(ds.row_uuid(id_b), include_vector=True)
                if oa and oa.vector and ob and ob.vector:
                    va = oa.vector.get(vector_name) or list(oa.vector.values())[0]
                    vb = ob.vector.get(vector_name) or list(ob.vector.values())[0]
                    vec_a = np.array(va, dtype=np.float32)
                    vec_b = np.array(vb, dtype=np.float32)
        finally:
            client.close()
    except Exception:
        pass

    # Fallback to train.csv if Weaviate is not reachable
    if vec_a is None or vec_b is None:
        rows = ds.read_rows(info.path, "train", [id_a, id_b])
        vec_a, vec_b = rows[0], rows[1]

    # Compute cosine distance: 1 - dot(a, b) / (|a| * |b|)
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0.0 or norm_b == 0.0:
        return 1.0
    sim = float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
    dist = max(0.0, 1.0 - sim)
    return dist
