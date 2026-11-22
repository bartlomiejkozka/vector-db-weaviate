"""Goal 1 - KNN: db 1 <id> <k>

The k nearest neighbors of the stored vector with this id, without the vector itself.
Prints one result per line as `id distance`, nearest first.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from wvbench import dataset as ds
from wvbench.settings import ConfigError, ProfileConfig

if TYPE_CHECKING:
    import weaviate

USAGE = "db 1 <id> <k>"


def run(params: list[str], dataset_name: str) -> list[tuple[int, float]]:
    if len(params) != 2:
        raise ConfigError(f"usage: {USAGE}")
    try:
        stored_id, k = int(params[0]), int(params[1])
    except ValueError as e:
        raise ConfigError(f"usage: {USAGE} (integers expected)") from e
    if k < 1 or k > 100:
        raise ConfigError("k must be between 1 and 100")

    info = ds.info(dataset_name)
    if not (0 <= stored_id < info.rows):
        raise ConfigError(f"id {stored_id} out of range 0..{info.rows - 1}")

    from weaviate.classes.query import MetadataQuery
    from wvbench import client as wclient

    vector_name = ProfileConfig().raw.get("schema", {}).get("vector_name", "vector")
    target_uuid = ds.row_uuid(stored_id)

    client = wclient.connect(wait_s=10)
    try:
        if not client.collections.exists(info.collection):
            raise ConfigError(f"collection {info.collection} does not exist; load {dataset_name} first")
        coll = client.collections.use(info.collection)

        # Try near_object first
        try:
            res = coll.query.near_object(
                near_object=target_uuid,
                target_vector=vector_name,
                limit=k + 1,
                return_properties=[],
                return_metadata=MetadataQuery(distance=True),
            )
        except Exception:
            # Fallback to fetching vector and using near_vector
            vec_obj = coll.query.fetch_object_by_id(target_uuid, include_vector=True)
            if vec_obj is None or not vec_obj.vector:
                vec = ds.read_rows(info.path, "train", [stored_id])[0]
            else:
                vec = vec_obj.vector.get(vector_name) or list(vec_obj.vector.values())[0]
            res = coll.query.near_vector(
                near_vector=vec,
                target_vector=vector_name,
                limit=k + 1,
                return_properties=[],
                return_metadata=MetadataQuery(distance=True),
            )
    finally:
        client.close()

    results: list[tuple[int, float]] = []
    for o in res.objects:
        rid = ds.uuid_row(o.uuid)
        if rid == stored_id:
            continue
        results.append((rid, float(o.metadata.distance)))
        if len(results) == k:
            break
    return results
