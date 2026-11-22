"""Goal 2 - Radius search: db 2 <id> <radius>

All vectors within the distance radius of the stored vector with this id,
without the vector itself. Returns at most 100 results, nearest first.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from wvbench import dataset as ds
from wvbench.settings import ConfigError, ProfileConfig

if TYPE_CHECKING:
    import weaviate

USAGE = "db 2 <id> <radius>"


def run(params: list[str], dataset_name: str) -> list[tuple[int, float]]:
    if len(params) != 2:
        raise ConfigError(f"usage: {USAGE}")
    try:
        stored_id = int(params[0])
        radius = float(params[1])
    except ValueError as e:
        raise ConfigError(f"usage: {USAGE} (integer id and float radius expected)") from e
    if not (0.0 <= radius <= 2.0):
        raise ConfigError("radius must be a cosine distance between 0 and 2")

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

        # Query near_object or near_vector with distance = radius and limit = 101
        try:
            res = coll.query.near_object(
                near_object=target_uuid,
                target_vector=vector_name,
                distance=radius,
                limit=101,
                return_properties=[],
                return_metadata=MetadataQuery(distance=True),
            )
        except Exception:
            vec_obj = coll.query.fetch_object_by_id(target_uuid, include_vector=True)
            if vec_obj is None or not vec_obj.vector:
                vec = ds.read_rows(info.path, "train", [stored_id])[0]
            else:
                vec = vec_obj.vector.get(vector_name) or list(vec_obj.vector.values())[0]
            res = coll.query.near_vector(
                near_vector=vec,
                target_vector=vector_name,
                distance=radius,
                limit=101,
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
        dist = float(o.metadata.distance)
        if dist <= radius:
            results.append((rid, dist))
        if len(results) >= 100:
            break
    return results
