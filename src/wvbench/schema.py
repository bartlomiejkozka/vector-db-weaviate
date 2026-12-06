"""Collection DDL (Common Baseline §4).

SCHEMA PART: one collection per dataset with the two required columns
    id     -> the Weaviate object UUID = UUID(int=row). Weaviate gives every object a
              UUID anyway, so the 0-based row position is encoded in it: no extra
              property, no extra index, and a lookup by id is a lookup by primary key.
    vector -> one self-provided named vector "vector", float32[d]
The collection is named after the dataset (Weaviate capitalizes the first letter):
glove-200-angular -> Glove_200_angular.

INDEX PART: Weaviate always needs a vector index configuration when the collection
is created (it cannot be added later).
    flat (default, Common Baseline "no index"): no graph or other structure is built;
         every search is an exact brute-force scan over the stored vectors.
    hnsw (extra experiment, --index hnsw): HNSW graph built while loading.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from wvbench.resolve import Resolved

if TYPE_CHECKING:
    import weaviate

try:
    from weaviate.classes.config import Configure, VectorDistances
    DISTANCES = {
        "cosine": VectorDistances.COSINE,
        "l2-squared": VectorDistances.L2_SQUARED,
        "dot": VectorDistances.DOT,
    }
except ImportError:  # unit tests without the client library
    Configure = VectorDistances = DISTANCES = None


def _opt(value: Any) -> Any:
    """-1 / 0 in the config means 'use the Weaviate default' for optional parameters."""
    return None if value in (-1, 0, None) else value


def metric(r: Resolved) -> str:
    return r.info.metric if r.index["distance"] == "auto" else r.index["distance"]


# =============================================================================
# === SCHEMA PART =============================================================
# =============================================================================

def schema_definition(r: Resolved) -> dict[str, Any]:
    """Human-readable schema, printed by scripts/ddl.py and saved in the run log."""
    return {
        "collection": r.info.collection,
        "baseline_table": r.info.table,
        "columns": [
            {"column": "id", "type": "64-bit integer", "weaviate": "object UUID = UUID(int=row)"},
            {"column": "vector", "type": f"float32[{r.info.dim}]",
             "weaviate": f"self-provided named vector {r.section('schema')['vector_name']!r}"},
        ],
        "properties": [],
        "shards": 1,
        "replication_factor": 1,
    }


def create_collection(client: weaviate.WeaviateClient, r: Resolved) -> None:
    """Drop and recreate the collection (re-running the DDL gives a clean table)."""
    name = r.info.collection
    if client.collections.exists(name):
        client.collections.delete(name)
    client.collections.create(
        name=name,
        description=f"Common Baseline: {r.info.name} ({r.info.rows} x {r.info.dim})",
        properties=[],
        vector_config=Configure.Vectors.self_provided(
            name=r.section("schema")["vector_name"],
            vector_index_config=vector_index_config(r),   # INDEX PART
        ),
        sharding_config=Configure.sharding(desired_count=1),
        replication_config=Configure.replication(factor=1),
    )


# =============================================================================
# === INDEX PART ==============================================================
# =============================================================================

def index_type(r: Resolved) -> str:
    """Value of the index_type column in build.csv."""
    if r.index["index"] == "flat":
        return "none (flat, exact)"
    q = r.index["quantizer"]
    return "hnsw" if q == "none" else f"hnsw+{q}{r.index['rq_bits'] if q == 'rq' else ''}"


def index_definition(r: Resolved) -> dict[str, Any]:
    """The parameters that are actually sent to Weaviate (for the README / run log)."""
    idx = r.index
    out: dict[str, Any] = {"type": idx["index"], "distance": metric(r)}
    if idx["index"] == "hnsw":
        for k in ("max_connections", "ef_construction", "ef", "dynamic_ef_min", "dynamic_ef_max",
                  "dynamic_ef_factor", "flat_search_cutoff", "vector_cache_max_objects", "cleanup_interval_seconds"):
            out[k] = idx[k]
        out["quantizer"] = idx["quantizer"]
        if idx["quantizer"] == "rq":
            out.update(rq_bits=idx["rq_bits"], rescore_limit=idx["rescore_limit"])
    else:
        out["quantizer"] = "none"
    return out


def quantizer_config(r: Resolved):
    idx = r.index
    Q = Configure.VectorIndex.Quantizer
    if idx["quantizer"] == "none":
        return None
    if idx["quantizer"] == "rq":
        return Q.rq(bits=int(idx["rq_bits"]), rescore_limit=_opt(idx["rescore_limit"]))
    raise ValueError(f"unknown quantizer {idx['quantizer']!r}")


def vector_index_config(r: Resolved):
    idx = r.index
    distance = DISTANCES[metric(r)]
    VI = Configure.VectorIndex
    if idx["index"] == "flat":
        return VI.flat(distance_metric=distance)
    if idx["index"] == "hnsw":
        return VI.hnsw(
            distance_metric=distance,
            max_connections=idx["max_connections"],
            ef_construction=idx["ef_construction"],
            ef=idx["ef"],
            dynamic_ef_min=idx["dynamic_ef_min"],
            dynamic_ef_max=idx["dynamic_ef_max"],
            dynamic_ef_factor=idx["dynamic_ef_factor"],
            flat_search_cutoff=idx["flat_search_cutoff"],
            vector_cache_max_objects=int(idx["vector_cache_max_objects"]),
            cleanup_interval_seconds=idx["cleanup_interval_seconds"],
            quantizer=quantizer_config(r),
        )
    raise ValueError(f"unknown index type {idx['index']!r}")
