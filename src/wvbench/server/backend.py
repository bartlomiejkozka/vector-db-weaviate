"""Weaviate behind the queries.Backend interface (runs in the database container).

Ids are object UUIDs: row r is stored as UUID(int=r), so an id lookup is a lookup by
Weaviate's primary key and a returned UUID turns back into the row with .int.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any

import numpy as np
from weaviate.classes.query import Filter, MetadataQuery

from wvbench import wvconn as wclient
from wvbench import dataset as ds
from wvbench.queries import GoalError


class MissingCollection(Exception):
    """The dataset has not been loaded (populate) yet."""


class WeaviateBackend:
    """One collection; implements fetch() and search() for wvbench.queries."""

    def __init__(self, collection, vector_name: str):
        self.coll = collection
        self.vector_name = vector_name

    def _vector(self, obj) -> np.ndarray:
        vec = obj.vector.get(self.vector_name) if isinstance(obj.vector, dict) else obj.vector
        return np.asarray(vec, dtype=np.float32)

    def fetch(self, ids: Sequence[int]) -> np.ndarray:
        ids = list(ids)
        if len(ids) == 1:
            obj = self.coll.query.fetch_object_by_id(ds.row_uuid(ids[0]), include_vector=True)
            objs = [obj] if obj is not None else []
        else:
            res = self.coll.query.fetch_objects(
                filters=Filter.by_id().contains_any([ds.row_uuid(i) for i in ids]),
                include_vector=True,
                limit=len(ids),
                return_properties=[],
            )
            objs = res.objects
        found = {o.uuid.int: self._vector(o) for o in objs}
        missing = [i for i in ids if i not in found]
        if missing:
            raise GoalError(f"id(s) not stored: {missing[:5]}")
        return np.stack([found[i] for i in ids])

    def search(self, vector: np.ndarray, limit: int, distance: float | None = None) -> list[tuple[int, float]]:
        res = self.coll.query.near_vector(
            near_vector=np.asarray(vector, dtype=np.float32).tolist(),
            target_vector=self.vector_name,
            limit=int(limit),
            distance=distance,
            return_properties=[],
            return_metadata=MetadataQuery(distance=True),
        )
        return [(o.uuid.int, float(o.metadata.distance)) for o in res.objects]


class Weaviate:
    """Connection to the local Weaviate, shared by all requests of the server."""

    def __init__(self, vector_name: str = "vector"):
        self.vector_name = vector_name
        self.client = wclient.connect(wait_s=600)
        self.lock = threading.Lock()   # one call at a time (Common Baseline §3)
        self._version: str | None = None

    def close(self) -> None:
        self.client.close()

    def ready(self) -> bool:
        try:
            return bool(self.client.is_ready())
        except Exception:
            return False

    @property
    def version(self) -> str:
        if self._version is None:
            self._version = wclient.server_version(self.client)
        return self._version

    def collection(self, dataset: str):
        name = ds.collection_name(dataset)
        if not self.client.collections.exists(name):
            raise MissingCollection(f"collection {name} does not exist; run populate for {dataset} first")
        return self.client.collections.use(name)

    def backend(self, dataset: str) -> WeaviateBackend:
        return WeaviateBackend(self.collection(dataset), self.vector_name)

    def count(self, dataset: str) -> int:
        return int(self.collection(dataset).aggregate.over_all(total_count=True).total_count)

    def index_info(self, dataset: str) -> dict[str, Any]:
        """Index type of the collection ("flat" / "hnsw") and its current search setting."""
        cfg = self.collection(dataset).config.get()
        vcfg = cfg.vector_config[self.vector_name].vector_index_config if cfg.vector_config else cfg.vector_index_config
        name = type(vcfg).__name__.lower()
        kind = "hnsw" if "hnsw" in name else "flat" if "flat" in name else name
        quant = getattr(vcfg, "quantizer", None)
        return {
            "type": kind,
            "ef": getattr(vcfg, "ef", None) if kind == "hnsw" else None,
            "quantizer": type(quant).__name__ if quant is not None else None,
            "distance": str(getattr(vcfg, "distance_metric", "")),
        }

    def set_ef(self, dataset: str, ef: int) -> None:
        """HNSW search setting (benchmark sweep of goal 1); -1 = dynamic ef."""
        from weaviate.classes.config import Reconfigure

        coll = self.collection(dataset)
        coll.config.update(
            vector_config=Reconfigure.Vectors.update(
                name=self.vector_name,
                vector_index_config=Reconfigure.VectorIndex.hnsw(ef=int(ef)),
            )
        )
