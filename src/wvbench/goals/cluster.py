"""Goal 5 - Cluster of a stored vector: db 5 <id>

Prints the cluster id (0 to 99) of the stored vector with this id.
Reads from the stored clustering result (Weaviate property or local cluster map).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from wvbench import dataset as ds, settings
from wvbench.settings import ConfigError

USAGE = "db 5 <id>"


def get_cluster_id(stored_id: int, dataset_name: str) -> int:
    """Read cluster id for stored_id from local file or Weaviate."""
    # 1. Try local cluster assignment file
    npy_path = settings.RESULTS_DIR / "clusters" / f"{dataset_name}.npy"
    if npy_path.exists():
        labels = np.load(npy_path)
        if 0 <= stored_id < len(labels):
            return int(labels[stored_id])

    # 2. Try Weaviate collection property
    info = ds.info(dataset_name)
    try:
        from wvbench import client as wclient
        client = wclient.connect(wait_s=5)
        try:
            if client.collections.exists(info.collection):
                coll = client.collections.use(info.collection)
                obj = coll.query.fetch_object_by_id(ds.row_uuid(stored_id), return_properties=["cluster_id"])
                if obj and obj.properties and obj.properties.get("cluster_id") is not None:
                    return int(obj.properties["cluster_id"])
        finally:
            client.close()
    except Exception:
        pass

    raise ConfigError(
        f"clustering result not found for {dataset_name}. Run 'db 4 100 20' first to generate clusters."
    )


def run(params: list[str], dataset_name: str) -> int:
    if len(params) != 1:
        raise ConfigError(f"usage: {USAGE}")
    try:
        stored_id = int(params[0])
    except ValueError as e:
        raise ConfigError(f"usage: {USAGE} (integer id expected)") from e

    info = ds.info(dataset_name)
    if not (0 <= stored_id < info.rows):
        raise ConfigError(f"id {stored_id} out of range 0..{info.rows - 1}")

    return get_cluster_id(stored_id, dataset_name)
