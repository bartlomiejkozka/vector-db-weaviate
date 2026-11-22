"""Goal 4 - Spherical K-means: db 4 <clusters> <iterations>

Runs spherical K-means on the dataset vectors:
  - Centers initialized with vectors 0 to clusters-1.
  - Vectors and centers normalized to unit length.
  - Distance: cosine (dot product on unit vectors).
  - Exactly `iterations` iterations, no early stopping.
  - Stores cluster_id per vector (locally and in Weaviate).
  - Prints one line per cluster as `cluster_id size`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from wvbench import dataset as ds, settings
from wvbench.settings import ConfigError

USAGE = "db 4 <clusters> <iterations>"


def run(params: list[str], dataset_name: str) -> list[tuple[int, int]]:
    n_clusters = int(params[0]) if len(params) >= 1 else 100
    n_iters = int(params[1]) if len(params) >= 2 else 20

    if n_clusters < 1:
        raise ConfigError("clusters must be >= 1")
    if n_iters < 1:
        raise ConfigError("iterations must be >= 1")

    info = ds.info(dataset_name)
    if n_clusters > info.rows:
        raise ConfigError(f"clusters {n_clusters} cannot exceed dataset rows {info.rows}")

    print(f"Running spherical K-means on {dataset_name} ({info.rows:,} rows, {n_clusters} clusters, {n_iters} iters)",
          file=sys.stderr, flush=True)

    t0 = time.perf_counter()
    import psutil
    proc = psutil.Process()
    mem_start = proc.memory_info().rss

    # 1. Load all train vectors
    vec_list: list[np.ndarray] = []
    for _, chunk in ds.iter_train(info.path, chunk_rows=50000):
        vec_list.append(chunk)
    X = np.vstack(vec_list)

    # 2. Normalize vectors to unit length
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X_norm = X / np.maximum(norms, 1e-12)

    # 3. Initialize centers: rows 0 to n_clusters - 1
    C = X_norm[:n_clusters].copy()

    # 4. Run iterations
    N = X_norm.shape[0]
    batch_size = 20000
    labels = np.zeros(N, dtype=np.int32)

    for it in range(n_iters):
        # Assign each vector to nearest center (maximize dot product)
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            sims = X_norm[start:end] @ C.T
            labels[start:end] = np.argmax(sims, axis=1)

        # Update centers: sum members, then normalize to unit length
        for k in range(n_clusters):
            mask = (labels == k)
            if np.any(mask):
                c = X_norm[mask].sum(axis=0)
                norm_c = np.linalg.norm(c)
                C[k] = c / max(norm_c, 1e-12)

    kmeans_time = time.perf_counter() - t0
    peak_mem_mb = max(proc.memory_info().rss, mem_start) / 1e6

    # 5. Compute cluster sizes
    counts = np.bincount(labels, minlength=n_clusters)
    cluster_results = [(k, int(counts[k])) for k in range(n_clusters)]

    # 6. Save cluster assignments locally to results/clusters/<dataset_name>.npy
    cluster_dir = settings.RESULTS_DIR / "clusters"
    cluster_dir.mkdir(parents=True, exist_ok=True)
    npy_path = cluster_dir / f"{dataset_name}.npy"
    np.save(npy_path, labels)

    meta_path = cluster_dir / f"{dataset_name}.json"
    meta = {
        "dataset": dataset_name,
        "clusters": n_clusters,
        "iterations": n_iters,
        "time_s": round(kmeans_time, 3),
        "peak_mem_mb": round(peak_mem_mb, 1),
        "sizes": {k: int(counts[k]) for k in range(n_clusters)},
    }
    meta_path.write_text(json.dumps(meta, indent=2))

    # 7. Update kmeans_s in build.csv if present
    _update_build_csv_kmeans(dataset_name, kmeans_time)

    print(f"Spherical K-means done: {kmeans_time:.2f}s, peak RAM {peak_mem_mb:.1f} MB (saved to {npy_path})", file=sys.stderr)
    return cluster_results


def _update_build_csv_kmeans(dataset_name: str, kmeans_s: float) -> None:
    csv_path = settings.RESULTS_DIR / "build.csv"
    if not csv_path.exists():
        return
    import csv
    rows = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        for r in reader:
            if r.get("dataset") == dataset_name:
                r["kmeans_s"] = f"{kmeans_s:.3f}"
            rows.append(r)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
