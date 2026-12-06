"""Measurements: latency statistics, recall with ties, and what the database container
reports about itself (memory from its own cgroup, on-disk size of /db, cores, RAM).

Everything container-related is read from inside the database container by the query
server (wvbench.server), so no Docker / Podman socket is needed.
"""

from __future__ import annotations

import os
import platform
import threading
from collections.abc import Iterable, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from wvbench import settings

MB = 1e6
TIE_TOL = 1e-5          # Common Baseline §3: a different id counts if its distance ties within 1e-5
CGROUP = Path("/sys/fs/cgroup")


# --------------------------------------------------------------------------
# Latency statistics
# --------------------------------------------------------------------------
def latency_stats(ms: Sequence[float], prefix: str = "") -> dict[str, float | None]:
    """mean / p50 / p95 / p99 of a list of call times in milliseconds."""
    keys = ("mean_ms", "p50_ms", "p95_ms", "p99_ms")
    if not ms:
        return {prefix + k: None for k in keys}
    a = np.asarray(ms, dtype=np.float64)
    vals = (a.mean(), *np.percentile(a, [50, 95, 99]))
    return {prefix + k: round(float(v), 3) for k, v in zip(keys, vals)}


# --------------------------------------------------------------------------
# Recall with ties
# --------------------------------------------------------------------------
def recall_at_k(ret_ids: Sequence[int], ret_dists: Sequence[float],
                gt_ids: Sequence[int], gt_dists: Sequence[float], k: int, tol: float = TIE_TOL) -> float:
    """Recall@k of one query.

    A returned id counts when it is one of the k true neighbors, or when its distance
    equals the distance of the true neighbor of the same rank within tol (ties:
    another vector at exactly the same distance is an equally correct answer).
    """
    true = [int(i) for i in gt_ids[:k] if int(i) >= 0]
    if not true:
        return 1.0
    true_set = set(true)
    hits = 0
    for rank, (rid, rdist) in enumerate(zip(ret_ids[:k], ret_dists[:k])):
        if int(rid) in true_set:
            hits += 1
        elif rank < len(gt_dists) and not np.isnan(gt_dists[rank]) and abs(float(rdist) - float(gt_dists[rank])) <= tol:
            hits += 1
    return min(hits, len(true)) / len(true)


# --------------------------------------------------------------------------
# Database container: cgroup memory, cores, RAM (read from inside the container)
# --------------------------------------------------------------------------
def _read_int(*paths: Path) -> int | None:
    for p in paths:
        try:
            v = p.read_text().strip()
        except OSError:
            continue
        if v.isdigit():
            return int(v)
    return None


def memory_current_bytes() -> int | None:
    return _read_int(CGROUP / "memory.current", CGROUP / "memory" / "memory.usage_in_bytes")


def memory_peak_bytes() -> int | None:
    return _read_int(CGROUP / "memory.peak", CGROUP / "memory" / "memory.max_usage_in_bytes")


def memory_limit_bytes() -> int | None:
    return _read_int(CGROUP / "memory.max", CGROUP / "memory" / "memory.limit_in_bytes")


def cpuset() -> str | None:
    for p in (CGROUP / "cpuset.cpus.effective", CGROUP / "cpuset" / "cpuset.effective_cpus"):
        try:
            v = p.read_text().strip()
            if v:
                return v
        except OSError:
            pass
    return None


def cpu_quota() -> float | None:
    """CPU limit from cgroup v2 cpu.max ("400000 100000" -> 4.0); None when unlimited."""
    try:
        quota, period = (CGROUP / "cpu.max").read_text().split()
    except (OSError, ValueError):
        return None
    return None if quota == "max" else round(int(quota) / int(period), 2)


def count_cpus(spec: str | None) -> int | None:
    """'0-3' -> 4, '0,2,4-5' -> 4."""
    if not spec:
        return None
    n = 0
    for part in spec.split(","):
        a, _, b = part.partition("-")
        n += int(b) - int(a) + 1 if b else 1
    return n


class MemorySampler:
    """Peak of memory.current, sampled in a background thread.

    memory.peak of the container cannot be reset on most kernels, so populate asks the
    server to start this sampler just before loading and reads its maximum afterwards.
    Note: the cgroup counts the page cache of the container as well.
    """

    def __init__(self, interval_s: float = 0.1):
        self.interval_s = interval_s
        self.peak: int | None = None
        self.samples = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.stop()
        self.peak, self.samples = None, 0
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="mem-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None

    @property
    def running(self) -> bool:
        return self._thread is not None

    def _run(self) -> None:
        while not self._stop.is_set():
            v = memory_current_bytes()
            if v is not None:
                self.samples += 1
                self.peak = v if self.peak is None else max(self.peak, v)
            self._stop.wait(self.interval_s)


# --------------------------------------------------------------------------
# On-disk sizes of the database directory (/db in the database container)
# --------------------------------------------------------------------------
HNSW_PATTERNS = ("*.hnsw*", "*hnsw*", "*vectors_compressed*")


def dir_bytes(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def collection_dir(collection: str, db_dir: Path | None = None) -> Path | None:
    """Weaviate stores a collection under <data path>/<lowercase collection name>/."""
    p = (db_dir or settings.DB_DIR) / collection.lower()
    return p if p.is_dir() else None


def index_bytes(coll_dir: Path, patterns: Iterable[str] = HNSW_PATTERNS) -> int:
    """Files of the HNSW graph (commit logs, snapshots, compressed vectors)."""
    seen: set[Path] = set()
    total = 0
    for pattern in patterns:
        for p in coll_dir.rglob(pattern):
            if p in seen or any(parent in seen for parent in p.parents):
                continue
            seen.add(p)
            total += dir_bytes(p) if p.is_dir() else p.stat().st_size
    return total


def disk_sizes_mb(collection: str, index_kind: str | None) -> dict[str, float | None]:
    """db_mb = the whole Weaviate data directory; index_mb = HNSW files (None for flat: no index)."""
    db = settings.DB_DIR
    if not db.is_dir():
        return {"db_mb": None, "collection_mb": None, "index_mb": None}
    cdir = collection_dir(collection, db)
    return {
        "db_mb": round(dir_bytes(db) / MB, 1),
        "collection_mb": round(dir_bytes(cdir) / MB, 1) if cdir else None,
        "index_mb": round(index_bytes(cdir) / MB, 1) if cdir and index_kind == "hnsw" else None,
    }


# --------------------------------------------------------------------------
# System info (logged with every result)
# --------------------------------------------------------------------------
def cpu_model() -> str:
    if os.getenv("HOST_CPU_MODEL"):
        return os.environ["HOST_CPU_MODEL"]
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith(("model name", "hardware")):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def lib_version(pkg: str) -> str | None:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def container_info() -> dict[str, Any]:
    """What a container knows about itself: CPU model, pinned cores, memory limit."""
    cs = cpuset()
    quota = cpu_quota()
    pinned = count_cpus(cs)
    mem = memory_limit_bytes()
    # Pinned cores when pinning is on; otherwise the CPU quota (cpus: 4); else all CPUs.
    cores = pinned if pinned and pinned < (os.cpu_count() or pinned + 1) else None
    if cores is None and quota:
        cores = quota if quota != int(quota) else int(quota)
    return {
        "cpu": cpu_model(),
        "cpuset": cs,
        "cpu_quota": quota,
        "cores": cores or pinned or os.cpu_count(),
        "ram_gb": round(mem / 2**30, 2) if mem else None,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "libraries": {p: lib_version(p) for p in ("weaviate-client", "numpy", "requests")},
    }


def host_info() -> dict[str, Any]:
    """Host facts passed in through the environment (the Makefile / run_all.sh fill them in)."""
    return {
        "host_cpu": os.getenv("HOST_CPU_MODEL"),
        "host_os": os.getenv("HOST_OS"),
        "host_ram_gb": os.getenv("HOST_RAM_GB"),
        "host_disk": os.getenv("HOST_DISK_TYPE"),
    }
