"""Dataset access for CSV benchmark datasets: metadata, chunked train reading, test queries and ground truth."""

from __future__ import annotations

import csv
import json
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from wvbench import settings
from wvbench.settings import ConfigError

# File distance attribute -> Weaviate distance metric.
METRICS = {
    "cosine": "cosine",
    "angular": "cosine",
    "normalized": "cosine",
    "any": "cosine",
    "euclidean": "l2-squared",
    "l2": "l2-squared",
    "ip": "dot",
    "dot": "dot",
}


def registry() -> dict[str, Any]:
    return settings.load_toml("datasets.toml")


def dataset_path(name: str) -> Path:
    """Path to the dataset directory under data/."""
    return settings.DATA_DIR / name


def table_name(name: str) -> str:
    """Baseline table name: file name without extension, '-' -> '_'."""
    return name.replace("-", "_")


def collection_name(name: str) -> str:
    """Weaviate always capitalizes the first letter of a collection name."""
    t = table_name(name)
    return t[:1].upper() + t[1:]


def row_uuid(row: int) -> uuid.UUID:
    """Object UUID that encodes the 0-based train row (reversible, no property lookup)."""
    return uuid.UUID(int=row)


def uuid_row(u: uuid.UUID | str) -> int:
    return (u if isinstance(u, uuid.UUID) else uuid.UUID(str(u))).int


@dataclass
class DatasetInfo:
    name: str
    path: str
    source: str           # "file" or "registry" (file not downloaded yet)
    rows: int
    dim: int
    distance: str         # as written in the registry / manifest
    metric: str           # Weaviate metric
    point_type: str
    n_queries: int | None
    gt_k: int | None
    median_radius: float | None = None

    @property
    def table(self) -> str:
        return table_name(self.name)

    @property
    def collection(self) -> str:
        return collection_name(self.name)

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.update(table=self.table, collection=self.collection)
        return d


def _metric(distance: str) -> str:
    try:
        return METRICS[distance.lower()]
    except KeyError as e:
        raise ConfigError(f"unsupported distance {distance!r}") from e


def parse_vector_string(s: str) -> np.ndarray:
    """Parse '[x1,x2,...]' into a float32 numpy array."""
    s = s.strip()
    if s.startswith('"') and s.endswith('"'):
        s = s[1:-1].strip()
    if s.startswith('[') and s.endswith(']'):
        s = s[1:-1]
    return np.fromstring(s, sep=",", dtype=np.float32)


def parse_csv_line(line: str) -> tuple[int, np.ndarray]:
    """Parse 'id,vector' line from train.csv or test.csv."""
    comma_idx = line.find(",")
    if comma_idx == -1:
        raise ValueError(f"malformed CSV line (no comma found): {line[:50]}")
    row_id = int(line[:comma_idx])
    vec = parse_vector_string(line[comma_idx + 1:])
    return row_id, vec


def _resolve_file_path(path: str | Path, filename: str) -> Path:
    p = Path(path)
    if p.is_dir():
        return p / filename
    if p.name == filename:
        return p
    return p.parent / filename


def info(name: str, require_file: bool = True) -> DatasetInfo:
    """Read dataset metadata from files, or from the registry if allowed and not downloaded."""
    reg = registry().get("datasets", {}).get(name)
    path = dataset_path(name)
    train_file = path / "train.csv" if path.is_dir() else path
    if not (path.exists() and train_file.exists()):
        if require_file or reg is None:
            hint = "" if reg else f" (and {name!r} is not in config/datasets.toml)"
            raise ConfigError(f"dataset not found: {path}{hint}. Run the download step first.")
        return DatasetInfo(
            name=name,
            path=str(path),
            source="registry",
            rows=reg["rows"],
            dim=reg["dim"],
            distance=reg.get("distance", "cosine"),
            metric=_metric(reg.get("distance", "cosine")),
            point_type="float32",
            n_queries=reg.get("queries"),
            gt_k=reg.get("gt_k"),
            median_radius=reg.get("median_radius"),
        )

    # File exists: verify with manifest or first line if available
    manifest_file = path / "manifest.json"
    rows = reg["rows"] if reg else None
    dim = reg["dim"] if reg else None
    n_queries = reg.get("queries") if reg else None
    gt_k = reg.get("gt_k") if reg else None
    distance = reg.get("distance", "cosine") if reg else "cosine"
    median_radius = reg.get("median_radius") if reg else None

    if manifest_file.exists():
        try:
            m = json.loads(manifest_file.read_text(encoding="utf-8"))
            rows = m.get("train_rows", rows)
            dim = m.get("dimension", dim)
            n_queries = m.get("queries", n_queries)
            gt_k = m.get("neighbors_per_query", gt_k)
        except Exception:
            pass

    if dim is None or rows is None:
        with open(train_file, "r", encoding="utf-8") as f:
            header = f.readline()
            first_line = f.readline()
            if first_line and dim is None:
                _, first_vec = parse_csv_line(first_line)
                dim = len(first_vec)
            if rows is None:
                count = 1 if first_line else 0
                for _ in f:
                    count += 1
                rows = count

    return DatasetInfo(
        name=name,
        path=str(path),
        source="file",
        rows=int(rows),
        dim=int(dim),
        distance=distance,
        metric=_metric(distance),
        point_type="float32",
        n_queries=int(n_queries) if n_queries is not None else None,
        gt_k=int(gt_k) if gt_k is not None else None,
        median_radius=float(median_radius) if median_radius is not None else None,
    )


def to_float32(chunk: np.ndarray) -> np.ndarray:
    if chunk.dtype == np.float32:
        return chunk
    return chunk.astype(np.float32)


def iter_train(path: str | Path, chunk_rows: int) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (first_row, float32 array) chunks from train.csv."""
    train_file = _resolve_file_path(path, "train.csv")
    with open(train_file, "r", encoding="utf-8") as f:
        header = f.readline()  # skip header
        if not header.startswith("id"):
            # in case no header
            f.seek(0)
        chunk_vecs: list[np.ndarray] = []
        chunk_start = 0
        current_row = 0
        for line in f:
            line = line.strip()
            if not line:
                continue
            row_id, vec = parse_csv_line(line)
            if not chunk_vecs:
                chunk_start = row_id
            chunk_vecs.append(vec)
            current_row += 1
            if len(chunk_vecs) >= chunk_rows:
                yield chunk_start, np.array(chunk_vecs, dtype=np.float32)
                chunk_vecs = []
        if chunk_vecs:
            yield chunk_start, np.array(chunk_vecs, dtype=np.float32)


def read_rows(path: str | Path, key: str, rows: list[int]) -> np.ndarray:
    """Read specific row indices from train.csv or test.csv."""
    filename = f"{key}.csv"
    csv_file = _resolve_file_path(path, filename)
    target_set = set(rows)
    max_target = max(rows) if rows else -1
    found: dict[int, np.ndarray] = {}

    with open(csv_file, "r", encoding="utf-8") as f:
        header = f.readline()
        if not header.startswith("id"):
            f.seek(0)
        for line in f:
            line = line.strip()
            if not line:
                continue
            comma_idx = line.find(",")
            row_id = int(line[:comma_idx])
            if row_id in target_set:
                vec = parse_vector_string(line[comma_idx + 1:])
                found[row_id] = vec
                if len(found) == len(target_set):
                    break
            if row_id > max_target:
                break

    missing = set(rows) - set(found)
    if missing:
        raise ConfigError(f"{csv_file}: missing rows: {sorted(missing)[:5]}")

    return np.array([found[r] for r in rows], dtype=np.float32)


def queries(path: str | Path, n: int | None = None) -> np.ndarray:
    """Read test vectors from test.csv. If n is given, read the first n queries."""
    test_file = _resolve_file_path(path, "test.csv")
    vecs: list[np.ndarray] = []
    with open(test_file, "r", encoding="utf-8") as f:
        header = f.readline()
        if not header.startswith("id"):
            f.seek(0)
        for line in f:
            line = line.strip()
            if not line:
                continue
            _, vec = parse_csv_line(line)
            vecs.append(vec)
            if n is not None and len(vecs) >= n:
                break
    return np.array(vecs, dtype=np.float32)


def ground_truth_with_distances(path: str | Path, n_queries: int | None = None,
                                max_k: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Read ground_truth.csv (query_id, rank, neighbor_id, distance).

    Returns (ids, distances), both of shape (n_queries, max_k); missing cells are -1 / nan.
    Rows are sorted by query_id, so reading stops after the last wanted query.
    """
    gt_file = _resolve_file_path(path, "ground_truth.csv")
    ids_map: dict[int, dict[int, tuple[int, float]]] = {}
    with open(gt_file, "r", encoding="utf-8") as f:
        r = csv.reader(f)
        next(r, None)  # header
        for row in r:
            if not row:
                continue
            qid = int(row[0])
            if n_queries is not None and qid >= n_queries:
                break
            rank = int(row[1])
            if rank >= max_k:
                continue
            dist = float(row[3]) if len(row) > 3 and row[3] != "" else float("nan")
            ids_map.setdefault(qid, {})[rank] = (int(row[2]), dist)

    actual_n = n_queries if n_queries is not None else (max(ids_map) + 1 if ids_map else 0)
    ids = np.full((actual_n, max_k), fill_value=-1, dtype=np.int64)
    dists = np.full((actual_n, max_k), fill_value=np.nan, dtype=np.float64)
    for qid, ranks in ids_map.items():
        if qid < actual_n:
            for rank, (nid, d) in ranks.items():
                ids[qid, rank] = nid
                dists[qid, rank] = d
    return ids, dists


def ground_truth(path: str | Path, n_queries: int | None = None, max_k: int = 100) -> np.ndarray:
    """Read ground_truth.csv: returns (n_queries, max_k) int64 matrix of true neighbor IDs."""
    return ground_truth_with_distances(path, n_queries, max_k)[0]
