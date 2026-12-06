"""The goals (Common Baseline §7) as pure functions.

Every goal gets a Backend (two operations: fetch stored vectors by id, and a vector
search with an optional distance threshold) and its command-line parameters, and
returns the lines that `db <goal> ...` prints. The query server runs them inside the
database container against Weaviate; the unit tests run them against numpy.

Goal 1 (check against the ground truth) is driven by the client, because the client
reads the test queries and the ground truth from /data; see wvbench.client.goal1.

All distances are cosine distances (1 - cosine similarity, 0..2), as Weaviate returns
them for a collection with distance "cosine".
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from wvbench.settings import ConfigError

MAX_RESULTS = 100   # goals 5 and 10 return at most 100 results, nearest first
EPS = 1e-6          # distance comparisons: Weaviate's own threshold check allows 1e-6
RANGE_START_LIMIT = 1000   # first result limit of an unbounded range search, see within()


class GoalError(ConfigError):
    """Invalid goal parameters (the CLI exits with code 2)."""


class Backend(Protocol):
    def fetch(self, ids: Sequence[int]) -> np.ndarray:
        """float32 vectors of the stored rows, in the order of ids (GoalError if one is missing)."""

    def search(self, vector: np.ndarray, limit: int, distance: float | None = None) -> list[tuple[int, float]]:
        """Exact (flat) or approximate (hnsw) neighbors as (id, distance), nearest first.
        With distance, only vectors within that cosine distance (inclusive)."""


@dataclass
class Ctx:
    """What the goals need to know about the dataset."""

    rows: int
    max_k: int = 100           # min(100, true neighbors per query of the dataset)


@dataclass
class Result:
    lines: list[str]
    n: int                      # number of results (or the counted number for goals 6 / 11)
    extra: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# Parameter parsing (Common Baseline §7 "Parameters")
# --------------------------------------------------------------------------
def parse_id(s: str, ctx: Ctx, name: str = "id") -> int:
    try:
        v = int(s)
    except ValueError as e:
        raise GoalError(f"{name} must be an integer, got {s!r}") from e
    if not 0 <= v < ctx.rows:
        raise GoalError(f"{name} {v} out of range 0..{ctx.rows - 1}")
    return v


def parse_ids(s: str, ctx: Ctx) -> list[int]:
    """Comma-separated row positions without spaces, e.g. 0,10000,20000. Duplicates are dropped."""
    if not s or " " in s:
        raise GoalError(f"ids must be a comma-separated list without spaces, got {s!r}")
    out: list[int] = []
    for part in s.split(","):
        v = parse_id(part, ctx, "id")
        if v not in out:
            out.append(v)
    return out


def parse_k(s: str, ctx: Ctx) -> int:
    try:
        k = int(s)
    except ValueError as e:
        raise GoalError(f"k must be an integer, got {s!r}") from e
    if not 1 <= k <= ctx.max_k:
        raise GoalError(f"k must be between 1 and {ctx.max_k}")
    return k


def parse_radius(s: str, name: str = "radius") -> float:
    try:
        r = float(s)
    except ValueError as e:
        raise GoalError(f"{name} must be a number, got {s!r}") from e
    if not 0.0 <= r <= 2.0:
        raise GoalError(f"{name} must be a cosine distance between 0 and 2")
    return r


def _arity(params: Sequence[str], n: int, usage: str) -> None:
    if len(params) != n:
        raise GoalError(f"usage: {usage}")


def fmt(dist: float) -> str:
    return f"{dist:.6f}"


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def _all(ctx: Ctx) -> int:
    """Limit for range searches that must not be cut off: every stored row."""
    return ctx.rows


# --------------------------------------------------------------------------
# Goals
# --------------------------------------------------------------------------
def goal2(be: Backend, ctx: Ctx, params: Sequence[str]) -> Result:
    """db 2 <id> <k>: the k nearest neighbors of a stored vector, without the vector itself."""
    _arity(params, 2, "db 2 <id> <k>")
    vid, k = parse_id(params[0], ctx), parse_k(params[1], ctx)
    vec = be.fetch([vid])[0]
    hits = [(i, d) for i, d in be.search(vec, k + 1) if i != vid][:k]
    return Result([f"{i} {fmt(d)}" for i, d in hits], len(hits))


def goal3(be: Backend, ctx: Ctx, params: Sequence[str]) -> Result:
    """db 3 <ids> <k>: k nearest neighbors of EACH member (members leave themselves out).
    Prints `member_id id distance`, k lines per member, nearest first."""
    _arity(params, 2, "db 3 <ids> <k>")
    ids, k = parse_ids(params[0], ctx), parse_k(params[1], ctx)
    vecs = be.fetch(ids)
    lines: list[str] = []
    for m, vec in zip(ids, vecs):
        hits = [(i, d) for i, d in be.search(vec, k + 1) if i != m][:k]
        lines += [f"{m} {i} {fmt(d)}" for i, d in hits]
    return Result(lines, len(lines))


def merge_k_total(per_member: Sequence[Sequence[tuple[int, float]]], exclude: set[int], k: int) -> list[tuple[int, float]]:
    """Goal 4 merge: each id once at its smallest distance, members left out, k smallest overall."""
    best: dict[int, float] = {}
    for hits in per_member:
        for i, d in hits:
            if i in exclude:
                continue
            if i not in best or d < best[i]:
                best[i] = d
    return sorted(best.items(), key=lambda x: (x[1], x[0]))[:k]


def goal4(be: Backend, ctx: Ctx, params: Sequence[str]) -> Result:
    """db 4 <ids> <k>: k nearest neighbors of the SET, k in total."""
    _arity(params, 2, "db 4 <ids> <k>")
    ids, k = parse_ids(params[0], ctx), parse_k(params[1], ctx)
    vecs = be.fetch(ids)
    # k + len(ids) per member: even if every other member is among a member's
    # nearest, k non-members remain after leaving the members out.
    per_member = [be.search(vec, k + len(ids)) for vec in vecs]
    hits = merge_k_total(per_member, set(ids), k)
    return Result([f"{i} {fmt(d)}" for i, d in hits], len(hits))


def goal5(be: Backend, ctx: Ctx, params: Sequence[str]) -> Result:
    """db 5 <id> <radius>: all vectors within the radius (inclusive), the vector itself left out, at most 100."""
    _arity(params, 2, "db 5 <id> <radius>")
    vid, radius = parse_id(params[0], ctx), parse_radius(params[1])
    vec = be.fetch([vid])[0]
    hits = [(i, d) for i, d in be.search(vec, MAX_RESULTS + 1, distance=radius) if i != vid][:MAX_RESULTS]
    return Result([f"{i} {fmt(d)}" for i, d in hits], len(hits))


def within(be: Backend, ctx: Ctx, vec: np.ndarray, radius: float) -> list[tuple[int, float]]:
    """Every stored vector within the radius (no result limit).

    A search with limit = all rows is several times slower in Weaviate than one with a
    small limit, while a sphere usually holds tens of vectors. So we search with a
    moderate limit and only if it comes back full (there may be more) repeat with a
    limit 8x larger. Fewer hits than the limit means every vector within the radius
    was returned, so the result is still exact.
    """
    limit = min(RANGE_START_LIMIT, _all(ctx))
    while True:
        hits = be.search(vec, limit, distance=radius)
        if len(hits) < limit or limit >= _all(ctx):
            return hits
        limit = min(limit * 8, _all(ctx))


def goal6(be: Backend, ctx: Ctx, params: Sequence[str]) -> Result:
    """db 6 <ids> <radius>: how many vectors lie within the radius of at least one member
    (union of the spheres, each vector counted once, members left out). Prints one number."""
    _arity(params, 2, "db 6 <ids> <radius>")
    ids, radius = parse_ids(params[0], ctx), parse_radius(params[1])
    vecs = be.fetch(ids)
    found: set[int] = set()
    for vec in vecs:
        found.update(i for i, _ in within(be, ctx, vec, radius))
    found.difference_update(ids)
    return Result([str(len(found))], len(found))


def midpoint(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Goal 7: a and b scaled to unit length, added, scaled to unit length again."""
    return unit(unit(a) + unit(b))


def goal7(be: Backend, ctx: Ctx, params: Sequence[str]) -> Result:
    """db 7 <id_a> <id_b> <k>: k nearest neighbors of the midpoint of two stored vectors (a and b left out)."""
    _arity(params, 3, "db 7 <id_a> <id_b> <k>")
    a, b = parse_id(params[0], ctx, "id_a"), parse_id(params[1], ctx, "id_b")
    k = parse_k(params[2], ctx)
    va, vb = be.fetch([a, b]) if a != b else (be.fetch([a])[0],) * 2
    hits = [(i, d) for i, d in be.search(midpoint(va, vb), k + 2) if i not in (a, b)][:k]
    return Result([f"{i} {fmt(d)}" for i, d in hits], len(hits))


def goal10(be: Backend, ctx: Ctx, params: Sequence[str]) -> Result:
    """db 10 <id> <r_min> <r_max>: the donut, r_min <= distance <= r_max (both inclusive),
    the vector itself left out, at most 100, nearest first."""
    _arity(params, 3, "db 10 <id> <r_min> <r_max>")
    vid = parse_id(params[0], ctx)
    r_min, r_max = parse_radius(params[1], "r_min"), parse_radius(params[2], "r_max")
    if r_min > r_max:
        raise GoalError("r_min must not be larger than r_max")
    vec = be.fetch([vid])[0]
    # The near hits below r_min have to be dropped, so the search itself cannot stop at 100.
    hits = [(i, d) for i, d in within(be, ctx, vec, r_max) if i != vid and d >= r_min - EPS][:MAX_RESULTS]
    return Result([f"{i} {fmt(d)}" for i, d in hits], len(hits))


def distance_stats(dists: Sequence[float]) -> tuple[int, float, float, float, float]:
    """count, mean, median, standard deviation (population), variance (population)."""
    a = np.asarray(dists, dtype=np.float64)
    if a.size == 0:
        return 0, float("nan"), float("nan"), float("nan"), float("nan")
    return int(a.size), float(a.mean()), float(np.median(a)), float(a.std(ddof=0)), float(a.var(ddof=0))


def goal11(be: Backend, ctx: Ctx, params: Sequence[str]) -> Result:
    """db 11 <ids> <radius>: statistics of the distances of all vectors found within the radius of each
    member (the member itself left out), distances of all members pooled. Prints
    `count mean median stddev variance`."""
    _arity(params, 2, "db 11 <ids> <radius>")
    ids, radius = parse_ids(params[0], ctx), parse_radius(params[1])
    vecs = be.fetch(ids)
    pooled: list[float] = []
    for m, vec in zip(ids, vecs):
        pooled += [d for i, d in within(be, ctx, vec, radius) if i != m]
    count, mean, median, std, var = distance_stats(pooled)
    line = f"{count} {mean:.6f} {median:.6f} {std:.6f} {var:.6f}"
    return Result([line], count)


GOALS: dict[int, tuple[str, str, Callable[[Backend, Ctx, Sequence[str]], Result]]] = {
    2: ("KNN of a stored vector", "db 2 <id> <k>", goal2),
    3: ("KNN of each member of a set", "db 3 <ids> <k>", goal3),
    4: ("KNN of a set, k in total", "db 4 <ids> <k>", goal4),
    5: ("Sphere around a stored vector", "db 5 <id> <radius>", goal5),
    6: ("Union of spheres of a set (count)", "db 6 <ids> <radius>", goal6),
    7: ("KNN of the midpoint of two vectors", "db 7 <id_a> <id_b> <k>", goal7),
    10: ("Donut (range) search", "db 10 <id> <r_min> <r_max>", goal10),
    11: ("Batch analytics of distances", "db 11 <ids> <radius>", goal11),
}


def run(goal: int, be: Backend, ctx: Ctx, params: Sequence[str]) -> Result:
    if goal not in GOALS:
        known = ", ".join(str(g) for g in [1, *GOALS])
        raise GoalError(f"unknown goal {goal}; known goals: {known}")
    return GOALS[goal][2](be, ctx, params)


# --------------------------------------------------------------------------
# Reference implementation (exact, numpy) - used by the unit tests and the checks
# --------------------------------------------------------------------------
class NumpyBackend:
    """Exact cosine search over an in-memory matrix: what Weaviate's flat index computes."""

    def __init__(self, vectors: np.ndarray):
        self.vectors = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        self.unit = self.vectors / np.maximum(norms, 1e-30)

    def fetch(self, ids: Sequence[int]) -> np.ndarray:
        return self.vectors[list(ids)]

    def search(self, vector: np.ndarray, limit: int, distance: float | None = None) -> list[tuple[int, float]]:
        d = 1.0 - self.unit @ unit(vector)
        order = np.lexsort((np.arange(len(d)), d))
        if distance is not None:
            order = order[d[order] <= distance + EPS]
        return [(int(i), float(d[i])) for i in order[:limit]]
