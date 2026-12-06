# Goals (queries)

All goals run through one CLI, `db <goal> <params...>` (Common Baseline §6, §7). The client
sends the goal to the query server in the database container. The server runs it against
Weaviate and returns the printed lines. Goal 1 is the exception: the client drives it itself,
because it reads the test queries and the ground truth from `/data`.

```bash
docker compose run --rm client db <goal> <params...> [--dataset NAME] [--time [N]]
```

- `--dataset`: defaults to `WVB_DATASET` from `.env`.
- `--time N`: runs the call N more times after the first one and prints the client and
  server latency to stderr.
- Exit codes: 0 ok, 2 invalid parameters (for example an id out of range), 1 any other error
  (for example the dataset is not loaded).

Parameters (§7):

| Parameter | Allowed values |
|---|---|
| `<k>` | 1 to 100, and not more than the true neighbors per query of the dataset |
| `<id>`, `<id_a>`, `<id_b>` | Row position, 0 to rows − 1 |
| `<ids>` | Comma-separated row positions without spaces, e.g. `0,10000,20000` |
| `<radius>`, `<r_min>`, `<r_max>` | Cosine distance, 0 to 2; `r_min ≤ r_max` |

Ids are Weaviate object UUIDs: row `r` is stored as `UUID(int=r)`, so a returned UUID gives
the row back with `.int`. Goals that return neighbors of a stored vector leave the vector
itself out.

Logic: [src/wvbench/queries.py](../src/wvbench/queries.py) (pure functions, tested against an
exact numpy implementation in [tests/test_goals.py](../tests/test_goals.py)). Weaviate calls:
[src/wvbench/server/backend.py](../src/wvbench/server/backend.py).

The examples below are real outputs on `cohere-small-100k` with the flat index (exact search).
They match a brute-force numpy computation over `train.csv` line for line.

Benchmark parameter sets (§7, [src/wvbench/benchmark.py](../src/wvbench/benchmark.py)):

- **Test ids:** the 100 ids 0, 1,000, …, 99,000.
- **Set ids:** the 10 ids 0, 10,000, …, 90,000.
- **Radius:** the dataset's `median_radius`.

| Dataset | Radius |
|---|---|
| cohere-small-100k | 0.142 |
| nytimes-256-angular | 0.604 |
| glove-200-angular | 0.563 |
| pubmed-arxiv | 0.269 |
| ccnews-nomic-768-normalized | 0.198 |

---

## Goal 1: check against the ground truth: `db 1 <n_queries> <k>`

**What it does:** sends the first `n_queries` test vectors as KNN queries and computes recall@k
against `ground_truth.csv`. A different id counts if its distance equals the true distance at
the same rank within 1e-5 (ties).

**Weaviate:** one `near_vector(vector, limit=k)` per query (`POST /search`).

**Output:** one number, the mean recall@k. A summary goes to stderr.

```
$ db 1 1000 10 --time 3
1.000000
recall@10 over 1000 queries: 1.000000
query time: n=3000 | client mean 21.008 ms p50 20.975 p99 23.455 | db mean 19.970 ms p50 19.954
```

**Benchmark:** n = 1000, k = 10 and 100, 200 warm-up queries, 3 passes. With
`--full-check` the whole test set is also checked, without timing.

## Goal 2: KNN of a stored vector: `db 2 <id> <k>`

**What it does:** returns the k nearest neighbors of the stored vector, without the vector
itself.

**Weaviate:** `fetch_object_by_id(UUID(int=id), include_vector=True)`, then
`near_vector(vector, limit=k+1)`; the server drops the id itself.

**Output:** `id distance`, nearest first.

```
$ db 2 0 5
2161 0.081188
6424 0.082540
28591 0.089059
23629 0.093248
98845 0.097302
```

**Benchmark:** 100 test ids × k = 10 and 100.

## Goal 3: KNN of each member of a set: `db 3 <ids> <k>`

**What it does:** returns k neighbors for every member; each member leaves itself out.

**Weaviate:** one `fetch_objects(filter id ∈ ids, include_vector=True)`, then one
`near_vector(limit=k+1)` per member.

**Output:** `member_id id distance`, k lines per member, nearest first.

```
$ db 3 0,10000 3
0 2161 0.081188
0 6424 0.082540
0 28591 0.089059
10000 30553 0.111560
10000 9941 0.123712
10000 8679 0.128056
```

**Benchmark:** ids `0,10000,…,90000` × k = 10 and 100. One call per pass.

## Goal 4: KNN of a set, k in total: `db 4 <ids> <k>`

**What it does:** returns the k smallest distances over all members. Each vector is counted
once, at its smallest distance, and members are left out.

**Weaviate:** fetch the members, then `near_vector(limit=k+len(ids))` per member. That limit
guarantees k non-members even if all other members are among the nearest. The server merges
the lists.

**Output:** `id distance`, nearest first.

```
$ db 4 0,10000,20000,30000,40000,50000,60000,70000,80000,90000 5
2161 0.081188
6424 0.082540
28591 0.089059
19683 0.090817
23629 0.093248
```

**Benchmark:** ids `0,10000,…,90000` × k = 10 and 100.

## Goal 5: sphere around a stored vector: `db 5 <id> <radius>`

**What it does:** returns all vectors within the cosine distance `radius` (inclusive), without
the vector itself, at most 100, nearest first.

**Weaviate:** `near_vector(vector, distance=radius, limit=101)`. Weaviate's distance threshold
is inclusive.

**Output:** `id distance`.

```
$ db 5 0 0.142        # 51 results, first lines:
2161 0.081188
6424 0.082540
28591 0.089059
...
```

**Benchmark:** 100 test ids × the dataset's radius. `n_results` in `search.csv` gives the mean
number of hits.

## Goal 6: union of spheres (count): `db 6 <ids> <radius>`

**What it does:** counts the vectors within the radius of at least one member. Each vector is
counted once, and members are left out.

**Weaviate:** fetch the members, then one range search per member with no result limit. The
server calls `near_vector(distance=radius, limit=1000)`; only if the answer is full does it
repeat with limit × 8, up to all rows (`QUERY_MAXIMUM_RESULTS` is above the largest dataset).
The server then builds the union of the id sets.

**Output:** one number.

```
$ db 6 0,10000,20000,30000,40000,50000,60000,70000,80000,90000 0.142
534
```

**Benchmark:** ids `0,10000,…,90000` × the dataset's radius.

## Goal 7: KNN of the midpoint of two vectors: `db 7 <id_a> <id_b> <k>`

**What it does:** returns the k nearest neighbors of the midpoint. a and b are scaled to unit
length, added and scaled to unit length again. a and b themselves are left out.

**Weaviate:** fetch a and b; the server computes the midpoint and runs
`near_vector(midpoint, limit=k+2)`.

**Output:** `id distance`.

```
$ db 7 0 99999 5
61188 0.097254
69728 0.097494
62640 0.100731
83720 0.101592
3489 0.101687
```

**Benchmark:** §7 gives no parameter set for this goal. We use the pairs of goal 17,
`(id, 99999 − id)` for the 10 set ids, × k = 10 and 100.

## Goal 10: donut (range search): `db 10 <id> <r_min> <r_max>`

**What it does:** returns all vectors with `r_min ≤ distance ≤ r_max` (both inclusive), without
the vector itself, at most 100, nearest first.

**Weaviate:** a range search up to `r_max` with no result limit, as in goal 6. The search
cannot stop at 100, because the near hits below `r_min` are dropped afterwards. The server then
filters `≥ r_min` and keeps the first 100.

**Output:** `id distance`.

**Benchmark:** 100 test ids, `r_max` = the dataset's radius, `r_min` = half of it.

## Goal 11: batch analytics: `db 11 <ids> <radius>`

**What it does:** for every member, finds all vectors within the radius (the member itself
left out). It then pools the distances of all members and computes their count, mean, median,
population standard deviation and population variance. A vector near two members counts
twice, once per member.

**Weaviate:** fetch the members, then one range search per member with no result limit. The
statistics are computed by the query server inside the database container (numpy), because
Weaviate cannot aggregate the distances of a vector search.

**Output:** one line, `count mean median stddev variance`.

```
$ db 11 0,10000,20000,30000,40000,50000,60000,70000,80000,90000 0.142
537 0.132663 0.135866 0.009912 0.000098
```

**Benchmark:** ids `0,10000,…,90000` × the dataset's radius.

---

Not implemented (as agreed in class): goal 8 (rejected), 9 (ANN with recall 0.95: to be
dropped), 12 (Monte Carlo: not defined yet), and 13–17 (not part of our current list).
