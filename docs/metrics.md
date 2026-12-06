# Measurements: what we report and how we compute it

This page explains every number in `results/build.csv` and `results/search.csv`. For each
number it gives the Common Baseline definition (§3, §6), how this repository measures it
for Weaviate, and where our method differs from the definition.

Code: [src/wvbench/metrics.py](../src/wvbench/metrics.py), [src/wvbench/pipeline.py](../src/wvbench/pipeline.py),
[src/wvbench/benchmark.py](../src/wvbench/benchmark.py), [src/wvbench/client/api.py](../src/wvbench/client/api.py),
[src/wvbench/server/app.py](../src/wvbench/server/app.py).

## Where things run

```
 client container (1 core, 2 GB)                       database container (4 cores, 12 GB)
 ┌─────────────────────────────────┐   HTTP/JSON    ┌──────────────────────────────────────┐
 │ db CLI / benchmark              │ ─────────────▶ │ query server (wvbench.server) :9000  │
 │   timer around the whole call   │  keep-alive    │   timer around the goal  = db_ms     │
 │   = query time (main number)    │                │        │ gRPC, localhost             │
 │                                 │                │        ▼                             │
 │ populate                        │ ─── gRPC ────▶ │ Weaviate 1.40.1 :8080/:50051  /db    │
 │   reads /data/train.csv         │   batches      │                                      │
 └─────────────────────────────────┘                └──────────────────────────────────────┘
```

## build.csv: one row per populate run

| Column | Definition (Common Baseline) | How we measure it |
|---|---|---|
| `ingest_s` | From the start of loading until the data can be searched, without the download. | Timer in the populate container. It starts before the first chunk of `train.csv` is read and stops when Weaviate reports an empty indexing queue on every shard (`indexing.wait_until_indexed`). It includes parsing the CSV, sending the batches over the network and storing them. With `--index flat` nothing is built, so this is the whole time. |
| `index_s` | Time to build the index after loading. | Empty for `flat` (no index). For `--index hnsw` with `ASYNC_INDEXING=true` it is the time from the end of loading until the HNSW queue is empty. Weaviate already starts building the graph while loading runs, so the two times overlap. With `ASYNC_INDEXING=false` the graph is built during the insert, so it is counted in `ingest_s` (the DDL exception of §4). |
| `index_type` | – | `none (flat, exact)` for the baseline run, `hnsw` (or `hnsw+rq8`) for the extra experiment. |
| `db_mb` | Total size of the database on disk after loading. | The query server sums the file sizes in the collection's directory under `/db` (`/db/<collection>`). If several datasets share the volume, each row still shows only its own dataset. The size of the whole `/db` directory is in the run log (`db_total_mb`). |
| `index_mb` | Size of the index. | Empty for `flat`. For HNSW: HNSW commit logs, snapshots and compressed vectors in the collection directory. |
| `peak_mem_mb` | Peak memory while loading. | The query server samples `memory.current` of its own cgroup every 100 ms, from the start of loading until the data is searchable, and reports the maximum. This covers the whole database container: Weaviate, the query server and the page cache it uses. If sampling gives nothing, the value falls back to the cgroup's `memory.peak` since the container started. |
| `cpu`, `cores`, `ram_gb` | Hardware. | Read inside the database container: CPU model (`HOST_CPU_MODEL` if set, otherwise `/proc/cpuinfo`), the number of pinned cores (`cpuset.cpus.effective`) and the memory limit (`memory.max`). |
| `version`, `date` | – | Weaviate version from `/v1/meta`; UTC date of the run. |
| `ingest_mode` *(extra)* | – | `client_fixed`, `client_dynamic` or `server_side` (see below). |
| `rows` *(extra)* | – | Row count in Weaviate after loading. The check step requires it to equal the number of rows in `train.csv`. |

### Loading modes (`populate --ingest`)

`train.csv` is always read in chunks of 50,000 rows, so the file never has to fit in memory
(§5). The flag only changes how those rows are sent to Weaviate:

- `client` (default, `client_fixed`): the Weaviate client groups objects into batches of a fixed
  size (`ingest.batch_size` = 1000) and sends `ingest.concurrent_requests` = 2 batches at a
  time. We tune these values ourselves, without knowing the server's load.
- `server` (`server_side`): server-side batching. One gRPC stream is open; using an internal
  queue and backpressure, Weaviate tells the client how many objects to send next.
- `dynamic` (`client_dynamic`): client-side batching, but the client adapts the batch size.

### Check after loading (§5)

The populate run fails unless three checks pass:

- The row count equals the number of rows in `train.csv`.
- The dimension matches.
- 10 random ids (seed 42) return exactly the vectors stored in the file.

## search.csv: one row per goal and parameter setting

Protocol (§3):

- **Goal 1:** 200 warm-up queries (not timed), then the first 1,000 test queries three times,
  for k = 10 and k = 100. That makes 3,000 timed queries per k.
- **Every other goal:** its parameter set once as warm-up, then three timed passes.

One call at a time, one thread, ids and distances only.

| Column | Definition | How we measure it |
|---|---|---|
| `mean_ms` *(extra, main number)* | Query time: the mean time of one call, measured by the client around the whole call. | `time.perf_counter()` in the client container around the HTTP request to the query server: serializing the request, the network hop, the work in the database container, then receiving and decoding the JSON answer. The CSV header in §6 has no mean column, so we add it at the end. |
| `p50_ms`, `p95_ms`, `p99_ms` | Percentiles of the same client-side times. | `numpy.percentile` over all timed calls. |
| `db_mean_ms`, `db_p50_ms`, `db_p95_ms`, `db_p99_ms` | Time of the search call inside the database container. | `time.perf_counter()` in the query server around the goal itself: every Weaviate call of the goal (gRPC on localhost) plus the goal's own work, such as merging lists (goal 4), the union of sets (goal 6) or statistics (goal 11). Receiving and sending the HTTP request are not included. |
| `recall` | Goal 1 only: recall@k against the ground truth. | Computed by the client from `ground_truth.csv`. A returned id counts if it is one of the k true neighbors, or if its distance equals the true distance at the same rank within 1e-5 (a tie). With the flat index the expected value is 1.0. |
| `k` | k of the goal | Empty for goals without k (5, 6, 10, 11). |
| `setting_name`, `setting_value` | Accuracy setting. | `index` / `flat` for the baseline run. For HNSW: `ef` and its value (`-1` = dynamic). |
| `goal`, `params`, `calls` *(extra)* | – | Goal number, a description of the parameter set, and the number of timed calls. |
| `n_results` *(extra)* | – | Mean number of results per call. For goals 6 and 11 this is the counted number. |

### Why there is an extra hop, and why we accept it

Weaviate is a server system, so the client could call it directly over gRPC. We put a small
query server (wrapper) in front of it inside the database container for three reasons:

1. To measure `db_*` inside the database container (§2, §3).
2. To compute the statistics of goal 11 on the database side, as §7 asks: Weaviate cannot
   aggregate the distances of a vector search itself.
3. To run the multi-search goals (3, 4, 6, 10, 11) next to the database. Only the final
   result crosses the network.

The cost is one extra HTTP hop on localhost-like container networking: `mean_ms − db_mean_ms`.
It was about 1 ms per call on a laptop. Every group pays a client–server hop, as the baseline
says (§2 "Comparability").

## "No index" with Weaviate

Weaviate always asks for a vector index configuration when a collection is created. The
baseline asks for no index, so we use Weaviate's `flat` index without quantization. It builds
no structure: every search scans all stored vectors and computes the exact cosine distance.
This makes every search exact, with no accuracy setting, as §3 requires. Goal 1 checks it:
recall is 1.0.

`--index hnsw` is an extra experiment. It shows how fast Weaviate is with its graph index, at
a recall below 1.0. It is reported with `index_type = hnsw` and must not be mixed with the
baseline comparison.

## Distances

Every collection uses Weaviate's `cosine` distance: 1 − cosine similarity, from 0 to 2. This
is the same as the `distance` column of `ground_truth.csv`. Vectors are stored exactly as in
`train.csv` (float32, not normalized), and Weaviate normalizes them internally for cosine.
Radii for goals 5, 6, 10 and 11 are the per-dataset values of §7, stored as `median_radius` in
[config/datasets.toml](../config/datasets.toml).

## Known limitations

- `peak_mem_mb` includes the page cache of the database container. It is an upper bound of
  Weaviate's own memory.
- `db_ms` includes the goal's own work in Python (merging, set union, statistics), not only
  the Weaviate call. For goals 2, 5 and 7 that work is negligible.
- Range searches without a result limit (goals 6, 10, 11) must return every vector in the
  sphere. In Weaviate a search with limit = all rows took about 115 ms on cohere-small-100k,
  against about 20 ms with a small limit. So we search with limit 1,000 first. Only if the
  answer is full do we repeat with a limit 8 times larger (`queries.within`). The result stays
  exact (fewer hits than the limit means the sphere is complete), and goals 6 and 11 went from
  about 1,150 ms to about 210 ms.
