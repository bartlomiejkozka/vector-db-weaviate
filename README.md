# Advanced Database Systems — Vector Database Project (Weaviate)

Benchmark environment for Weaviate under the class's **Common Baseline**: same
VIBE datasets, same resource limits (4 pinned cores, 8 GB RAM, swap off), same
loading order, CLI and result files as every other group.

| Docs checklist | Section |
|---|---|
| 1. Choice of technology | [1](#1-choice-of-technology) |
| 2. Architecture | [2](#2-architecture) |
| 3. Prerequisites | [3](#3-prerequisites) |
| 4. Installation and setup | [4](#4-installation-and-setup) |
| 5. Design and implementation | [5](#5-design-and-implementation) |
| 6. Goals and queries | [6](#6-goals) |
| 7. Roles | [7](#7-team-roles) |
| 8. Results | [8](#8-results) |
| 9. User manual / reproducing results | [9](#9-user-manual) |
| 10. Self-evaluation | [10](#10-self-evaluation) |

## 1. Choice of technology

| Component | Version | Why |
|---|---|---|
| [Weaviate](https://weaviate.io/) | 1.40.1 (`cr.weaviate.io/semitechnologies/weaviate:1.40.1`) | open-source (BSD-3) vector database; HNSW, flat and HFresh indexes, optional quantization (RQ/PQ/BQ/SQ) |
| Python | 3.12.12 (`python:3.12.12-slim-bookworm`) | VIBE files are HDF5, read with `h5py` |
| weaviate-client | 4.23.1 | official client, gRPC for import and search |
| h5py / numpy / requests / docker | 3.16.0 / 2.5.4 / 2.34.2 / 7.1.0 | dataset access, download, container memory peak |
| Docker Compose | v2 | one command per step; Podman with `podman compose` works the same way |

All versions are pinned in [docker-compose.yml](docker-compose.yml), [Dockerfile](Dockerfile) and [requirements.txt](requirements.txt).

## 2. Architecture

Weaviate is a server system, so (Common Baseline §2) the database runs in its
own container with the baseline limits and the client runs in a second
container with its own core.

```
 host: ./data (HDF5)   ./results (CSV, logs)   ./config (TOML/env)
          │ ro                │ rw                   │ ro
┌─────────▼──────────────────▼─────────────────────▼───┐        ┌──────────────────────────────────┐
│ client container (cpuset CLIENT_CPUS, default 4)     │  gRPC  │ weaviate container               │
│  download │ setup (schema→load→index→check) │ db     │───────▶│  cpuset 0-3, mem 8g, swap off    │
│  /data  /results  /db (ro, for sizes)                │  REST  │  GOMAXPROCS=4, GOMEMLIMIT=6800MiB│
│                                                      │───────▶│  /db  (volume weaviate_db)       │
│  docker.sock ── memory.peak / restart ───────────────┼───────▶│  :2112 Prometheus (load/index)   │
└──────────────────────────────────────────────────────┘        └──────────────────────────────────┘
```

| Path in container | Content | Mode |
|---|---|---|
| `/data` | downloaded `<dataset>.hdf5` | read-write in `download`, read-only elsewhere |
| `/db` | Weaviate data (`PERSISTENCE_DATA_PATH`) | read-write in Weaviate, read-only in the client (size measurement) |
| `/results` | `build.csv`, `search.csv`, `runs/*.json` | read-write |

## 3. Prerequisites

- Linux or macOS with Docker (Engine or Desktop) and Docker Compose v2, or Podman with `podman compose`.
- Docker Desktop: the VM needs **≥ 5 CPUs** (4 for Weaviate + 1 for the client) and **~10 GB RAM**.
- Disk: about 3× the raw dataset size (glove 3 GB … arxiv 12 GB) plus the image (~0.5 GB).
- `make` (optional, only a wrapper around `docker compose`).
- Internet access for the image and dataset download.

## 4. Installation and setup

```bash
git clone <repo-url> && cd <repo>
cp .env.example .env            # adjust CPU ids / dataset if needed
docker compose build            # client image
docker compose up -d --wait weaviate
```

## 5. Design and implementation

### 5.1 Repository layout

```
config/weaviate.env     Weaviate server environment (static)
config/datasets.toml    VIBE registry: url, rows, dim, distance, size, sha256
config/profiles.toml    index profiles, selection rules, memory estimator, ingest/timing/metrics
scripts/                download, ddl, load, index, check, build (all steps), show_config, benchmark (M2)
src/wvbench/            implementation (settings, sizing, resolve, dataset, schema, ingest, indexing, check, metrics, results, cli)
tests/                  unit tests of the configuration logic
results/                build.csv, search.csv, runs/*.json (committed)
db                      CLI entry point
```

### 5.2 Database design (DDL)

One collection per dataset. Baseline table name = file name without extension
with `-` → `_`; **Weaviate always capitalises the first letter**, so
`glove_200_cosine` is stored as `Glove_200_cosine`.

| Baseline column | Type | Weaviate | Meaning |
|---|---|---|---|
| `id` | 64-bit integer | object UUID = `UUID(int=row)`; with `schema.store_row_id = true` (default) also the `INT` property `row_id` | 0-based row position in `train`, equals the ids in `neighbors` |
| `vector` | float32, length d | self-provided named vector `vector` | the embedding |

`id` is a reserved name in Weaviate (it is always the UUID), so the row number is
encoded in the UUID. That makes "return ids only" free: queries return no
properties and the id is decoded from the UUID. `row_id` is a plain stored copy.
It has no inverted index by default (`row_id_filterable = false`), because a
filterable index on a unique integer cost 448 MB of disk on glove-200 and nothing
reads it. `store_row_id = false` drops the property entirely.

The DDL lives in [src/wvbench/schema.py](src/wvbench/schema.py) in two marked parts,
`=== SCHEMA PART ===` (collection + columns) and `=== INDEX PART ===` (index type
and every parameter); `scripts/ddl.py` prints both and (re)creates the collection
(re-running drops and recreates it).

**Index after loading.** Weaviate cannot create a vector index on an existing
collection: the index definition is part of the collection and the graph is
built while objects are inserted. This is the baseline's DDL exception; we offer
two timing modes, chosen by `ASYNC_INDEXING` in `.env`:

| Mode | `ASYNC_INDEXING` | `ingest_s` | `build_s` |
|---|---|---|---|
| `async` (default) | `true` | start of loading → last object stored | end of loading → index queue empty on every shard (vectors are queued at insert time and indexing already starts while loading runs) |
| `sync` | `false` | load + index (baseline DDL exception) | empty |

### 5.3 Weaviate server configuration ([config/weaviate.env](config/weaviate.env), [docker-compose.yml](docker-compose.yml))

| Variable | Value | Reason |
|---|---|---|
| `PERSISTENCE_DATA_PATH` | `/db` | baseline path |
| `GOMAXPROCS` | `4` | = pinned cores; index build uses at most 4 threads |
| `GOMEMLIMIT` | `6800MiB` | ~85% of the 8 GiB limit (Weaviate docs: 80–90%); GC works harder before the OOM killer |
| `LIMIT_RESOURCES` | `false` | when true it overrides `GOMEMLIMIT` and uses cores − 1 |
| `ASYNC_INDEXING` | `true` / `false` | timing mode, see 5.2 |
| `DEFAULT_VECTORIZER_MODULE`, `ENABLE_MODULES` | `none`, empty | only self-provided embeddings |
| `DEFAULT_QUANTIZATION` | `none` | compression only when a profile asks for it |
| `AUTOSCHEMA_ENABLED` | `false` | no implicit schema changes |
| `QUERY_MAXIMUM_RESULTS` | `10000` | k = 100 with headroom |
| `PERSISTENCE_HNSW_MAX_LOG_SIZE` | `1GiB` | docs: close to the graph size (0.1–1.3 GB here) |
| `PROMETHEUS_MONITORING_ENABLED` | `true` | RSS sampling during load/index only |
| `DISABLE_TELEMETRY`, `LOG_LEVEL=warning`, anonymous access | | less noise |

### 5.4 Index configuration: profiles chosen by dataset size ([config/profiles.toml](config/profiles.toml))

The index type and parameters are free for each group, and the right values
depend on the dataset size, so the configuration is chosen **automatically from
the number of rows and the dimension**, and **every value can be overridden by
hand**.

1. **Selection rules** (first match wins) on `raw_gb = rows × dim × 4 / 1e9`
   (also `min/max_dim`, `min/max_rows`):

   | Profile | Rule | Index | `maxConnections` | `efConstruction` | Datasets |
   |---|---|---|---|---|---|
   | `small` | raw ≤ 1.5 GB | HNSW | 48 | 256 | glove-200 |
   | `medium` | raw ≤ 3 GB | HNSW | 32 | 192 | celeba-2048, landmark-768 |
   | `large` | raw ≤ 5.34 GB | HNSW | 24 | 128 | arxiv-768, inaturalist-2048 |

   Smaller datasets get a denser graph (higher recall at the same `ef`), larger ones
   a sparser graph to stay within memory and keep the 4-core build time reasonable.
   These are starting values to be tuned empirically.

2. **Memory estimator** decides whether a configuration fits the container:
   - `simple`: `vector_bytes × 1.5 ≤ 8 GB`. With no quantization and a full cache this is exactly the baseline rule *raw × 1.5 ≤ container RAM*.
   - `detailed` (default): `(vector_bytes + rows × 2 × maxConnections × bytes_per_link) × 1.25 ≤ 8 GB × 0.85`. Here `bytes_per_link` is 10 B by default (Weaviate docs: ~8–10 B per connection).
   - `vector_bytes` accounts for quantization and for `vector_cache_max_objects`.

3. **Oversize policy.** When no rule matches or the estimate does not fit:
   - `reject` (default): the run stops. hotpotqa-640 (13.4 GB) is rejected, as in the baseline.
   - `fallback`: a profile from the table below is used instead.

   | Fallback profile | What it does |
   |---|---|
   | `hnsw_rq8`, `hnsw_rq4` | HNSW + rotational quantization (4× / 8× smaller vectors in RAM, full vectors on disk) |
   | `hnsw_pq`, `hnsw_sq`, `hnsw_bq` | HNSW + product / scalar / binary quantization |
   | `hfresh` | Weaviate's cluster-based, disk-oriented index (SPFresh, RQ 1-bit) |
   | `flat` | no index, exact search (the baseline's "no index" reference); can also be chosen manually |

4. **Defaults shared by all profiles** (all overridable):
   - `distance = auto`: taken from the file, and "normalized"/"any" → cosine.
   - `quantizer = none`.
   - `vector_cache_max_objects = 1e12`: everything in RAM. A value below the row count keeps part of the vectors on disk.
   - `ef = -1`: dynamic. The benchmark sets explicit values for its sweep, because `ef` can be changed without a rebuild.

**Precedence** (later wins): `[defaults]` → profile (automatic, or manual via
`--profile`, `WVB_PROFILE` or `profile = "..."` in `[overrides."<dataset>"]`) →
`[overrides."<dataset>"]` → `WVB_PARAMS="k=v,k=v"` → `--param k=v`. Keys with a dot
address other sections, e.g. `--param ingest.mode=server_side`. Unknown keys are
an error. Print the resolved configuration without touching the database:

```bash
docker compose run --rm --no-deps benchmark python scripts/show_config.py --all
```

### 5.5 Populating (baseline §6)

`docker compose run --rm setup <dataset>` runs the steps in the baseline order. Each step also exists as its own script.

1. **Download** (`scripts/download.py`):
   - fetches the file into `/data` through a `.part` file
   - prints the size and sha256 and compares them with [config/datasets.toml](config/datasets.toml)
2. **Schema** (`scripts/ddl.py`):
   - drops the collection, restarts Weaviate so the container memory peak starts from zero, then creates the collection
3. **Load** (`scripts/load.py`):
   - reads `train` in chunks of 50,000 rows
   - converts uint8 → float32 only when needed (no other preprocessing)
   - sends the objects in one of three `ingest.mode`s:
     - `client_fixed` (default): client-side batches of `batch_size` with `concurrent_requests`
     - `client_dynamic`: the client adapts the batch size
     - `server_side`: Weaviate's server-side batching. One gRPC stream; the server tells the client how many objects to send next.
   - any failed object stops the run with a non-zero exit code
4. **Index** (`scripts/index.py`):
   - waits until the vector queue is empty on every shard
   - measures index and database size on disk
5. **Check** (`scripts/check.py`):
   - row count equals the number of train rows
   - the dimension matches
   - 10 random ids (seed 42) return the same vectors as the file
6. **Result**: one row in `results/build.csv`, plus `results/runs/<time>_build_<dataset>.json`. The JSON holds the resolved configuration, server env, versions, CPU, RAM, OS and date.

### 5.6 Measurements

| Quantity | How |
|---|---|
| ingest_s / build_s | `time.perf_counter()` in the client, see 5.2 |
| peak_mem_mb | cgroup `memory.peak` of the Weaviate container (container memory peak), read through the Docker socket. Weaviate is restarted before loading, so the peak covers load + index (and later queries). Counts the container's page cache too. Fallback: Prometheus `process_resident_memory_bytes`. |
| RSS sampling | Prometheus every 0.5 s **only during load/index**. During search it is never polled, because scraping `/metrics` next to millisecond queries would distort p99. |
| index_mb | HNSW commit logs/snapshots, compressed vectors and HFresh/flat files in the collection directory |
| db_mb | whole `/db` after loading and indexing |

## 6. Goals

All goals are invoked through a single unified CLI: `db <goal> <params...>`. The dataset is specified via `--dataset` or the `WVB_DATASET` environment variable (default: `cohere-small-100k`).

### Summary of Goals

| # | Goal | Parameters | Description | Example |
|---|---|---|---|---|
| **1** | KNN | `<id> <k>` | $k$ nearest neighbors of stored vector `<id>`, excluding the vector itself ($k \in \{10, 100\}$). | `db 1 0 10` |
| **2** | Radius search | `<id> <radius>` | All vectors within cosine distance `<radius>` of stored vector `<id>`, nearest first (at most 100 results). | `db 2 0 0.142` |
| **4** | Spherical K-means | `<clusters> <iterations>` | Spherical K-means ($K=100$, 20 iterations) initialized with vectors 0..99, normalized to unit length. Prints `cluster_id size` and stores `cluster_id` per vector. | `db 4 100 20` |
| **5** | Cluster lookup | `<id>` | Prints the `cluster_id` (0..99) of stored vector `<id>`. | `db 5 0` |
| **6** | Filtered KNN | `<id> <k>` | $k$ nearest neighbors inside the vector's cluster ($k=10$), excluding vector itself. | `db 6 0 10` |
| **7** | Distance | `<id_a> <id_b>` | Cosine distance between two stored vectors. | `db 7 0 99999` |
| **8** | Benchmark query | `<n_queries> <k>` | First $n$ test queries, computing Recall@k against `ground_truth.csv`. | `db 8 1000 10` |

### Detailed Implementation, Database Queries, and Logic

#### 6.1 Goal 1: K-Nearest Neighbors (KNN) — `db 1 <id> <k>`
* **Purpose:** Find the $k$ nearest neighbors of a stored vector with index `<id>`, excluding the query vector itself ($k \in \{10, 100\}$).
* **Logic behind the goal:**
  1. The vector for `<id>` is retrieved from Weaviate by fetching object `UUID(int=id)` with `include_vector=True` (or fallback to `train.csv`).
  2. Because the query vector itself is stored in the database, a query with `limit=k` could return the query vector at distance $\approx 0$ as the first result. To ensure exactly $k$ distinct neighbors, the query is executed with `limit=k+1`.
  3. When parsing results, the entry with `row_id == stored_id` is filtered out.
  4. Queries set `return_properties=[]`, meaning Weaviate transfers only the UUID and distance metadata over gRPC. The integer row ID is decoded directly from the 128-bit UUID (`uuid.int`), eliminating property retrieval overhead.
* **Weaviate Database Query (Python v4 API):**
  ```python
  res = coll.query.near_vector(
      near_vector=query_vector,
      target_vector="vector",
      limit=k + 1,
      return_properties=[],
      return_metadata=MetadataQuery(distance=True),
  )
  ```
* **Output Format:** Lines of `<id> <distance>`, sorted ascending by distance.
  ```bash
  docker compose run --rm benchmark db 1 0 10
  ```

#### 6.2 Goal 2: Radius Search — `db 2 <id> <radius>`
* **Purpose:** Retrieve all stored vectors within cosine distance `<radius>` of vector `<id>`, nearest first (up to 100 results, excluding self).
* **Logic behind the goal:**
  1. The stored query vector is retrieved by ID.
  2. Weaviate natively supports distance filtering in vector search using the `distance` parameter of `near_vector`.
  3. The query is executed with `distance=radius` and `limit=101`. Any result matching `stored_id` is discarded, and at most 100 results are emitted.
* **Weaviate Database Query:**
  ```python
  res = coll.query.near_vector(
      near_vector=query_vector,
      target_vector="vector",
      distance=radius,
      limit=101,
      return_properties=[],
      return_metadata=MetadataQuery(distance=True),
  )
  ```
* **Output Format:** Lines of `<id> <distance>`, sorted ascending by distance.
  ```bash
  docker compose run --rm benchmark db 2 0 0.142
  ```

#### 6.3 Goal 4: Spherical K-Means — `db 4 <clusters> <iterations>`
* **Purpose:** Partition the dataset into $K=100$ clusters over 20 iterations using spherical K-means with deterministic centroid initialization.
* **Logic behind the goal:**
  1. **Unit Normalization:** Cosine distance corresponds to dot product on vectors normalized to unit Euclidean length: $x' = x / \|x\|_2$. All dataset vectors are $L_2$-normalized.
  2. **Initialization:** Centroids $C_0, \dots, C_{K-1}$ are initialized deterministically using the first $K$ vectors ($i \in \{0, \dots, K-1\}$).
  3. **Expectation-Maximization:** In each iteration:
     * *Assignment:* Vectors are assigned to the centroid maximizing dot product: $\arg\max_k (X' \cdot C^T)$ in chunked batches of 20,000 to conserve RAM.
     * *Update:* Each centroid is recalculated as the sum of assigned points and re-normalized to unit length: $C_k = \sum_{x \in S_k} x / \|\sum_{x \in S_k} x\|_2$.
  4. **Persistence:** Cluster labels are saved locally to `results/clusters/<dataset>.npy` and metadata (runtime, memory peak) to `<dataset>.json`. Furthermore, `cluster_id` is batch-updated in Weaviate for hybrid filtering queries.
* **Output Format:** Lines of `<cluster_id> <size>` (sorted by cluster ID 0..99).
  ```bash
  docker compose run --rm benchmark db 4 100 20
  ```

#### 6.4 Goal 5: Cluster Lookup — `db 5 <id>`
* **Purpose:** Return the assigned `cluster_id` (0..99) for a given vector `<id>`.
* **Logic behind the goal:**
  1. First attempts reading from the precomputed local cluster assignment file `results/clusters/<dataset>.npy` for instantaneous $O(1)$ response.
  2. If not found locally, queries Weaviate by object UUID requesting only the `cluster_id` property.
* **Weaviate Database Query:**
  ```python
  obj = coll.query.fetch_object_by_id(
      ds.row_uuid(stored_id),
      return_properties=["cluster_id"],
  )
  cluster_id = obj.properties["cluster_id"]
  ```
* **Output Format:** Single integer `<cluster_id>`.
  ```bash
  docker compose run --rm benchmark db 5 0
  ```

#### 6.5 Goal 6: Cluster-Filtered KNN — `db 6 <id> <k>`
* **Purpose:** Find the $k$ nearest neighbors of vector `<id>` ($k=10$) constrained strictly within its own cluster, excluding itself.
* **Logic behind the goal:**
  1. Identifies the cluster ID $c$ of vector `<id>` (via Goal 5).
  2. Demonstrates Weaviate's hybrid execution capabilities: combining vector similarity search (`near_vector`) with inverted index metadata filtering (`Filter.by_property("cluster_id").equal(c)`).
  3. Weaviate leverages its inverted index on the `cluster_id` property to filter candidate vectors during or after graph traversal.
  4. If Weaviate is offline, a vectorized exact fallback computes cosine distances across cluster members stored in `.npy`.
* **Weaviate Database Query:**
  ```python
  res = coll.query.near_vector(
      near_vector=query_vector,
      target_vector="vector",
      filters=Filter.by_property("cluster_id").equal(cluster_id),
      limit=k + 1,
      return_properties=[],
      return_metadata=MetadataQuery(distance=True),
  )
  ```
* **Output Format:** Lines of `<id> <distance>`, sorted ascending by distance.
  ```bash
  docker compose run --rm benchmark db 6 0 10
  ```

#### 6.6 Goal 7: Pairwise Cosine Distance — `db 7 <id_a> <id_b>`
* **Purpose:** Compute the exact cosine distance between two stored vectors `<id_a>` and `<id_b>`.
* **Logic behind the goal:**
  1. Fetches both vectors from Weaviate using `fetch_object_by_id` with `include_vector=True` (or reads them from `train.csv`).
  2. Computes the cosine distance formula:
     $$\text{dist}(a, b) = 1 - \frac{a \cdot b}{\|a\|_2 \|b\|_2}$$
  3. Verifies numerical stability and clips results to $[0.0, 2.0]$.
* **Weaviate Database Query:**
  ```python
  obj_a = coll.query.fetch_object_by_id(ds.row_uuid(id_a), include_vector=True)
  obj_b = coll.query.fetch_object_by_id(ds.row_uuid(id_b), include_vector=True)
  vec_a = obj_a.vector["vector"]
  vec_b = obj_b.vector["vector"]
  ```
* **Output Format:** Single float rounded to 6 decimal places.
  ```bash
  docker compose run --rm benchmark db 7 0 99999
  ```

#### 6.7 Goal 8: Benchmark Query & Recall Evaluation — `db 8 <n_queries> <k>`
* **Purpose:** Execute the first $n$ test queries ($n=1000, k \in \{10, 100\}$) against the collection and evaluate accuracy (Recall@k) against `ground_truth.csv`.
* **Logic behind the goal:**
  1. Loads test vectors $Q_0, \dots, Q_{n-1}$ from `test.csv` and ground truth nearest neighbor IDs from `ground_truth.csv`.
  2. For each query vector, issues a `near_vector` search with `limit=k` and `return_properties=[]`.
  3. Extracts returned IDs from UUIDs and calculates the set overlap with the true $k$ nearest neighbors:
     $$\text{Recall@}k = \frac{|\text{Retrieved}_k \cap \text{GroundTruth}_k|}{k}$$
  4. Averages recall across all $n$ queries to produce the overall retrieval quality metric.
* **Weaviate Database Query:**
  ```python
  res = coll.query.near_vector(
      near_vector=test_vecs[i],
      target_vector="vector",
      limit=k,
      return_properties=[],
  )
  retrieved_ids = {ds.uuid_row(o.uuid) for o in res.objects}
  ```
* **Output Format:** Single float representing average Recall@k.
  ```bash
  docker compose run --rm benchmark db 8 1000 10
  ```

## 7. Team roles

| Name | Role | Responsibilities |
|---|---|---|
| TBD | TBD | TBD |
| TBD | TBD | TBD |

## 8. Results

`results/build.csv` and `results/search.csv` use the baseline columns:

- `build.csv`: group, system, version, dataset, ingest_s, build_s, index_mb, db_mb, peak_mem_mb, cpu, cores, ram_gb, date, kmeans_s
- `search.csv`: group, system, version, dataset, k, setting_name, setting_value, recall, p50_ms, p95_ms, p99_ms, db_p50_ms, db_p95_ms, db_p99_ms, qps, peak_mem_mb

*To be filled after the runs.*

## 9. User manual

### Commands

```bash
docker compose build                                    # client image
docker compose up -d --wait weaviate                    # database
docker compose run --rm download glove-200-cosine       # 1. download (size + sha256)
docker compose run --rm setup glove-200-cosine          # 2-5. schema, load, index, check -> build.csv
docker compose run --rm benchmark db 1 0 10             # goal 1 (WVB_DATASET from .env)
docker compose run --rm benchmark db 1 0 10 --dataset glove-200-cosine
```

Single steps and options:

```bash
docker compose run --rm benchmark python scripts/ddl.py   <dataset>
docker compose run --rm benchmark python scripts/load.py  <dataset>
docker compose run --rm benchmark python scripts/index.py <dataset>
docker compose run --rm benchmark python scripts/check.py <dataset>
docker compose run --rm benchmark python scripts/benchmark.py <dataset> [--values 16,32,64,128,256]
docker compose run --rm --no-deps benchmark python scripts/show_config.py <dataset> [--json]

# options of setup / ddl / load / index / check / show_config
--profile medium                       # manual profile
--param max_connections=32             # any index parameter
--param ingest.mode=server_side        # any other setting
--param oversize.policy=fallback       # allow a fallback for oversized datasets
--allow-oversize                       # run although the estimate does not fit
```

The same through `make`: `make up`, `make download DS=…`, `make setup DS=… ARGS="--param …"`,
`make benchmark DS=…`, `make db Q="1 0 10"`, `make show-config DS=--all`, `make mem-peak`, `make test`, `make clean`.

### Reproducing the results

1. Docker Desktop: VM with ≥ 5 CPUs and ~10 GB RAM; laptop plugged in, heavy apps closed.
2. `cp .env.example .env` and keep the default limits. `ASYNC_INDEXING=true` is the default timing mode.
3. `docker compose build && docker compose up -d --wait weaviate`
4. For every dataset in the table of 5.4:
   - `docker compose run --rm download <dataset>`
   - `docker compose run --rm setup <dataset>`
5. Results are in `results/build.csv`; the full configuration of each run is in `results/runs/`.

Datasets: `glove-200-cosine`, `celeba-resnet-2048-cosine`, `landmark-nomic-768-normalized`,
`arxiv-nomic-768-normalized`, `inaturalist-resnet-2048-cosine`
(`hotpotqa-harrier-640-normalized` is rejected by the baseline memory rule).

## 10. Self-evaluation

*To be filled after the performance analysis.* Known limitations so far:
- Weaviate cannot build the index strictly after loading. The `async` mode separates the two times, but they overlap.
- The cgroup memory peak includes page cache.
