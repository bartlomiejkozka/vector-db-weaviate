# Advanced Database Systems — Vector Database Project (Weaviate)

Weaviate under the class's **Common Baseline** (version 3, [docs/](docs/)). Every group uses:

- The same datasets: CSV files from [zuzaj/ADB](https://huggingface.co/datasets/zuzaj/ADB).
- The same limits: the database gets 4 pinned cores and 12 GB RAM with swap off; the client
  gets 1 core and 2 GB.
- No vector index, so every search is exact.
- The same CLI `db <goal> <params...>` and the same result files.

| Docs checklist | Section |
|---|---|
| 1. Choice of technology | [1](#1-choice-of-technology) |
| 2. Architecture | [2](#2-architecture) |
| 3. Prerequisites, installation | [3](#3-prerequisites-and-installation) |
| 4. Database design (DDL) | [4](#4-database-design-ddl) |
| 5. Populating | [5](#5-populating) |
| 6. Goals and queries | [6](#6-goals) · [docs/goals.md](docs/goals.md) |
| 7. Measurements | [7](#7-measurements) · [docs/metrics.md](docs/metrics.md) |
| 8. User manual / reproducing results | [8](#8-user-manual) · [local](docs/running-local.md) · [course server](docs/running-server.md) |
| 9. Results | [9](#9-results) |
| 10. Roles, self-evaluation | [10](#10-team-roles) · [11](#11-self-evaluation) |

## 1. Choice of technology

| Component | Version | Why |
|---|---|---|
| [Weaviate](https://weaviate.io/) | 1.40.1 (binary from `cr.weaviate.io/semitechnologies/weaviate:1.40.1`) | open-source (BSD-3) vector database server; exact `flat` index for the baseline, HNSW as an extra |
| Python | 3.12.12 (`docker.io/library/python:3.12.12-slim-bookworm`) | dataset files are CSV; query server, CLI and scripts |
| weaviate-client | 4.23.1 | official client, gRPC for loading and search |
| numpy / requests | 2.5.4 / 2.34.2 | vectors and statistics / client → query server |
| Docker Compose v2 or Podman | – | same `docker-compose.yml` for `docker compose` and `podman compose` |

Versions are pinned in [Dockerfile](Dockerfile) and [requirements.txt](requirements.txt).

## 2. Architecture

Two containers (Common Baseline §2), built from one [Dockerfile](Dockerfile) (targets `db`
and `client`) and wired together by [docker-compose.yml](docker-compose.yml):

```
 host: DATA_DIR (CSV, read-only)       ./results (CSV, run logs)
          │                                   │
┌─────────▼───────────────────────────────────▼──┐           ┌───────────────────────────────────────┐
│ client side  (cpuset 4, 2 GB)                  │           │ database container  db                │
│                                                │ HTTP/JSON │ (cpuset 0-3, 12 GB, swap off)         │
│  db <goal> … / benchmark ──────────────────────┼──────────▶│  query server :9000 (wvbench.server)  │
│    timer around the whole call = query time    │           │    timer around the goal = db_ms      │
│                                                │           │          │ gRPC localhost             │
│  populate: reads /data/<ds>/train.csv ─────────┼── gRPC ──▶│  Weaviate 1.40.1 :8080 / :50051       │
│    sends 50,000-row chunks as batches          │  batches  │  /db (volume)                         │
└────────────────────────────────────────────────┘           └───────────────────────────────────────┘
```

| Service | Image | Does |
|---|---|---|
| `db` | `wvbench-db` | Weaviate plus our **query server** ([src/wvbench/server/](src/wvbench/server/)). The server runs the goals next to the database, times them (`db_*` columns), computes the goal-11 statistics, and reports memory and disk size from inside the container. |
| `populate` | `wvbench-client` | schema → load → wait until searchable → check → `build.csv` |
| `client` | `wvbench-client` | `db <goal> <params...>` |
| `benchmark` | `wvbench-client` | all goals with the §3 protocol → `search.csv` |
| `download` | `wvbench-client` | fetches a dataset from Hugging Face (locally only; the course server already has the files) |

**Data flow:** the dataset files are mounted read-only as `/data` on the client side. Populate
streams `train.csv` to the database, so ingestion time includes the client → server transfer.
The benchmark reads `test.csv` and `ground_truth.csv`. Only train vectors are stored in the
database.

| Path | Content | Mode |
|---|---|---|
| `/data` | `<dataset>/train.csv, test.csv, ground_truth.csv, manifest.json` | read-only (read-write only in `download`) |
| `/db` | Weaviate data (`PERSISTENCE_DATA_PATH`), named volume | database container |
| `/results` | `build.csv`, `search.csv`, `runs/*.json` | client side |

No ports are published on the host and no container names are fixed, so several projects can
share one machine (`COMPOSE_PROJECT_NAME`).

**CPU:** [docker-compose.yml](docker-compose.yml) sets CPU quotas (`cpus: 4` / `1`). Pinning to
fixed cores (`--cpuset-cpus`) is added by [docker-compose.pin.yml](docker-compose.pin.yml),
enabled through `COMPOSE_FILE` in `.env`. Rootless Podman needs the cgroup controller `cpuset`
delegated for pinning; without it, use the quota only (see
[docs/running-server.md](docs/running-server.md#cpu-pinning-in-rootless-podman)).
[scripts/compose.sh](scripts/compose.sh) runs `podman compose` or `docker compose` and exports
`COMPOSE_FILE`, which `podman-compose` needs.

## 3. Prerequisites and installation

- Docker with Compose v2, or Podman ≥ 4 with `podman compose`.
- At least 5 CPUs (or a Docker Desktop VM with that many) and about 14 GB RAM for the default
  limits. Lower `DB_MEM_LIMIT` on a laptop; 8 GB is enough for the flat index.

```bash
git clone <repo-url> && cd <repo>
cp .env.example .env
docker compose build
docker compose up -d --wait db
```

Full walk-throughs: [docs/running-local.md](docs/running-local.md) and
[docs/running-server.md](docs/running-server.md) (Podman on the course server).

## 4. Database design (DDL)

One collection per dataset. The baseline table name is the dataset name with `-` → `_`, and
Weaviate capitalizes the first letter: `glove-200-angular` → `Glove_200_angular`.

| Baseline column | Type | In Weaviate |
|---|---|---|
| `id` | 64-bit integer, 0-based row of `train.csv` | the object UUID = `UUID(int=row)` |
| `vector` | float32, fixed length d | self-provided named vector `vector`, cosine distance |

There are no other properties. Weaviate gives every object a UUID anyway, so the row number is
encoded in it. A lookup by id is a lookup by primary key, and a search returns ids without
reading any property (`uuid.int` is the row).

The DDL is in [src/wvbench/schema.py](src/wvbench/schema.py), in two marked parts:
`=== SCHEMA PART ===` (collection + columns) and `=== INDEX PART ===`.
`python scripts/ddl.py <dataset>` prints both and drops and recreates the collection.

**No index.** Weaviate needs a vector index configuration when a collection is created. For the
baseline we use `flat` without quantization: no structure is built, and every search is an exact
scan over all vectors (goal 1 recall = 1.0). With `--index hnsw` (or `INDEX=hnsw`) an HNSW graph
is built while loading. This is our extra experiment, reported with `index_type=hnsw`. Its
profiles are in [config/profiles.toml](config/profiles.toml). Weaviate cannot add an index after
loading, so for HNSW the build time counts into `ingest_s` (`ASYNC_INDEXING=false`) or is
reported as `index_s` (`ASYNC_INDEXING=true`).

Server settings ([config/weaviate.env](config/weaviate.env), [docker-compose.yml](docker-compose.yml)):

| Variable | Value | Reason |
|---|---|---|
| `GOMAXPROCS` / `GOMEMLIMIT` | `4` / `10GiB` | = pinned cores / ~85 % of the 12 GB limit |
| `LIMIT_RESOURCES` | `false` | would override the two above |
| `QUERY_MAXIMUM_RESULTS` | `2000000` | range searches (goals 6, 10, 11) are never cut off |
| `ASYNC_INDEXING` | `false` | HNSW timing mode (no effect on flat) |
| `ENABLE_MODULES`, `DEFAULT_QUANTIZATION`, `AUTOSCHEMA_ENABLED` | empty, `none`, `false` | self-provided vectors only, no implicit changes |

## 5. Populating

`docker compose run --rm populate <dataset> [--ingest client|dynamic|server] [--index flat|hnsw]`

Populate follows the order of §5:

1. Create the schema (re-running drops and recreates it).
2. Read `train.csv` in chunks of 50,000 rows and send them to Weaviate.
3. Wait until the data is searchable.
4. Check: row count, dimension, and 10 random ids return the vectors of the file.
5. Append one row to `results/build.csv`.

`--ingest` picks how the batches are sent:

| `--ingest` | Weaviate mode | How |
|---|---|---|
| `client` (default) | client-side, fixed size | batches of 1,000 objects, 2 concurrent requests, tuned by us |
| `server` | server-side batching | one gRPC stream; with an internal queue and backpressure the server says how much to send next |
| `dynamic` | client-side, dynamic | the client adapts the batch size |

## 6. Goals

| Goal | CLI | Returns |
|---|---|---|
| 1 | `db 1 <n_queries> <k>` | recall@k of the first n test queries against the ground truth (ties within 1e-5) |
| 2 | `db 2 <id> <k>` | k nearest neighbors of a stored vector, without itself |
| 3 | `db 3 <ids> <k>` | k nearest neighbors of each member (`member_id id distance`) |
| 4 | `db 4 <ids> <k>` | k nearest neighbors of the set, k in total, members left out |
| 5 | `db 5 <id> <radius>` | all vectors within the radius (inclusive), at most 100 |
| 6 | `db 6 <ids> <radius>` | number of vectors within the radius of at least one member |
| 7 | `db 7 <id_a> <id_b> <k>` | k nearest neighbors of the normalized midpoint, a and b left out |
| 10 | `db 10 <id> <r_min> <r_max>` | all vectors in the donut r_min ≤ d ≤ r_max, at most 100 |
| 11 | `db 11 <ids> <radius>` | `count mean median stddev variance` of the pooled distances |

Goals that return neighbors print `id distance` per line, nearest first. A failure returns a
non-zero exit code. Details, Weaviate queries and real examples: [docs/goals.md](docs/goals.md).
Goals 8, 9, 12 and 13–17 are not implemented (dropped or still open in class).

## 7. Measurements

- **Query time:** the mean time of one call, measured by the client around the whole call
  (`mean_ms`, plus p50/p95/p99).
- **Database time:** the same call, timed inside the database container (`db_mean_ms`, `db_p*_ms`).
- **Ingestion time:** `ingest_s`, from the start of loading until the data is searchable.
- **Database size:** `db_mb`.

The protocol follows §3:

- **Goal 1:** 200 warm-up queries, then 1,000 queries × 3 passes.
- **Other goals:** their parameter set once as warm-up, then 3 passes.

Exactly how each number is computed, and the known limitations: [docs/metrics.md](docs/metrics.md).

## 8. User manual

The short way, the same on Docker and Podman ([wvb](wvb) wraps the compose commands below):

```bash
./wvb start                              # build images (first time) + start the database
./wvb download cohere-small-100k         # locally only
./wvb populate cohere-small-100k         # -> results/build.csv
./wvb db 2 0 10                          # one goal (-d <dataset> for another dataset)
./wvb benchmark cohere-small-100k        # all goals -> results/search.csv
./wvb all cohere-small-100k glove-200-angular   # everything, unattended
./wvb help                               # every command
```

The same with plain compose commands:

```bash
docker compose build && docker compose up -d --wait db
docker compose run --rm download cohere-small-100k            # locally only
docker compose run --rm populate cohere-small-100k            # -> results/build.csv
docker compose run --rm client db 2 0 10                      # one goal
docker compose run --rm benchmark cohere-small-100k           # all goals -> results/search.csv
scripts/run_all.sh cohere-small-100k glove-200-angular        # everything, unattended
```

`run_all.sh` (= `./wvb all`) takes the datasets one after another: delete the database, start it
empty, populate, benchmark; at the end the database is deleted too (`KEEP_DB=1` keeps the last one).

With Podman (course server) use `scripts/compose.sh` in place of `docker compose`, for example
`scripts/compose.sh run --rm client db 2 0 10`.

Short forms: `make help` (`make up`, `make populate DS=…`, `make benchmark DS=…`,
`make db Q="2 0 10"`, `make run-all DS="…"`, `make test`). Every setting is in `.env`
([.env.example](.env.example)). Step-by-step guides: [docs/running-local.md](docs/running-local.md),
[docs/running-server.md](docs/running-server.md).

Repository layout:

```
Dockerfile, docker-compose.yml   two images (db, client), five services; docker-compose.pin.yml = CPU pinning
config/   datasets.toml (registry: rows, dim, sizes, sha256, radius), profiles.toml (index, loading), weaviate.env
wvb       short commands (./wvb help)
scripts/  download, populate (= ddl + load + index + check), benchmark, show_config, run_all.sh, compose.sh, hostinfo.sh, db-entrypoint.sh
src/wvbench/          dataset, schema, ingest, indexing, check, pipeline, benchmark, metrics, results, queries (goal logic)
src/wvbench/server/   query server in the database container
src/wvbench/client/   HTTP client and goal 1
tests/    unit tests (no database needed): make test
results/  build.csv, search.csv, runs/*.json (committed); results/legacy/ = runs of the old baseline
docs/     goals.md, metrics.md, running-local.md, running-server.md, the Common Baseline PDF
```

## 9. Results

`results/build.csv` and `results/search.csv` have the §6 columns in their order. Our extra
columns come at the end: `ingest_mode, rows` in build.csv; `goal, params, calls, mean_ms,
db_mean_ms, n_results` in search.csv. The old HNSW / HDF5 results are in `results/legacy/`.

*To be filled after the runs on the course server.*

## 10. Team roles

| Name | Role | Responsibilities |
|---|---|---|
| TBD | TBD | TBD |
| TBD | TBD | TBD |

## 11. Self-evaluation

*To be filled after the performance analysis.* Known limitations so far:

- The extra HTTP hop to the query server is in the query time (about 1 ms per call on a laptop).
- `peak_mem_mb` includes the page cache of the database container.
- Weaviate cannot build an index after loading, so HNSW times overlap (extra experiment only).
