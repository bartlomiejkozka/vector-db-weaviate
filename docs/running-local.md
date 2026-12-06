# Running locally, step by step

These steps work with Docker Desktop (macOS/Windows), Docker Engine (Linux) or Podman.

**Short commands.** Every step below can also be typed through [wvb](../wvb) in the repo root,
which works the same with Docker and Podman:

| Short | Full |
|---|---|
| `./wvb start` | `docker compose build` (if no images yet) + `docker compose up -d db` |
| `./wvb download <ds>` | `docker compose run --rm download <ds>` |
| `./wvb populate <ds> [--ingest server] [--index hnsw]` | `docker compose run --rm populate <ds> ...` |
| `./wvb db 2 0 10 [-d <ds>]` | `docker compose run --rm client db 2 0 10 [--dataset <ds>]` |
| `./wvb benchmark <ds> [--goals 1,2]` | `docker compose run --rm benchmark <ds> ...` |
| `./wvb all <ds>...` | `scripts/run_all.sh <ds>...` |
| `./wvb status`, `./wvb logs` | `docker compose ps` + server stats, `docker compose logs -f db` |
| `./wvb stop` / `./wvb reset` | `docker compose down` / `docker compose down -v` |

`./wvb help` lists all of them. Tip: `alias wvb="$PWD/wvb"`.
Every command runs from the repository root. The examples use `docker compose`; with Podman
use `scripts/compose.sh` instead (it picks `podman compose` and exports `COMPOSE_FILE` from
`.env`), exactly as on the [course server](running-server.md).

### Podman on macOS (one-time setup)

Podman needs a Linux VM. Give it at least 5 CPUs and enough RAM for the limits:

```bash
podman machine init --cpus 6 --memory 12288 --disk-size 60
podman machine start
```

The VM runs rootless Podman, which by default cannot pin cores (`controller 'cpuset' is not
available`), the same as the server will probably behave. Either delegate `cpuset` inside the
VM (this is the same fix the server admin would apply):

```bash
podman machine ssh 'sudo mkdir -p /etc/systemd/system/user@.service.d && printf "[Service]\nDelegate=cpu cpuset io memory pids\n" | sudo tee /etc/systemd/system/user@.service.d/delegate.conf'
podman machine stop && podman machine start
```

or set `COMPOSE_FILE=docker-compose.yml` in `.env`, which uses a CPU quota instead of pinning.

## 1. Requirements

- Docker with Compose v2 (`docker compose version`), or Podman ≥ 4 with `podman compose`.
- The database container pins cores `0-3` and the client core `4` by default, so the machine
  (or the Docker Desktop VM) needs at least **5 CPUs**.
- **RAM:** the database gets a 12 GB limit and the client 2 GB. On a laptop with less memory,
  lower `DB_MEM_LIMIT` in `.env`. 8 GB is enough for every dataset with the flat index.
  Docker Desktop: *Settings → Resources*.
- **Disk:** about 3 × the CSV size of the datasets you download (cohere ≈ 1 GB, glove ≈ 3 GB,
  ccnews ≈ 5.2 GB) for the CSV files plus the database volume.

## 2. Configuration

```bash
cp .env.example .env
```

The important settings in `.env`:

| Variable | Default | Meaning |
|---|---|---|
| `WVB_DATASET` | `cohere-small-100k` | default dataset of `db`, populate and benchmark |
| `DATA_DIR` | `./data` | folder with `<dataset>/train.csv, test.csv, ground_truth.csv` |
| `INDEX` | `flat` | `flat` = no index, exact search (baseline); `hnsw` = extra experiment |
| `INGEST_MODE` | `client` | `client` / `dynamic` / `server` batching while loading |
| `DB_CPUS`, `DB_MEM_LIMIT` | `0-3`, `12g` | database container: pinned cores, memory (swap off) |
| `CLIENT_CPUS`, `CLIENT_MEM_LIMIT` | `4`, `2g` | client containers: pinned core, memory |
| `DB_NCPUS`, `CLIENT_NCPUS` | `4`, `1` | CPU quota (always applied) |
| `COMPOSE_FILE` | `docker-compose.yml:docker-compose.pin.yml` | with the pin file = cores pinned; `docker-compose.yml` alone = quota only |

## 3. Build and start the database

```bash
docker compose build                  # images localhost/wvbench-db and localhost/wvbench-client
docker compose up -d --wait db        # Weaviate + query server; waits for the health check
docker compose logs db                # should end with "wvbench server: Weaviate 1.40.1 ready"
```

## 4. Download a dataset (only needed locally)

```bash
docker compose run --rm download cohere-small-100k
```

This fetches `train.csv`, `test.csv`, `ground_truth.csv` and `manifest.json` from
<https://huggingface.co/datasets/zuzaj/ADB> into `data/cohere-small-100k/`, then prints the
size and sha256 of `train.csv` and compares them with [config/datasets.toml](../config/datasets.toml).
Files that are already complete are skipped.

Datasets: `cohere-small-100k`, `nytimes-256-angular`, `glove-200-angular`, `pubmed-arxiv`,
`ccnews-nomic-768-normalized` (`uform-wiki-1m` is skipped by the baseline).

## 5. Populate

```bash
docker compose run --rm populate cohere-small-100k                    # flat, client-side batches
docker compose run --rm populate cohere-small-100k --ingest server    # Weaviate server-side batching
docker compose run --rm populate cohere-small-100k --index hnsw       # extra: HNSW index
```

Populate runs three steps:

1. Drop and recreate the collection.
2. Load `train.csv` in chunks of 50,000 rows.
3. Wait until the data is searchable, check the row count, the dimension and 10 random vectors.

It then appends one row to `results/build.csv`. Expected output:

```
created collection Cohere_small_100k: index none (flat, exact)
loaded 100,000 rows in 9.7s
searchable: ingest_s=9.684 index_s=None db_mb=653.6 index_mb=None peak_mem_mb=1593.7
  check ok: 100,000 rows, dim 768, 10 random ids match the file
appended /results/build.csv
```

The single steps also exist on their own:

```bash
docker compose run --rm client python scripts/ddl.py cohere-small-100k
docker compose run --rm client python scripts/load.py cohere-small-100k --ingest server
docker compose run --rm client python scripts/index.py cohere-small-100k
docker compose run --rm client python scripts/check.py cohere-small-100k
```

## 6. Run goals by hand

```bash
docker compose run --rm client db 2 0 10
docker compose run --rm client db 4 0,10000,20000,30000,40000,50000,60000,70000,80000,90000 10
docker compose run --rm client db 5 0 0.142 --time 3          # + latency on stderr
docker compose run --rm client db 1 1000 10                   # recall@10, must be 1.0 with flat
docker compose run --rm client db 2 0 10 --dataset glove-200-angular
```

See [goals.md](goals.md) for every goal.

## 7. Benchmark

```bash
docker compose run --rm benchmark cohere-small-100k                  # all goals, full protocol
docker compose run --rm benchmark cohere-small-100k --goals 1,2,5    # a subset
docker compose run --rm benchmark cohere-small-100k --passes 1 --queries 100   # quick smoke test
docker compose run --rm benchmark cohere-small-100k --sweep 16,32,64,128       # HNSW only: ef sweep
```

The benchmark appends one row per goal and setting to `results/search.csv` and writes a run
log with the hardware, versions and parameters to `results/runs/`. See [metrics.md](metrics.md).
With the flat index, cohere-small-100k takes about 4 minutes on a laptop; glove-200-angular takes far
longer, because every query scans 1.18 M vectors.

## 8. Everything in one command

```bash
./wvb all cohere-small-100k                                  # = scripts/run_all.sh
scripts/run_all.sh cohere-small-100k                         # build, fresh db, populate, benchmark
POPULATE_ARGS="--ingest server" scripts/run_all.sh cohere-small-100k
make run-all DS="cohere-small-100k nytimes-256-angular"
```

Each dataset gets a fresh, empty database (container and volume deleted first); at the end the
database is deleted as well. `KEEP_DB=1 scripts/run_all.sh ...` keeps the last dataset loaded.

## 9. Results and cleaning up

- `results/build.csv`, `results/search.csv`: one row per run, committed to the repo.
- `results/runs/*.json`: full logs of every run (configuration, hardware, versions).

```bash
docker compose down        # stop, keep the database volume
docker compose down -v     # stop and delete the database volume (all loaded datasets)
```

`make help` lists short forms of all commands (`make up`, `make populate DS=…`,
`make benchmark DS=…`, `make db Q="2 0 10"`, `make test`).

## 10. Unit tests

```bash
make test     # = PYTHONPATH=src python3 -m unittest discover -s tests -v
```

The tests need Python ≥ 3.11 with numpy and weaviate-client (`pip install -r requirements.txt`).
They need no database.

## Common problems

| Symptom | Cause / fix |
|---|---|
| `Requested CPUs are not available` | The machine or VM has fewer than 5 CPUs. Raise the VM's CPUs, or set `DB_CPUS=0-1` and `CLIENT_CPUS=2` in `.env`. |
| `controller 'cpuset' is not available` (Podman) | Rootless Podman without `cpuset` delegation: see "Podman on macOS" above. |
| `toomanyrequests: ... pull rate limit` | Docker Hub limit on anonymous pulls: `podman login docker.io` / `docker login`, or wait. With Docker Desktop images at hand: `docker save cr.weaviate.io/semitechnologies/weaviate:1.40.1 \| podman load`. |
| Database container exits with code 137 | Out of memory. Raise the VM's RAM or lower `DB_MEM_LIMIT` and `DB_GOMEMLIMIT` (about 85 % of the limit). |
| `query server not ready at http://db:9000` | The database container is not running: `docker compose up -d --wait db`, then `docker compose logs db`. |
| `collection X does not exist; run populate` (exit 1) | Populate this dataset first. |
| `dataset not found: /data/<name>` | Run the download step, or check `DATA_DIR` in `.env`. |
| `search.old-<date>.csv` appeared | `search.csv` had an older header, so it was moved aside and a new file started. |
