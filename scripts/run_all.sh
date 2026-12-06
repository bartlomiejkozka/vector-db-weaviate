#!/usr/bin/env bash
# Full unattended run (Common Baseline §2/§6): build, then for every dataset one after another:
# fresh empty database, populate, benchmark. Results go to ./results (build.csv, search.csv,
# runs/*.json). No prompts; any failure stops the script with a non-zero exit code.
#
#   scripts/run_all.sh cohere-small-100k
#   scripts/run_all.sh cohere-small-100k nytimes-256-angular glove-200-angular pubmed-arxiv ccnews-nomic-768-normalized
#   POPULATE_ARGS="--ingest server" scripts/run_all.sh cohere-small-100k
#   BENCHMARK_ARGS="--goals 1,2" scripts/run_all.sh cohere-small-100k
#   SKIP_BUILD=1 scripts/run_all.sh cohere-small-100k        # images loaded with `podman load`
#   KEEP_DB=1 scripts/run_all.sh cohere-small-100k           # keep the last dataset loaded at the end
#
# Per dataset: delete the database (container + volume), start it empty, populate, benchmark.
# At the end the database is deleted too (unless KEEP_DB=1), so nothing is left running.
#
# Settings (dataset directory, limits, INDEX, INGEST_MODE) come from .env, see .env.example.
# Uses `podman compose` when podman is installed, otherwise `docker compose` (scripts/compose.sh).
set -euo pipefail
cd "$(dirname "$0")/.."

if [ $# -eq 0 ]; then
    echo "usage: $0 <dataset> [<dataset> ...]" >&2
    exit 2
fi

echo "== compose: ${COMPOSE:-$(command -v podman >/dev/null 2>&1 && echo 'podman compose' || echo 'docker compose')}"

# Host facts logged with every result (HOST_CPU_MODEL, HOST_OS, HOST_RAM_GB)
. scripts/hostinfo.sh

if [ "${SKIP_BUILD:-0}" = "1" ]; then
    echo "== SKIP_BUILD=1: using the images that are already loaded"
else
    scripts/compose.sh build
fi

for ds in "$@"; do
    echo "== $ds: fresh database (new container, empty volume: memory peak and disk size start from zero)"
    scripts/compose.sh down -v
    scripts/compose.sh up -d db
    echo "== $ds: populate ${POPULATE_ARGS:-}"
    # shellcheck disable=SC2086
    scripts/compose.sh run --rm populate "$ds" ${POPULATE_ARGS:-}
    echo "== $ds: benchmark ${BENCHMARK_ARGS:-}"
    # shellcheck disable=SC2086
    scripts/compose.sh run --rm benchmark "$ds" ${BENCHMARK_ARGS:-}
done

if [ "${KEEP_DB:-0}" = "1" ]; then
    echo "== KEEP_DB=1: the database keeps the last dataset ($ds) for manual queries"
else
    echo "== removing the database container and volume"
    scripts/compose.sh down -v
fi

echo "== done: results/build.csv, results/search.csv, results/runs/"
