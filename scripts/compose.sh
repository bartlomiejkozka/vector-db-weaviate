#!/usr/bin/env bash
# compose wrapper: the same commands work with docker compose, podman compose (docker-compose
# provider) and podman-compose.
#
#   scripts/compose.sh build
#   scripts/compose.sh up -d db
#   scripts/compose.sh run --rm client db 2 0 10
#
# - Uses `podman compose` when podman is installed, otherwise `docker compose` (override: COMPOSE=...).
# - Exports COMPOSE_FILE from .env: podman-compose only honors it from the environment, so without
#   this the CPU pinning file docker-compose.pin.yml would be silently skipped.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -z "${COMPOSE:-}" ]; then
    if command -v podman >/dev/null 2>&1; then COMPOSE="podman compose"; else COMPOSE="docker compose"; fi
fi
if [ -z "${COMPOSE_FILE:-}" ] && [ -f .env ]; then
    cf="$(sed -n 's/^COMPOSE_FILE=//p' .env | tail -1)"
    [ -n "$cf" ] && export COMPOSE_FILE="$cf"
fi
export PODMAN_COMPOSE_WARNING_LOGS=false   # no "Executing external compose provider" banner

# shellcheck disable=SC2086
exec $COMPOSE "$@"
