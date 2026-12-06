#!/usr/bin/env bash
# Database container: Weaviate + our query server (wvbench.server) side by side.
# If either process exits, the other one is stopped and the container exits.
set -u

weaviate --host 0.0.0.0 --port 8080 --scheme http &
wv=$!
python -m wvbench.server &
srv=$!

stop() {
    kill -TERM "$srv" "$wv" 2>/dev/null
    wait "$srv" "$wv" 2>/dev/null
}
trap 'stop; exit 0' TERM INT

wait -n "$wv" "$srv"
code=$?
echo "db-entrypoint: a process exited with code $code, stopping the container" >&2
stop
exit "$code"
