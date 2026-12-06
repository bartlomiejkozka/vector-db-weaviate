"""python -m wvbench.server - started by scripts/db-entrypoint.sh in the database container."""

from wvbench.server.app import serve

if __name__ == "__main__":
    serve()
