"""Populate (Common Baseline §5): schema -> load -> (index) -> check, then build.csv.

Runs in the populate container on the client side: train.csv is read from /data in
chunks of ~50,000 rows and sent over the network to Weaviate in the database container
(gRPC batches, `--ingest client|dynamic|server`). The database container measures
itself (memory, size of /db) and reports it through the query server.

Each step can run alone (scripts/ddl.py, load.py, index.py, check.py) and keeps its
measurements in results/runs/<dataset>.state.json; scripts/populate.py runs all of them.
"""

from __future__ import annotations

import sys
from typing import Any

from wvbench import check, indexing, ingest, metrics, results, schema
from wvbench import wvconn as wclient
from wvbench.client.api import Api
from wvbench.resolve import Resolved


def log(*args, **kwargs) -> None:
    kwargs.setdefault("flush", True)
    print(*args, **kwargs)


class Run:
    def __init__(self, r: Resolved):
        self.r = r
        self.state = results.RunState(r.info.name)
        self.api = Api()
        self.client = None

    def connect(self):
        if self.client is None:
            self.api.wait_ready()
            self.client = wclient.connect()
        return self.client

    def close(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None
        self.api.close()

    def server_env(self) -> dict[str, str]:
        try:
            return {k: v for k, v in self.api.stats()["env"].items() if v is not None}
        except Exception:
            return {}

    def __enter__(self) -> Run:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def step_schema(run: Run) -> None:
    r = run.r
    client = run.connect()
    mode = indexing.timing_mode(r.section("timing"), run.server_env(), r.index["index"])
    schema.create_collection(client, r)
    log(f"created collection {r.info.collection}: index {schema.index_type(r)}"
        + (f" (profile {r.settings.profile})" if r.index["index"] == "hnsw" else ""))
    run.state.reset(
        config=r.as_dict(),
        schema={"definition": schema.schema_definition(r), "index": schema.index_definition(r),
                "index_type": schema.index_type(r), "timing_mode": mode,
                "server_version": wclient.server_version(client), "server_env": run.server_env()},
    )


def step_load(run: Run) -> ingest.IngestResult:
    r = run.r
    client = run.connect()
    if not client.collections.exists(r.info.collection):
        raise RuntimeError(f"collection {r.info.collection} does not exist; run the schema step first")
    log(f"loading {r.info.rows:,} x {r.info.dim} from {r.info.path} "
        f"(ingest.mode={r.section('ingest')['mode']}, read_chunk={r.section('ingest')['read_chunk']})")
    run.api.mem_start()            # the database container samples its memory while we load
    res = ingest.load(client, r, log=log)
    log(f"loaded {res.rows:,} rows in {res.seconds:.1f}s ({res.rows / max(res.seconds, 1e-9):,.0f} rows/s)")
    run.state.update("load", load_s=round(res.seconds, 3), rows=res.rows, failed=res.failed, mode=res.mode)
    return res


def step_index(run: Run) -> dict[str, Any]:
    """Wait until every stored vector is searchable (and, for HNSW, the graph is built)."""
    r = run.r
    client = run.connect()
    kind = r.index["index"]
    mode = indexing.timing_mode(r.section("timing"), run.server_env(), kind)
    t = r.section("timing")
    log(f"waiting until the data can be searched (index={kind}, timing={mode})")
    waited = indexing.wait_until_indexed(client, r.info.collection, float(t["poll_interval_s"]),
                                         float(t["index_timeout_s"]), log=log)
    load_s = run.state.get("load", "load_s") or 0.0
    if kind == "hnsw" and mode == "async":
        out = {"ingest_s": round(load_s, 3), "index_s": round(waited, 3)}
    else:  # flat: nothing to build; sync HNSW: the graph is built during the insert
        out = {"ingest_s": round(load_s + waited, 3), "index_s": None}
    mem = run.api.mem_stop()
    stats = run.api.stats(r.info.name)
    disk = stats["disk"]
    # db_mb: this dataset's collection on disk (other datasets may share the volume);
    # db_total_mb: the whole Weaviate data directory, kept in the run log.
    out.update(timing_mode=mode, wait_s=round(waited, 3),
               peak_mem_mb=mem.get("sampled_peak_mb") or stats["memory"].get("cgroup_peak_mb"),
               db_mb=disk.get("collection_mb") if disk.get("collection_mb") is not None else disk.get("db_mb"),
               db_total_mb=disk.get("db_mb"), index_mb=disk.get("index_mb"))
    log(f"searchable: ingest_s={out['ingest_s']} index_s={out['index_s']} db_mb={out['db_mb']} "
        f"index_mb={out['index_mb']} peak_mem_mb={out['peak_mem_mb']}")
    run.state.update("index", **out)
    return out


def step_check(run: Run) -> dict[str, Any]:
    res = check.run_check(run.connect(), run.r, log=log)
    run.state.update("check", **res)
    return res


def finalize(run: Run) -> dict[str, Any]:
    """Write the build.csv row and the full run log."""
    r, st = run.r, run.state
    stats = run.api.stats(r.info.name)
    cont = stats["container"]
    row = {
        "group": r.section("run")["group"],
        "system": r.section("run")["system"],
        "version": stats["version"],
        "dataset": r.info.name,
        "ingest_s": st.get("index", "ingest_s"),
        "index_s": st.get("index", "index_s"),
        "index_type": schema.index_type(r),
        "db_mb": st.get("index", "db_mb"),
        "index_mb": st.get("index", "index_mb"),
        "peak_mem_mb": st.get("index", "peak_mem_mb"),
        "cpu": cont["cpu"],
        "cores": cont["cores"],
        "ram_gb": cont["ram_gb"],
        "date": results.now().date().isoformat(),
        "ingest_mode": st.get("load", "mode"),
        "rows": stats["rows"],
    }
    csv_path = results.append_csv("build.csv", results.BUILD_COLUMNS, row)
    log_path = results.write_run_log(r.info.name, "build", {
        "row": row, "server": stats, "client": metrics.container_info(), "host": metrics.host_info(), **st.data})
    log(f"appended {csv_path}\nrun log {log_path}")
    return row


def fail(msg: str, code: int = 1) -> None:
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(code)
