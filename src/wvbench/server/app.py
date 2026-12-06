"""Query server of the database container (our wrapper around Weaviate).

The client container sends every goal here over HTTP (JSON, keep-alive); the server
runs it against the local Weaviate (gRPC on localhost) and returns the printed lines
together with db_ms, the time of the goal inside the database container (all Weaviate
calls of the goal plus the work of the goal, e.g. merging or statistics; without
receiving and sending the HTTP request). The client times the whole call around it.

Endpoints
  GET  /health                         200 when Weaviate is ready
  POST /goal    {dataset, goal, params} -> {lines, n, db_ms}
  POST /search  {dataset, vector, k}    -> {ids, dists, db_ms}        (goal 1: one test query)
  GET  /stats?dataset=NAME              -> version, rows, index, sizes on disk, memory, container
  POST /mem/start                       start sampling memory.current (populate)
  POST /mem/stop                        stop it, returns the sampled peak
  POST /setting {dataset, ef}           HNSW search setting (benchmark sweep)

Errors: {"error": message} with 400 (bad parameters), 404 (unknown path),
409 (dataset not loaded) or 500.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from wvbench import dataset as ds
from wvbench import metrics, queries, settings
from wvbench.server.backend import MissingCollection, Weaviate
from wvbench.settings import ConfigError


class HttpError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class Server:
    def __init__(self, weaviate: Weaviate, sample_interval_s: float = 0.1):
        self.wv = weaviate
        self.sampler = metrics.MemorySampler(sample_interval_s)
        self._ctx: dict[str, queries.Ctx] = {}

    # ------------------------------------------------------------------ helpers
    def ctx(self, dataset: str) -> queries.Ctx:
        if dataset not in self._ctx:
            try:
                info = ds.info(dataset, require_file=False)
            except ConfigError as e:
                raise HttpError(400, str(e)) from e
            self._ctx[dataset] = queries.Ctx(rows=info.rows, max_k=min(100, info.gt_k or 100))
        return self._ctx[dataset]

    @staticmethod
    def _need(body: dict, *keys: str) -> None:
        for k in keys:
            if k not in body:
                raise HttpError(400, f"missing field {k!r}")

    # ------------------------------------------------------------------ handlers
    def goal(self, body: dict) -> dict[str, Any]:
        self._need(body, "dataset", "goal")
        dataset, params = str(body["dataset"]), [str(p) for p in body.get("params", [])]
        ctx = self.ctx(dataset)
        with self.wv.lock:
            be = self.wv.backend(dataset)
            t0 = time.perf_counter()
            res = queries.run(int(body["goal"]), be, ctx, params)
            db_ms = (time.perf_counter() - t0) * 1000.0
        return {"lines": res.lines, "n": res.n, "db_ms": db_ms}

    def search(self, body: dict) -> dict[str, Any]:
        self._need(body, "dataset", "vector", "k")
        dataset, k = str(body["dataset"]), int(body["k"])
        ctx = self.ctx(dataset)
        if not 1 <= k <= ctx.max_k:
            raise HttpError(400, f"k must be between 1 and {ctx.max_k}")
        with self.wv.lock:
            be = self.wv.backend(dataset)
            t0 = time.perf_counter()
            hits = be.search(body["vector"], k)
            db_ms = (time.perf_counter() - t0) * 1000.0
        return {"ids": [i for i, _ in hits], "dists": [d for _, d in hits], "db_ms": db_ms}

    def stats(self, dataset: str | None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "version": self.wv.version,
            "container": metrics.container_info(),
            "memory": {
                "current_mb": _mb(metrics.memory_current_bytes()),
                "cgroup_peak_mb": _mb(metrics.memory_peak_bytes()),
                "sampled_peak_mb": _mb(self.sampler.peak),
                "sampler_running": self.sampler.running,
                "samples": self.sampler.samples,
            },
            "env": {k: os.getenv(k) for k in ("ASYNC_INDEXING", "GOMAXPROCS", "GOMEMLIMIT",
                                               "QUERY_MAXIMUM_RESULTS", "PERSISTENCE_DATA_PATH")},
        }
        if dataset:
            with self.wv.lock:
                index = self.wv.index_info(dataset)
                out.update(dataset=dataset, rows=self.wv.count(dataset), index=index)
            out["disk"] = metrics.disk_sizes_mb(ds.collection_name(dataset), index["type"])
        else:
            out["disk"] = {"db_mb": _mb(metrics.dir_bytes(settings.DB_DIR)) if settings.DB_DIR.is_dir() else None}
        return out

    def mem_start(self) -> dict[str, Any]:
        self.sampler.start()
        return {"started": True}

    def mem_stop(self) -> dict[str, Any]:
        self.sampler.stop()
        return {"sampled_peak_mb": _mb(self.sampler.peak), "samples": self.sampler.samples}

    def setting(self, body: dict) -> dict[str, Any]:
        self._need(body, "dataset", "ef")
        with self.wv.lock:
            self.wv.set_ef(str(body["dataset"]), int(body["ef"]))
            return {"index": self.wv.index_info(str(body["dataset"]))}


def _mb(v: int | None) -> float | None:
    return round(v / metrics.MB, 1) if v is not None else None


def make_handler(server: Server):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"        # keep-alive: one TCP connection for all calls
        disable_nagle_algorithm = True       # no 40 ms delayed-ACK stalls on small responses

        def log_message(self, fmt: str, *args) -> None:  # no line per request
            pass

        def _send(self, status: int, payload: dict) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if not n:
                return {}
            try:
                return json.loads(self.rfile.read(n))
            except json.JSONDecodeError as e:
                raise HttpError(400, f"invalid JSON: {e}") from e

        def _dispatch(self, fn) -> None:
            try:
                self._send(200, fn())
            except HttpError as e:
                self._send(e.status, {"error": str(e)})
            except (queries.GoalError, ConfigError, ValueError) as e:
                self._send(400, {"error": str(e)})
            except MissingCollection as e:
                self._send(409, {"error": str(e)})
            except Exception as e:
                traceback.print_exc()
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

        def do_GET(self) -> None:
            url = urlparse(self.path)
            if url.path == "/health":
                ok = server.wv.ready()
                self._send(200 if ok else 503, {"ready": ok})
            elif url.path == "/stats":
                dataset = parse_qs(url.query).get("dataset", [None])[0]
                self._dispatch(lambda: server.stats(dataset))
            else:
                self._send(404, {"error": f"unknown path {url.path}"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            routes = {
                "/goal": lambda: server.goal(self._body()),
                "/search": lambda: server.search(self._body()),
                "/setting": lambda: server.setting(self._body()),
                "/mem/start": server.mem_start,
                "/mem/stop": server.mem_stop,
            }
            if path not in routes:
                self._body()
                self._send(404, {"error": f"unknown path {path}"})
                return
            if path.startswith("/mem/"):
                self._body()  # drain an optional body so the keep-alive connection stays usable
            self._dispatch(routes[path])

    return Handler


def serve(port: int = settings.SERVER_PORT) -> None:
    pc = settings.ProfileConfig()
    vector_name = pc.raw.get("schema", {}).get("vector_name", "vector")
    interval = float(pc.raw.get("metrics", {}).get("sample_interval_s", 0.1))
    print(f"wvbench server: connecting to Weaviate at {settings.WEAVIATE_HOST}:{settings.WEAVIATE_HTTP_PORT}",
          flush=True)
    wv = Weaviate(vector_name)
    srv = Server(wv, interval)
    httpd = ThreadingHTTPServer(("0.0.0.0", port), make_handler(srv))
    httpd.daemon_threads = True
    print(f"wvbench server: Weaviate {wv.version} ready, listening on :{port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        wv.close()
        print("wvbench server: stopped", file=sys.stderr, flush=True)
