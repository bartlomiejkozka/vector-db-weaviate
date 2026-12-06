"""HTTP client of the query server in the database container.

Every call is timed here, around the whole call: sending the request, the work in the
database container, receiving and decoding the answer. That is the query time of the
Common Baseline (§3); the server's own db_ms comes back in the answer.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import requests

from wvbench import settings
from wvbench.settings import ConfigError


class ServerError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class BadRequest(ServerError, ConfigError):
    """400: invalid goal parameters (exit code 2)."""


class Api:
    def __init__(self, url: str | None = None, timeout_s: float = 3600.0):
        self.url = (url or settings.SERVER_URL).rstrip("/")
        self.timeout_s = timeout_s
        self.session = requests.Session()   # keep-alive: one connection for every call

    def close(self) -> None:
        self.session.close()

    def __enter__(self) -> Api:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---------------------------------------------------------------- low level
    def call(self, method: str, path: str, payload: dict | None = None,
             params: dict | None = None) -> tuple[dict[str, Any], float]:
        """(answer, client_ms)."""
        t0 = time.perf_counter()
        resp = self.session.request(method, self.url + path, json=payload, params=params, timeout=self.timeout_s)
        body = resp.json()
        ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code != 200:
            msg = body.get("error", resp.text) if isinstance(body, dict) else resp.text
            raise (BadRequest if resp.status_code == 400 else ServerError)(resp.status_code, msg)
        return body, ms

    def wait_ready(self, timeout_s: float = 600.0) -> None:
        deadline = time.monotonic() + timeout_s
        last = ""
        while time.monotonic() < deadline:
            try:
                r = self.session.get(self.url + "/health", timeout=5)
                if r.status_code == 200:
                    return
                last = f"HTTP {r.status_code}"
            except requests.RequestException as e:
                last = type(e).__name__
            time.sleep(1.0)
        raise ConnectionError(f"query server not ready at {self.url} after {timeout_s:.0f}s ({last}); "
                              "is the db container running? (docker compose up -d db)")

    # ---------------------------------------------------------------- endpoints
    def goal(self, dataset: str, goal: int, params: Sequence[str]) -> tuple[dict[str, Any], float]:
        return self.call("POST", "/goal", {"dataset": dataset, "goal": int(goal), "params": list(params)})

    def search(self, dataset: str, vector: np.ndarray | Sequence[float], k: int) -> tuple[dict[str, Any], float]:
        vec = vector.tolist() if isinstance(vector, np.ndarray) else list(vector)
        return self.call("POST", "/search", {"dataset": dataset, "vector": vec, "k": int(k)})

    def stats(self, dataset: str | None = None) -> dict[str, Any]:
        return self.call("GET", "/stats", params={"dataset": dataset} if dataset else None)[0]

    def mem_start(self) -> None:
        self.call("POST", "/mem/start")

    def mem_stop(self) -> dict[str, Any]:
        return self.call("POST", "/mem/stop")[0]

    def set_ef(self, dataset: str, ef: int) -> dict[str, Any]:
        return self.call("POST", "/setting", {"dataset": dataset, "ef": int(ef)})[0]
