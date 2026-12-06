"""Benchmark of the goals (Common Baseline §3 protocol, §7 parameter sets).

Goal 1:  200 warm-up queries (ignored), then the first 1,000 test queries 3 times
         -> query time = mean of one query over the 3,000 timed queries; recall@k
         against the ground truth (ties within 1e-5). k = 10 and 100.
Others:  the goal's parameter set once as warm-up (ignored), then 3 times
         -> query time = mean of one call over all timed calls.

One call at a time, one thread. Every call is timed by the client around the whole
call (main number, mean_ms / p50_ms ...) and by the server inside the database
container (db_mean_ms / db_p50_ms ...). One search.csv row per goal and setting.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from wvbench import dataset as ds
from wvbench import metrics, results, settings
from wvbench.client import goal1
from wvbench.client.api import Api

# Common Baseline §7 "Parameters": test ids exist in every dataset (the smallest has 100,000 rows)
TEST_IDS = list(range(0, 100_000, 1_000))          # 100 ids: 0, 1000, ..., 99000
SET_IDS = list(range(0, 100_000, 10_000))          # 10 ids: 0, 10000, ..., 90000
ALL_GOALS = (1, 2, 3, 4, 5, 6, 7, 10, 11)


@dataclass
class Case:
    """One search.csv row: a goal with one parameter setting, made of one or more calls per pass."""

    goal: int
    label: str
    calls: list[list[str]]
    k: int | None = None


def _ids(ids: list[int]) -> str:
    return ",".join(str(i) for i in ids)


def k_values(info: ds.DatasetInfo) -> list[int]:
    max_k = min(100, info.gt_k or 100)
    return [k for k in (10, 100) if k <= max_k] or [max_k]


def cases(info: ds.DatasetInfo, goals: tuple[int, ...] = ALL_GOALS, ks: list[int] | None = None) -> list[Case]:
    """Parameter sets of §7 for goals 2-11 (goal 1 is handled by run_goal1)."""
    ks = ks or k_values(info)
    test_ids = [i for i in TEST_IDS if i < info.rows]
    set_ids = [i for i in SET_IDS if i < info.rows]
    sid = _ids(set_ids)
    radius = info.median_radius
    out: list[Case] = []
    for k in ks:
        if 2 in goals:
            out.append(Case(2, f"{len(test_ids)} test ids, k={k}", [[str(i), str(k)] for i in test_ids], k))
        if 3 in goals:
            out.append(Case(3, f"ids={sid}, k={k}", [[sid, str(k)]], k))
        if 4 in goals:
            out.append(Case(4, f"ids={sid}, k={k}", [[sid, str(k)]], k))
        if 7 in goals:
            # §7 gives no parameter set for goal 7: we use the pairs of goal 17, (id, 99,999 - id).
            pairs = [(i, 99_999 - i) for i in set_ids if 99_999 - i < info.rows]
            out.append(Case(7, f"{len(pairs)} pairs (id, 99999-id), k={k}",
                            [[str(a), str(b), str(k)] for a, b in pairs], k))
    if radius is None:
        if set(goals) & {5, 6, 10, 11}:
            print(f"warning: no median_radius for {info.name} in config/datasets.toml; skipping goals 5, 6, 10, 11",
                  file=sys.stderr)
        return out
    r = f"{radius:g}"
    if 5 in goals:
        out.append(Case(5, f"{len(test_ids)} test ids, radius={r}", [[str(i), r] for i in test_ids]))
    if 6 in goals:
        out.append(Case(6, f"ids={sid}, radius={r}", [[sid, r]]))
    if 10 in goals:
        r_min = f"{radius / 2:g}"
        out.append(Case(10, f"{len(test_ids)} test ids, r_min={r_min}, r_max={r}",
                        [[str(i), r_min, r] for i in test_ids]))
    if 11 in goals:
        out.append(Case(11, f"ids={sid}, radius={r}", [[sid, r]]))
    return sorted(out, key=lambda c: (c.goal, c.k or 0))


class Runner:
    def __init__(self, api: Api, info: ds.DatasetInfo, passes: int = 3, log: Callable[..., None] = print):
        self.api = api
        self.info = info
        self.passes = passes
        self.log = log
        pc = settings.ProfileConfig()
        self.group = pc.raw["run"]["group"]
        self.system = pc.raw["run"]["system"]
        self.stats = api.stats(info.name)
        self.version = self.stats["version"]
        self.index = self.stats["index"]
        self.rows: list[dict[str, Any]] = []

    def setting(self) -> tuple[str, str]:
        if self.index["type"] == "hnsw":
            return "ef", str(self.index.get("ef"))
        return "index", self.index["type"]

    def _row(self, goal: int, label: str, k: int | None, client_ms: list[float], db_ms: list[float],
             n_results: float, recall: float | None = None, setting: tuple[str, str] | None = None) -> dict[str, Any]:
        c = metrics.latency_stats(client_ms)
        d = metrics.latency_stats(db_ms, prefix="db_")
        name, value = setting or self.setting()
        row = {
            "group": self.group, "system": self.system, "version": self.version, "dataset": self.info.name,
            "k": k, "setting_name": name, "setting_value": value,
            "recall": round(recall, 4) if recall is not None else None,
            "p50_ms": c["p50_ms"], "p95_ms": c["p95_ms"], "p99_ms": c["p99_ms"],
            "db_p50_ms": d["db_p50_ms"], "db_p95_ms": d["db_p95_ms"], "db_p99_ms": d["db_p99_ms"],
            "goal": goal, "params": label, "calls": len(client_ms),
            "mean_ms": c["mean_ms"], "db_mean_ms": d["db_mean_ms"], "n_results": round(n_results, 2),
        }
        results.append_csv("search.csv", results.SEARCH_COLUMNS, row)
        self.rows.append(row)
        rec = f" recall={recall:.4f}" if recall is not None else ""
        self.log(f"  goal {goal:>2} | {label:<45} | {len(client_ms):>5} calls | mean {c['mean_ms']:>9.3f} ms "
                 f"(db {d['db_mean_ms']:>9.3f}) p99 {c['p99_ms']:>9.3f} | results {n_results:.1f}{rec}")
        return row

    def run_case(self, case: Case) -> dict[str, Any]:
        for params in case.calls:                       # warm-up, ignored
            self.api.goal(self.info.name, case.goal, params)
        client_ms: list[float] = []
        db_ms: list[float] = []
        counts: list[int] = []
        for _ in range(self.passes):
            for params in case.calls:
                ans, ms = self.api.goal(self.info.name, case.goal, params)
                client_ms.append(ms)
                db_ms.append(float(ans["db_ms"]))
                counts.append(int(ans["n"]))
        return self._row(case.goal, case.label, case.k, client_ms, db_ms, float(np.mean(counts)))

    def run_goal1(self, data: goal1.Goal1Data, k: int, n: int, warmup: int,
                  setting: tuple[str, str] | None = None) -> dict[str, Any]:
        res = goal1.run(self.api, self.info, data, n, k, passes=self.passes, warmup=warmup)
        return self._row(1, f"first {res.n} test queries, k={k}", k, res.client_ms, res.db_ms,
                         res.returned / max(res.n, 1), recall=res.recall, setting=setting)


def run(dataset: str, goals: tuple[int, ...] = ALL_GOALS, ks: list[int] | None = None, n_queries: int = 1000,
        warmup: int = 200, passes: int = 3, sweep: list[int] | None = None, full_check: bool = False,
        log: Callable[..., None] = print) -> list[dict[str, Any]]:
    info = ds.info(dataset)
    ks = ks or k_values(info)
    t_start = time.perf_counter()
    with Api() as api:
        api.wait_ready()
        runner = Runner(api, info, passes=passes, log=log)
        log(f"Benchmark {info.name}: {info.rows:,} x {info.dim}, index={runner.index['type']}, "
            f"Weaviate {runner.version}, k={ks}, {passes} timed passes")

        if 1 in goals:
            n = min(n_queries, info.n_queries or n_queries)
            data = goal1.load(info, n, max(ks))
            log(f"goal 1: {warmup} warm-up queries, then {n} queries x {passes}")
            for k in ks:
                if runner.index["type"] == "hnsw" and sweep:
                    for ef in sweep:
                        api.set_ef(info.name, ef)
                        runner.run_goal1(data, k, n, warmup, setting=("ef", str(ef)))
                    api.set_ef(info.name, -1)
                else:
                    runner.run_goal1(data, k, n, warmup)
            if full_check and info.n_queries and info.n_queries > n:
                full = goal1.load(info, info.n_queries, max(ks))
                for k in ks:
                    res = goal1.run(api, info, full, info.n_queries, k, passes=1)
                    log(f"goal 1 full test set: recall@{k} over {res.n} queries = {res.recall:.6f}")

        for case in cases(info, goals, ks):
            runner.run_case(case)

        payload = {
            "dataset": info.as_dict(),
            "protocol": {"goals": list(goals), "k": ks, "n_queries": n_queries, "warmup": warmup,
                         "passes": passes, "sweep": sweep},
            "server": runner.stats,
            "client": metrics.container_info(),
            "host": metrics.host_info(),
            "date": results.now().isoformat(),
            "elapsed_s": round(time.perf_counter() - t_start, 1),
            "rows": runner.rows,
        }
        path = results.write_run_log(info.name, "search", payload)
        log(f"\nappended {len(runner.rows)} rows to {settings.RESULTS_DIR / 'search.csv'}; run log {path}")
        return runner.rows
