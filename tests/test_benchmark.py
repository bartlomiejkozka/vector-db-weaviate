"""Unit tests of the measurement side: result files, latency statistics, recall with ties,
and the parameter sets of the benchmark (Common Baseline §3, §6, §7) - no database."""

import math
import tempfile
import unittest
from pathlib import Path

from wvbench import benchmark, metrics, results
from wvbench import dataset as ds


def info(name="cohere-small-100k", rows=100_000, gt_k=1000, radius=0.142):
    return ds.DatasetInfo(name, "", "registry", rows, 768, "cosine", "cosine", "float32", 1000, gt_k, radius)


class ResultFilesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._orig = results.settings.RESULTS_DIR
        results.settings.RESULTS_DIR = Path(self.tmp.name)

    def tearDown(self):
        results.settings.RESULTS_DIR = self._orig
        self.tmp.cleanup()

    def test_baseline_columns_first_and_in_order(self):
        self.assertEqual(results.BUILD_COLUMNS[:14], [
            "group", "system", "version", "dataset", "ingest_s", "index_s", "index_type", "db_mb",
            "index_mb", "peak_mem_mb", "cpu", "cores", "ram_gb", "date"])
        self.assertEqual(results.SEARCH_COLUMNS[:14], [
            "group", "system", "version", "dataset", "k", "setting_name", "setting_value", "recall",
            "p50_ms", "p95_ms", "p99_ms", "db_p50_ms", "db_p95_ms", "db_p99_ms"])

    def test_append_and_unknown_column(self):
        path = results.append_csv("search.csv", results.SEARCH_COLUMNS, {"goal": 2, "mean_ms": 1.5})
        self.assertEqual(path.read_text().splitlines()[0].split(","), results.SEARCH_COLUMNS)
        with self.assertRaises(ValueError):
            results.append_csv("search.csv", results.SEARCH_COLUMNS, {"qps": 1})

    def test_old_header_is_set_aside(self):
        old = Path(self.tmp.name) / "search.csv"
        old.write_text("group,qps\nweaviate,1\n")
        results.append_csv("search.csv", results.SEARCH_COLUMNS, {"goal": 2})
        self.assertEqual(old.read_text().splitlines()[0].split(","), results.SEARCH_COLUMNS)
        self.assertEqual(len(list(Path(self.tmp.name).glob("search.old-*.csv"))), 1)


class MetricsTest(unittest.TestCase):
    def test_latency_stats(self):
        s = metrics.latency_stats([float(i) for i in range(1, 101)], prefix="db_")
        self.assertAlmostEqual(s["db_mean_ms"], 50.5)
        self.assertAlmostEqual(s["db_p50_ms"], 50.5)
        self.assertAlmostEqual(s["db_p99_ms"], 99.01, places=2)
        self.assertIsNone(metrics.latency_stats([])["mean_ms"])

    def test_recall_exact_and_ties(self):
        gt_ids, gt_d = [1, 2, 3], [0.1, 0.2, 0.3]
        self.assertEqual(metrics.recall_at_k([1, 2, 3], [0.1, 0.2, 0.3], gt_ids, gt_d, 3), 1.0)
        # id 9 is not a true neighbor but ties with rank 2 (0.3 vs 0.300005): accepted
        self.assertEqual(metrics.recall_at_k([1, 2, 9], [0.1, 0.2, 0.300005], gt_ids, gt_d, 3), 1.0)
        # a real miss: distance differs by more than 1e-5
        self.assertAlmostEqual(metrics.recall_at_k([1, 2, 9], [0.1, 0.2, 0.31], gt_ids, gt_d, 3), 2 / 3)
        # only the first k count
        self.assertEqual(metrics.recall_at_k([1, 7], [0.1, 0.5], gt_ids, gt_d, 1), 1.0)
        self.assertEqual(metrics.recall_at_k([5], [0.4], [1], [math.nan], 1), 0.0)

    def test_count_cpus(self):
        self.assertEqual(metrics.count_cpus("0-3"), 4)
        self.assertEqual(metrics.count_cpus("0,2,4-5"), 4)
        self.assertIsNone(metrics.count_cpus(None))


class ParameterSetsTest(unittest.TestCase):
    def test_cases_follow_section_7(self):
        cs = benchmark.cases(info())
        by_goal = {}
        for c in cs:
            by_goal.setdefault(c.goal, []).append(c)
        self.assertEqual(sorted(by_goal), [2, 3, 4, 5, 6, 7, 10, 11])
        self.assertEqual([c.k for c in by_goal[2]], [10, 100])
        self.assertEqual(len(by_goal[2][0].calls), 100)                      # 100 test ids
        self.assertEqual(by_goal[2][0].calls[1], ["1000", "10"])
        ids = ",".join(str(i) for i in range(0, 100_000, 10_000))
        self.assertEqual(by_goal[4][0].calls, [[ids, "10"]])                  # one call with the 10 ids
        self.assertEqual(by_goal[5][0].calls[0], ["0", "0.142"])
        self.assertEqual(by_goal[10][0].calls[0], ["0", "0.071", "0.142"])    # r_min = radius / 2
        self.assertEqual(by_goal[6][0].calls, [[ids, "0.142"]])
        self.assertEqual(by_goal[7][0].calls[0], ["0", "99999", "10"])

    def test_k_limited_by_ground_truth(self):
        self.assertEqual(benchmark.k_values(info(gt_k=10)), [10])
        self.assertEqual(benchmark.k_values(info(gt_k=100)), [10, 100])

    def test_no_radius_skips_range_goals(self):
        goals = {c.goal for c in benchmark.cases(info(radius=None))}
        self.assertFalse(goals & {5, 6, 10, 11})

    def test_radii_in_registry(self):
        reg = ds.registry()["datasets"]
        expected = {"cohere-small-100k": 0.142, "nytimes-256-angular": 0.604, "glove-200-angular": 0.563,
                    "pubmed-arxiv": 0.269, "ccnews-nomic-768-normalized": 0.198}
        for name, r in expected.items():
            self.assertEqual(reg[name]["median_radius"], r)


if __name__ == "__main__":
    unittest.main()
