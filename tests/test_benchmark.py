"""Unit tests for the benchmark module (Section 3 measurements)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from wvbench import results
from wvbench.benchmark import apply_setting, restore_default_setting


class TestBenchmark(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self._orig_results = results.settings.RESULTS_DIR
        results.settings.RESULTS_DIR = Path(self.tmp_dir.name)

    def tearDown(self):
        results.settings.RESULTS_DIR = self._orig_results
        self.tmp_dir.cleanup()

    def test_search_csv_columns(self):
        row = {
            "group": "weaviate",
            "system": "weaviate",
            "version": "1.40.1",
            "dataset": "cohere-small-100k",
            "k": 10,
            "setting_name": "ef",
            "setting_value": "64",
            "recall": 0.9625,
            "p50_ms": 1.25,
            "p95_ms": 2.10,
            "p99_ms": 3.45,
            "db_p50_ms": None,
            "db_p95_ms": None,
            "db_p99_ms": None,
            "qps": 800.0,
            "peak_mem_mb": 512.0,
        }
        path = results.append_csv("search.csv", results.SEARCH_COLUMNS, row)
        self.assertTrue(path.exists())
        content = path.read_text()
        self.assertIn("db_p50_ms", content)
        self.assertIn("0.9625", content)
        self.assertIn("1.25", content)

    def test_percentile_calculations(self):
        # 100 sample latencies
        latencies = [float(i) for i in range(1, 101)]
        p50 = float(np.percentile(latencies, 50))
        p95 = float(np.percentile(latencies, 95))
        p99 = float(np.percentile(latencies, 99))
        self.assertAlmostEqual(p50, 50.5, places=1)
        self.assertAlmostEqual(p95, 95.05, places=1)
        self.assertAlmostEqual(p99, 99.01, places=1)

    def test_headline_selection(self):
        # Simulate results for ef = 16, 32, 64, 128
        rows = [
            {"k": 10, "setting_value": 16, "recall": 0.88, "p50_ms": 0.5},
            {"k": 10, "setting_value": 32, "recall": 0.93, "p50_ms": 0.8},
            {"k": 10, "setting_value": 64, "recall": 0.96, "p50_ms": 1.2},
            {"k": 10, "setting_value": 128, "recall": 0.98, "p50_ms": 1.9},
        ]
        qualifying = [r for r in rows if r["recall"] >= 0.95]
        best = min(qualifying, key=lambda x: x["setting_value"])
        # Lowest setting reaching recall >= 0.95 is ef = 64
        self.assertEqual(best["setting_value"], 64)
        self.assertEqual(best["p50_ms"], 1.2)


if __name__ == "__main__":
    unittest.main()
