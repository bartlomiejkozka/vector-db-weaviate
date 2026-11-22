"""Unit tests for the CLI goals (db 1, 2, 4, 5, 6, 7, 8)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from wvbench import dataset as ds, settings
from wvbench.goals import (
    benchmark_query,
    cluster,
    cluster_knn,
    distance,
    kmeans,
    knn,
    radius,
)
from wvbench.settings import ConfigError


class TestGoals(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.dataset_dir = Path(self.tmp_dir.name) / "test-ds"
        self.dataset_dir.mkdir(parents=True)

        # Mock settings DATA_DIR and RESULTS_DIR
        self._orig_data_dir = settings.DATA_DIR
        self._orig_results_dir = settings.RESULTS_DIR
        settings.DATA_DIR = Path(self.tmp_dir.name)
        settings.RESULTS_DIR = Path(self.tmp_dir.name) / "results"
        settings.RESULTS_DIR.mkdir(parents=True)

        # 4 train vectors (2D):
        # 0: [1.0, 0.0]
        # 1: [0.99, 0.01] (very close to 0)
        # 2: [0.0, 1.0]   (perpendicular)
        # 3: [-1.0, 0.0]  (opposite)
        with open(self.dataset_dir / "train.csv", "w", encoding="utf-8") as f:
            f.write("id,vector\n")
            f.write('0,"[1.0, 0.0]"\n')
            f.write('1,"[0.99, 0.01]"\n')
            f.write('2,"[0.0, 1.0]"\n')
            f.write('3,"[-1.0, 0.0]"\n')

        # 2 test vectors
        with open(self.dataset_dir / "test.csv", "w", encoding="utf-8") as f:
            f.write("id,vector\n")
            f.write('0,"[1.0, 0.0]"\n')
            f.write('1,"[0.0, 1.0]"\n')

        # ground truth
        with open(self.dataset_dir / "ground_truth.csv", "w", encoding="utf-8") as f:
            f.write("query_id,rank,neighbor_id,distance\n")
            f.write("0,0,0,0.0\n")
            f.write("0,1,1,0.0001\n")
            f.write("1,0,2,0.0\n")
            f.write("1,1,1,1.0\n")

    def tearDown(self):
        settings.DATA_DIR = self._orig_data_dir
        settings.RESULTS_DIR = self._orig_results_dir
        self.tmp_dir.cleanup()

    def test_goal7_distance(self):
        # Distance between [1.0, 0.0] and [0.0, 1.0] should be 1.0 (cosine distance)
        dist = distance.run(["0", "2"], "test-ds")
        self.assertAlmostEqual(dist, 1.0, places=5)

        # Distance between identical vector [1.0, 0.0] and itself is 0.0
        dist_self = distance.run(["0", "0"], "test-ds")
        self.assertAlmostEqual(dist_self, 0.0, places=5)

        # Distance between opposite vectors [1.0, 0.0] and [-1.0, 0.0] is 2.0
        dist_opp = distance.run(["0", "3"], "test-ds")
        self.assertAlmostEqual(dist_opp, 2.0, places=5)

        # Invalid bounds
        with self.assertRaises(ConfigError):
            distance.run(["0", "999"], "test-ds")

    def test_goal4_kmeans(self):
        # 2 clusters, 3 iterations on 4 vectors
        results = kmeans.run(["2", "3"], "test-ds")
        self.assertEqual(len(results), 2)
        total_members = sum(size for _, size in results)
        self.assertEqual(total_members, 4)

        # Verify cluster file was written
        cluster_file = settings.RESULTS_DIR / "clusters" / "test-ds.npy"
        self.assertTrue(cluster_file.exists())
        labels = np.load(cluster_file)
        self.assertEqual(len(labels), 4)

        # Test Goal 5: read cluster of stored vector 0
        c0 = cluster.run(["0"], "test-ds")
        self.assertEqual(c0, int(labels[0]))

        # Test Goal 6: filtered KNN inside cluster
        # Vector 0 and vector 1 should be in the same cluster because they are almost identical
        c1 = cluster.run(["1"], "test-ds")
        self.assertEqual(c0, c1)

        knn_res = cluster_knn.run(["0", "2"], "test-ds")
        # Should return neighbor 1, and NOT 0 itself
        self.assertTrue(len(knn_res) >= 1)
        self.assertEqual(knn_res[0][0], 1)

    def test_goal1_validation(self):
        with self.assertRaises(ConfigError):
            knn.run(["0"], "test-ds")  # missing k
        with self.assertRaises(ConfigError):
            knn.run(["0", "0"], "test-ds")  # k < 1
        with self.assertRaises(ConfigError):
            knn.run(["0", "150"], "test-ds")  # k > 100
        with self.assertRaises(ConfigError):
            knn.run(["999", "5"], "test-ds")  # id out of range

    def test_goal2_validation(self):
        with self.assertRaises(ConfigError):
            radius.run(["0"], "test-ds")
        with self.assertRaises(ConfigError):
            radius.run(["0", "-0.1"], "test-ds")  # radius < 0
        with self.assertRaises(ConfigError):
            radius.run(["0", "2.5"], "test-ds")  # radius > 2
        with self.assertRaises(ConfigError):
            radius.run(["999", "0.5"], "test-ds")  # id out of range


if __name__ == "__main__":
    unittest.main()
