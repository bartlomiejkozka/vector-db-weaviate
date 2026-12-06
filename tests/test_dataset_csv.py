"""Unit tests for CSV dataset parsing (train.csv, test.csv, ground_truth.csv)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from wvbench import dataset as ds


class TestDatasetCsv(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp_dir.name)

        # Create train.csv
        train_csv = self.path / "train.csv"
        with open(train_csv, "w", encoding="utf-8") as f:
            f.write("id,vector\n")
            f.write('0,"[0.1, 0.2, 0.3]"\n')
            f.write('1,"[0.4, 0.5, 0.6]"\n')
            f.write('2,"[0.7, 0.8, 0.9]"\n')
            f.write('3,"[1.0, 1.1, 1.2]"\n')

        # Create test.csv
        test_csv = self.path / "test.csv"
        with open(test_csv, "w", encoding="utf-8") as f:
            f.write("id,vector\n")
            f.write('0,"[0.15, 0.25, 0.35]"\n')
            f.write('1,"[0.45, 0.55, 0.65]"\n')

        # Create ground_truth.csv
        gt_csv = self.path / "ground_truth.csv"
        with open(gt_csv, "w", encoding="utf-8") as f:
            f.write("query_id,rank,neighbor_id,distance\n")
            f.write("0,0,0,0.01\n")
            f.write("0,1,1,0.05\n")
            f.write("1,0,1,0.02\n")
            f.write("1,1,2,0.06\n")

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_iter_train(self):
        chunks = list(ds.iter_train(self.path, chunk_rows=2))
        self.assertEqual(len(chunks), 2)
        start0, data0 = chunks[0]
        self.assertEqual(start0, 0)
        self.assertEqual(data0.shape, (2, 3))
        np.testing.assert_allclose(data0[0], [0.1, 0.2, 0.3], rtol=1e-5)

        start1, data1 = chunks[1]
        self.assertEqual(start1, 2)
        self.assertEqual(data1.shape, (2, 3))
        np.testing.assert_allclose(data1[1], [1.0, 1.1, 1.2], rtol=1e-5)

    def test_read_rows(self):
        rows = ds.read_rows(self.path, "train", [3, 1])
        self.assertEqual(rows.shape, (2, 3))
        np.testing.assert_allclose(rows[0], [1.0, 1.1, 1.2], rtol=1e-5)
        np.testing.assert_allclose(rows[1], [0.4, 0.5, 0.6], rtol=1e-5)

    def test_queries(self):
        q = ds.queries(self.path)
        self.assertEqual(q.shape, (2, 3))
        np.testing.assert_allclose(q[0], [0.15, 0.25, 0.35], rtol=1e-5)

    def test_ground_truth(self):
        gt = ds.ground_truth(self.path, max_k=2)
        self.assertEqual(gt.shape, (2, 2))
        self.assertEqual(gt[0, 0], 0)
        self.assertEqual(gt[0, 1], 1)
        self.assertEqual(gt[1, 0], 1)
        self.assertEqual(gt[1, 1], 2)

    def test_ground_truth_with_distances(self):
        ids, dists = ds.ground_truth_with_distances(self.path, n_queries=1, max_k=3)
        self.assertEqual(ids.shape, (1, 3))
        self.assertEqual(list(ids[0]), [0, 1, -1])               # only 2 neighbors in the file
        self.assertAlmostEqual(dists[0, 1], 0.05)
        self.assertTrue(np.isnan(dists[0, 2]))


if __name__ == "__main__":
    unittest.main()
