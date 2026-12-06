"""Unit tests of the goals (wvbench.queries) against the exact numpy backend - no database."""

import unittest

import numpy as np

from wvbench import queries as q
from wvbench.queries import Ctx, GoalError, NumpyBackend


def cos_dist(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return 1.0 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b))


def parse_pairs(lines):
    return [(int(a), float(b)) for a, b in (line.split() for line in lines)]


class SmallSetTest(unittest.TestCase):
    """Hand-made 2D vectors: angles make the distances easy to reason about."""

    def setUp(self):
        angles = np.deg2rad([0, 10, 20, 90, 100, 180, 5, 95])
        self.vecs = np.stack([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)
        self.vecs[2] *= 3.0                      # length must not matter for cosine
        self.be = NumpyBackend(self.vecs)
        self.ctx = Ctx(rows=len(self.vecs), max_k=5)

    def run_goal(self, goal, *params):
        return q.run(goal, self.be, self.ctx, [str(p) for p in params])

    def test_goal2_excludes_itself(self):
        res = self.run_goal(2, 0, 3)
        hits = parse_pairs(res.lines)
        self.assertEqual([i for i, _ in hits], [6, 1, 2])      # 5, 10, 20 degrees away
        self.assertNotIn(0, [i for i, _ in hits])
        self.assertAlmostEqual(hits[0][1], cos_dist(self.vecs[0], self.vecs[6]), places=5)

    def test_goal3_k_per_member(self):
        res = self.run_goal(3, "0,3", 2)
        rows = [line.split() for line in res.lines]
        self.assertEqual(len(rows), 4)
        self.assertEqual([(int(m), int(i)) for m, i, _ in rows], [(0, 6), (0, 1), (3, 7), (3, 4)])

    def test_goal4_k_in_total(self):
        res = self.run_goal(4, "0,3", 3)
        hits = parse_pairs(res.lines)
        ids = [i for i, _ in hits]
        self.assertEqual(len(ids), 3)
        self.assertNotIn(0, ids)
        self.assertNotIn(3, ids)
        self.assertEqual(ids[:2], [6, 7])                       # both 5 degrees from a member
        self.assertEqual(sorted(d for _, d in hits), [d for _, d in hits])

    def test_merge_keeps_smallest_distance_once(self):
        merged = q.merge_k_total([[(5, 0.3), (7, 0.1)], [(5, 0.2), (1, 0.0)]], exclude={1}, k=10)
        self.assertEqual(merged, [(7, 0.1), (5, 0.2)])

    def test_goal5_radius_inclusive(self):
        r = cos_dist(self.vecs[0], self.vecs[1])                 # exactly the 10-degree neighbor
        res = self.run_goal(5, 0, f"{r:.9f}")
        self.assertEqual(sorted(i for i, _ in parse_pairs(res.lines)), [1, 6])

    def test_goal5_at_most_100(self):
        rng = np.random.default_rng(0)
        be = NumpyBackend(rng.normal(size=(500, 8)).astype(np.float32))
        res = q.run(5, be, Ctx(rows=500), ["0", "2"])
        self.assertEqual(res.n, 100)
        dists = [d for _, d in parse_pairs(res.lines)]
        self.assertEqual(dists, sorted(dists))

    def test_goal6_union_counted_once(self):
        r = cos_dist(self.vecs[0], self.vecs[2]) + 1e-4         # 20 degrees
        res = self.run_goal(6, "0,1", f"{r:.6f}")
        # around 0: {1,2,6}; around 1: {0,2,6}; union minus members {0,1} = {2,6}
        self.assertEqual(res.lines, ["2"])

    def test_goal7_midpoint(self):
        mid = q.midpoint(self.vecs[0], self.vecs[3])
        self.assertAlmostEqual(float(np.linalg.norm(mid)), 1.0, places=6)
        res = self.run_goal(7, 0, 3, 2)
        ids = [i for i, _ in parse_pairs(res.lines)]
        self.assertNotIn(0, ids)
        self.assertNotIn(3, ids)
        self.assertEqual(ids, [2, 1])                            # 45 degrees: 20 and 10 are closest

    def test_goal10_donut(self):
        r_min = cos_dist(self.vecs[0], self.vecs[1])             # 10 degrees, inclusive
        r_max = cos_dist(self.vecs[0], self.vecs[2])             # 20 degrees, inclusive
        res = self.run_goal(10, 0, f"{r_min:.9f}", f"{r_max:.9f}")
        self.assertEqual([i for i, _ in parse_pairs(res.lines)], [1, 2])
        with self.assertRaises(GoalError):
            self.run_goal(10, 0, 0.5, 0.1)

    def test_goal11_statistics(self):
        r = cos_dist(self.vecs[0], self.vecs[2]) + 1e-4
        res = self.run_goal(11, "0,3", f"{r:.6f}")
        count, mean, median, std, var = res.lines[0].split()
        expected = [cos_dist(self.vecs[0], self.vecs[i]) for i in (1, 2, 6)] + \
                   [cos_dist(self.vecs[3], self.vecs[i]) for i in (4, 7)]
        self.assertEqual(int(count), 5)
        self.assertAlmostEqual(float(mean), np.mean(expected), places=5)
        self.assertAlmostEqual(float(median), np.median(expected), places=5)
        self.assertAlmostEqual(float(std), np.std(expected), places=5)
        self.assertAlmostEqual(float(var), np.var(expected), places=5)

    def test_distance_stats_empty(self):
        self.assertEqual(q.distance_stats([])[0], 0)

    def test_validation(self):
        bad = [
            (2, "8", "3"),            # id out of range
            (2, "0", "6"),            # k > max_k
            (2, "0", "0"),            # k < 1
            (2, "x", "3"),
            (2, "0"),                 # arity
            (3, "0, 1", "2"),         # spaces in ids
            (5, "0", "2.5"),          # radius > 2
            (99, "0"),                # unknown goal
        ]
        for params in bad:
            with self.subTest(params=params), self.assertRaises(GoalError):
                self.run_goal(*params)


class RangeSearchTest(unittest.TestCase):
    def test_within_grows_the_limit_until_complete(self):
        rng = np.random.default_rng(2)
        be = NumpyBackend(rng.normal(size=(400, 4)).astype(np.float32))
        calls = []
        search = be.search
        be.search = lambda v, limit, distance=None: calls.append(limit) or search(v, limit, distance)
        orig = q.RANGE_START_LIMIT
        q.RANGE_START_LIMIT = 5
        try:
            hits = q.within(be, Ctx(rows=400), be.vectors[0], 1.0)
        finally:
            q.RANGE_START_LIMIT = orig
        expected = search(be.vectors[0], 400, distance=1.0)
        self.assertEqual(hits, expected)                       # complete and exact
        self.assertGreater(len(expected), 40)
        self.assertEqual(calls[:3], [5, 40, 320])              # limit x8 while the answer is full


class ExactSearchTest(unittest.TestCase):
    """The numpy backend is the reference for Weaviate's flat index: check it is exact."""

    def test_search_matches_brute_force(self):
        rng = np.random.default_rng(1)
        data = rng.normal(size=(300, 16)).astype(np.float32)
        be = NumpyBackend(data)
        query = rng.normal(size=16).astype(np.float32)
        hits = be.search(query, 10)
        brute = sorted(((cos_dist(query, v), i) for i, v in enumerate(data)))[:10]
        self.assertEqual([i for i, _ in hits], [i for _, i in brute])
        for (_, d), (bd, _) in zip(hits, brute):
            self.assertAlmostEqual(d, bd, places=5)


if __name__ == "__main__":
    unittest.main()
