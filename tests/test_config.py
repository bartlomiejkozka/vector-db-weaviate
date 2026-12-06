"""Unit tests of the configuration logic (no database, no dataset files).

    PYTHONPATH=src python -m unittest discover -s tests
"""

import os
import unittest
import uuid
from unittest import mock

from wvbench import cliargs, indexing, sizing
from wvbench import dataset as ds
from wvbench.resolve import OversizeError, resolve
from wvbench.settings import ConfigError, ProfileConfig, parse_params


def _from_registry(name: str) -> ds.DatasetInfo:
    reg = ds.registry()["datasets"][name]
    return ds.DatasetInfo(name, "", "registry", reg["rows"], reg["dim"], reg["distance"],
                          ds.METRICS[reg["distance"]], "float32", None, None)


EXPECTED = {
    "cohere-small-100k": "small",
    "nytimes-256-angular": "small",
    "glove-200-angular": "small",
    "uform-wiki-1m": "small",
    "pubmed-arxiv": "small",
    "ccnews-nomic-768-normalized": "medium",
}

OVERSIZED_INFO = ds.DatasetInfo(
    name="oversized-test",
    path="",
    source="registry",
    rows=10_000_000,
    dim=768,
    distance="cosine",
    metric="cosine",
    point_type="float32",
    n_queries=1000,
    gt_k=100,
)


@mock.patch.dict(os.environ, {"WVB_PARAMS": "", "WVB_PROFILE": ""})
class ResolveTest(unittest.TestCase):
    def setUp(self):
        self.pc = ProfileConfig()

    def r(self, name, **kw):
        info = kw.pop("info", None) or _from_registry(name)
        return resolve(name, pc=self.pc, info=info, **kw)

    def test_flat_is_the_default(self):
        args = cliargs.parse(cliargs.parser("t"), ["cohere-small-100k"])
        self.assertEqual(args.index, "flat")
        self.assertEqual(cliargs.profile(args), "flat")
        r = self.r("cohere-small-100k", profile=cliargs.profile(args))
        self.assertEqual(r.index["index"], "flat")
        self.assertEqual(r.index["sweep_values"], [])

    def test_index_and_ingest_flags(self):
        p = cliargs.parser("t")
        cliargs.add_ingest(p)
        args = cliargs.parse(p, ["glove-200-angular", "--index", "hnsw", "--ingest", "server",
                                 "--stream-concurrency", "2"])
        self.assertIsNone(cliargs.profile(args))                  # automatic HNSW profile
        params = cliargs.params(args)
        self.assertIn("ingest.mode=server_side", params)
        self.assertIn("ingest.stream_concurrency=2", params)
        r = self.r("glove-200-angular", params=params)
        self.assertEqual(r.section("ingest")["mode"], "server_side")
        self.assertEqual(r.index["index"], "hnsw")

    def test_auto_profiles(self):
        for name, profile in EXPECTED.items():
            with self.subTest(name=name):
                r = self.r(name)
                self.assertEqual(r.settings.profile, profile)
                self.assertTrue(r.estimate.fits)
                self.assertEqual(r.info.metric, "cosine")

    def test_baseline_rule_simple_mode(self):
        # simple mode with full cache and no quantizer is the rule raw x 1.5 <= 12 GB
        for name in EXPECTED:
            with self.subTest(name=name):
                self.assertTrue(self.r(name, params=["estimator.mode=simple"]).estimate.fits)
        with self.assertRaises(OversizeError):
            self.r("oversized-test", info=OVERSIZED_INFO, params=["estimator.mode=simple"])

    def test_oversized_rejected_by_default(self):
        with self.assertRaises(OversizeError):
            self.r("oversized-test", info=OVERSIZED_INFO)

    def test_oversized_fallbacks(self):
        # 3M x 768 floats is ~9.2 GB raw: no HNSW rule matches, hnsw_rq8 (4x smaller) fits 12 GB
        medium_oversized = ds.DatasetInfo(
            name="medium-oversized", path="", source="registry",
            rows=3_000_000, dim=768, distance="cosine", metric="cosine",
            point_type="float32", n_queries=1000, gt_k=100
        )
        r = self.r("medium-oversized", info=medium_oversized, params=["oversize.policy=fallback"])
        self.assertEqual(r.settings.profile, "hnsw_rq8")
        self.assertTrue(r.estimate.fits)

    def test_manual_profile_and_precedence(self):
        r = self.r("cohere-small-100k", profile="large", params=["max_connections=40"])
        self.assertEqual(r.settings.profile, "large")
        self.assertEqual(r.index["max_connections"], 40)          # CLI beats profile
        self.assertEqual(r.index["ef_construction"], 128)        # from profile "large"
        with mock.patch.dict(os.environ, {"WVB_PARAMS": "max_connections=20,ingest.batch_size=500"}):
            r = self.r("cohere-small-100k", params=["max_connections=40"])
            self.assertEqual(r.index["max_connections"], 40)      # CLI beats env
            self.assertEqual(r.section("ingest")["batch_size"], 500)

    def test_manual_oversize_needs_flag(self):
        with self.assertRaises(OversizeError):
            self.r("oversized-test", info=OVERSIZED_INFO, profile="large")
        r = self.r("oversized-test", info=OVERSIZED_INFO, profile="large", allow_oversize=True)
        self.assertFalse(r.estimate.fits)

    def test_unknown_keys_rejected(self):
        for p in ("nope=1", "ingest.nope=1", "nosection.x=1"):
            with self.subTest(p=p), self.assertRaises(ConfigError):
                self.r("cohere-small-100k", params=[p])
        with self.assertRaises(ConfigError):
            self.r("cohere-small-100k", profile="does-not-exist")

    def test_vector_cache_limits_memory(self):
        full = self.r("ccnews-nomic-768-normalized").estimate
        part = self.r("ccnews-nomic-768-normalized", params=["vector_cache_max_objects=100000"]).estimate
        self.assertLess(part.vector_bytes, full.vector_bytes)


class SizingTest(unittest.TestCase):
    def test_compression(self):
        base = {"index": "hnsw", "quantizer": "none"}
        self.assertEqual(sizing.compression_factor(base, 768), 1)
        self.assertEqual(sizing.compression_factor({**base, "quantizer": "rq", "rq_bits": 8}, 768), 4)
        self.assertEqual(sizing.compression_factor({**base, "quantizer": "rq", "rq_bits": 1}, 768), 32)
        self.assertEqual(sizing.compression_factor({"index": "flat", "quantizer": "none"}, 768), 1)

    def test_rules(self):
        rules = [{"profile": "a", "max_raw_gb": 1, "min_dim": 500}, {"profile": "b", "max_raw_gb": 1}]
        self.assertEqual(sizing.select_profile(rules, 1000, 1000)[0], "a")
        self.assertEqual(sizing.select_profile(rules, 1000, 100)[0], "b")
        self.assertIsNone(sizing.select_profile(rules, 10**9, 100)[0])


class MiscTest(unittest.TestCase):
    def test_names(self):
        self.assertEqual(ds.table_name("cohere-small-100k"), "cohere_small_100k")
        self.assertEqual(ds.collection_name("cohere-small-100k"), "Cohere_small_100k")

    def test_uuid_roundtrip(self):
        for row in (0, 1, 443321, 5_233_328):
            self.assertEqual(ds.uuid_row(ds.row_uuid(row)), row)
            self.assertEqual(ds.uuid_row(str(ds.row_uuid(row))), row)
        self.assertEqual(ds.row_uuid(5), uuid.UUID("00000000-0000-0000-0000-000000000005"))

    def test_parse_vector_string(self):
        vec = ds.parse_vector_string("[-0.234, 0.5, 1.25]")
        self.assertEqual(len(vec), 3)
        self.assertAlmostEqual(float(vec[1]), 0.5, places=5)

    def test_parse_params(self):
        self.assertEqual(parse_params(["a=1", "b=0.5", "c=true", "d=x", "e=[1;2]"]),
                         {"a": 1, "b": 0.5, "c": True, "d": "x", "e": [1, 2]})
        with self.assertRaises(ConfigError):
            parse_params(["novalue"])

    def test_timing_mode(self):
        with mock.patch.dict(os.environ, {"ASYNC_INDEXING": ""}):
            self.assertEqual(indexing.timing_mode({"mode": "auto"}, {"ASYNC_INDEXING": "true"}), "async")
            self.assertEqual(indexing.timing_mode({"mode": "auto"}, {"ASYNC_INDEXING": "false"}), "sync")
            with self.assertRaises(ConfigError):
                indexing.timing_mode({"mode": "sync"}, {"ASYNC_INDEXING": "true"})
            with self.assertRaises(ConfigError):
                indexing.timing_mode({"mode": "auto"}, {})
        with mock.patch.dict(os.environ, {"ASYNC_INDEXING": "false"}):
            self.assertEqual(indexing.timing_mode({"mode": "auto"}, {}), "sync")
            # flat: no index, the configured HNSW timing mode does not matter
            self.assertEqual(indexing.timing_mode({"mode": "async"}, {}, "flat"), "sync")


if __name__ == "__main__":
    unittest.main()
