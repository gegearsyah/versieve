#!/usr/bin/env python3
"""Unit and contract tests for scripts/run-weft-ring-retrieval-bench.py.

Runs purely on CPU (`CUDA_VISIBLE_DEVICES="-1"`, `OMP_NUM_THREADS="2"`) on
synthetic temporary fixtures; never touches GPU or committed corpora.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "2")

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "run-weft-ring-retrieval-bench.py"


def load_module():
    spec = importlib.util.spec_from_file_location("run_weft_ring_retrieval_bench", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


class TestWeftRingRetrievalBench(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_mirror_latch_beats_flat_and_positional_window_on_interleaved_fixture(self):
        # Thread 1: opener A (id=0), interleaved Thread 2 noise (ids 1..4),
        # Thread 1 pivot X (id=5), interleaved Thread 2 (ids 6..7),
        # Thread 1 closing Latch A' (id=8) with zero lexical overlap to A.
        texts = [
            "ubuntu network interface eth0 drops randomly",   # 0: A (Thread 1)
            "nvidia driver crash kernel panic boot",          # 1: noise (Thread 2)
            "cuda toolkit install apt broken dependencies",   # 2: noise (Thread 2)
            "xorg display server black screen nvidia",        # 3: noise (Thread 2)
            "ubuntu network cable check router firmware",     # 4: distracting near-topic (Thread 3)
            "check dhcp lease renewal systemd resolved",      # 5: X pivot (Thread 1)
            "gnome shell freeze wayland session",             # 6: noise (Thread 2)
            "pulseaudio hdmi sound missing reboot",           # 7: noise (Thread 2)
            "dhclient lease fixed gateway timeout",           # 8: A' Latch (Thread 1, 0 overlap w/ q or A)
            "ubuntu network interface wifi slow ping",        # 9: distracting near-topic (Thread 4)
            "ubuntu network interface drops packet loss",     # 10: distracting near-topic (Thread 5)
            "ubuntu network adapter reset dns fail",          # 11: distracting near-topic (Thread 6)
        ]
        authors = [f"u{i+1}" for i in range(len(texts))]
        tok_sets = [set(self.mod.tokenize(t)) for t in texts]
        q = self.mod.make_opener_query("ubuntu network interface drops")
        self.assertEqual(self.mod.jaccard_tokens(set(self.mod.tokenize(q)), tok_sets[8]), 0.0)

        bm25 = self.mod.FastBM25Index(texts)
        dense = self.mod.DenseTfidfSvdIndex(texts, n_components=6, seed=20261203)

        # Build concentric ring for Thread 1 [0, 5, 8] -> [A=0, X=5, A'=8]
        ring_idx = self.mod.RingKnowledgeIndex()
        ordered, piv = self.mod.build_concentric_ring_from_cluster(
            [0, 5, 8],
            {(0, 5): 0.9, (5, 8): 0.9, (0, 8): 0.85},
            authors,
            tok_sets,
            anchor_first=0,
            anchor_last=8,
            anchor_pivot=5,
        )
        self.assertEqual(ordered, [0, 5, 8])
        self.assertEqual(piv, 5)
        ring_idx.add_ring(ordered, piv)

        k = 4
        bm_topk = bm25.topk(q, k)
        svd_topk = dense.topk(q, k)
        seed = bm_topk[0]
        self.assertEqual(seed, 0)
        win = texts[0:4]
        win_ids = [0, 1, 2, 3]
        ring_ids, ring_canon = ring_idx.retrieve(seed, k, bm_topk)

        # Opener 0 excluded from credit; Target Latch=8, Pivot=5
        self.assertNotIn(8, set(bm_topk) - {0})
        self.assertNotIn(8, set(svd_topk) - {0})
        self.assertNotIn(8, set(win_ids) - {0})
        self.assertIn(8, set(ring_ids) - {0})
        self.assertIn(5, set(ring_ids) - {0})
        self.assertEqual(ring_canon[:3], [0, 5, 8])
        self.assertEqual(len(win), k)
        self.assertEqual(len(ring_ids), k)

    def test_strict_latch_cluster_blocks_outlier_bridge(self):
        # Nodes 0,1 form clique; node 2 connects to 1 at 0.90 but to 0 at 0.10 (< tau_latch=0.35)
        scores = {(0, 1): 0.92, (1, 2): 0.90, (0, 2): 0.10}
        clusters = self.mod.strict_latch_cluster([0, 1, 2], scores, tau_pivot=0.65, tau_latch=0.35)
        self.assertEqual(sorted(clusters), [[0, 1], [2]])

        # Raising (0,2) above tau_latch allows merge
        scores_ok = {(0, 1): 0.92, (1, 2): 0.90, (0, 2): 0.40}
        clusters_ok = self.mod.strict_latch_cluster([0, 1, 2], scores_ok, tau_pivot=0.65, tau_latch=0.35)
        self.assertEqual(clusters_ok, [[0, 1, 2]])

    def test_radix_prefix_cache_and_zero_text_guard(self):
        cache = self.mod.RadixPrefixCache(block_chars=16, lru_capacity=128)
        prefix = "A" * 32
        cache.observe(prefix + "B" * 16)
        cache.observe(prefix + "C" * 16)
        st = cache.stats()
        self.assertEqual(st["totalBlocks"], 6)
        self.assertEqual(st["unboundedHitRate"], round(2 / 6, 6))
        self.assertEqual(st["lruHitRate"], round(2 / 6, 6))

        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "bad.json"
            with self.assertRaises(self.mod.LicenseTextLeak):
                self.mod.write_json(bad_path, {"ok": 1, "nested": [{"text": "leaked"}]})
            self.assertFalse(bad_path.exists())

    def test_fail_closed_missing_input_exits_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            out_r = base / "receipt.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--irc-test-dir", str(base / "missing_irc"),
                    "--out-receipt", str(out_r),
                ],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "2"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 2)
            last_err = proc.stderr.strip().splitlines()[-1]
            self.assertEqual(json.loads(last_err)["error"], "WEFT_RING_RETRIEVAL_INPUT_MISSING")
            self.assertFalse(out_r.exists())


if __name__ == "__main__":
    unittest.main()
