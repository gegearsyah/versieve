#!/usr/bin/env python3
"""Unit tests for scripts/run-weft-v2-prefix-cache-bench.py (offline, CPU-only)."""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = "2"

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = ROOT / "scripts" / "run-weft-v2-prefix-cache-bench.py"
SPEC = importlib.util.spec_from_file_location("run_weft_v2_prefix_cache_bench", SCRIPT_PATH)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


class PrefixCacheBenchTests(unittest.TestCase):
    def test_radix_prefix_cache_chained_hashing_and_lru(self) -> None:
        cache = MOD.RadixPrefixCache(block_chars=8, lru_capacity=3)
        b1, uh1, lh1 = cache.observe("AAAAAAAA" + "BBBBBBBB")
        self.assertEqual((b1, uh1, lh1), (2, 0, 0))
        # Exact same prefix hits both blocks
        b2, uh2, lh2 = cache.observe("AAAAAAAA" + "BBBBBBBB")
        self.assertEqual((b2, uh2, lh2), (2, 2, 2))
        # Divergent first block invalidates second block even though text matches
        b3, uh3, lh3 = cache.observe("XXXXXXXX" + "BBBBBBBB")
        self.assertEqual((b3, uh3, lh3), (2, 0, 0))
        # LRU capacity=3 evicted oldest block from earlier chain
        summary = cache.summary()
        self.assertEqual(summary["totalContextBlocks"], 6)
        self.assertEqual(summary["uniqueKvBlocksAllocated"], 4)

    def test_long_context_reorder_and_budget(self) -> None:
        self.assertEqual(MOD.long_context_reorder_items([0, 1, 2, 3, 4]), [0, 2, 4, 3, 1])
        packed, chosen = MOD.pack_pieces_under_budget(["aaa", "bbbb", "cccc"], budget_chars=7)
        self.assertEqual(packed, "aaabbbb")
        self.assertEqual(chosen, [0, 1])

    def test_ring_walk_recovers_bridge_paragraph(self) -> None:
        import numpy as np

        # Para 0 matches question ("Alpha"), Para 1 is distractor ("Alpha noise"),
        # Para 2 is bridge ("BridgeToken" -> zero overlap with query, connected to Para 0 via entity!)
        q_scores = np.array([0.9, 0.5, 0.0], dtype=np.float32)
        adj = [
            [(2, 0.8)],  # Para 0 links strongly to bridge Para 2
            [],
            [(0, 0.8)],
        ]
        chosen = MOD._ring_walk_rank(q_scores, adj, k=2, seed_count=1, tau_latch=0.1, bridge_weight=0.7)
        self.assertEqual(chosen, [0, 2])

    def test_end_to_end_fixture_and_fail_closed_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            se_dir = p / "se"
            se_dir.mkdir()
            units = {
                "u1": {"key": "u1", "theme": "t1", "type": "answer", "thread": "tr1", "userId": 1, "text": "alpha beta gamma delta"},
                "u2": {"key": "u2", "theme": "t1", "type": "comment", "thread": "tr1", "userId": 2, "text": "alpha epsilon zeta eta"},
                "u3": {"key": "u3", "theme": "t2", "type": "answer", "thread": "tr2", "userId": 3, "text": "theta iota kappa lambda"},
            }
            splits = {"trainThreadKeys": ["tr1", "tr2"], "evalThreadKeys": ["ev1"]}
            (se_dir / "units.json").write_text(json.dumps(units), encoding="utf-8")
            (se_dir / "splits.json").write_text(json.dumps(splits), encoding="utf-8")

            eval_q = p / "eval_q.jsonl"
            eval_q.write_text(
                json.dumps({"id": "q1", "theme": "t1", "threadKey": "ev1", "question": "alpha beta", "expectedAnswer": "ok"}) + "\n"
                + json.dumps({"id": "q2", "theme": "t1", "threadKey": "ev1", "question": "alpha gamma", "expectedAnswer": "ok"}) + "\n",
                encoding="utf-8",
            )

            rc = p / "rc.jsonl"
            re_p = p / "re.jsonl"
            doc1 = {"id": "rc-0", "text": "## t1 / answer\nalpha beta gamma delta\n\n## t1 / comment\nalpha epsilon zeta eta\n\n"}
            doc2 = {"id": "rc-1", "text": "## t2 / answer\ntheta iota kappa lambda\n\n"}
            rc.write_text(json.dumps(doc1) + "\n" + json.dumps(doc2) + "\n", encoding="utf-8")
            re_p.write_text(json.dumps(doc1) + "\n" + json.dumps(doc2) + "\n", encoding="utf-8")

            mq = p / "musique_dev.jsonl"
            m_row = {
                "id": "m1",
                "hops": 2,
                "question": "Who built AlphaTower in ZetaCity?",
                "answer": "Bob",
                "supportingParagraphIndices": [0, 2],
                "decompositionSteps": [
                    {"id": 1, "question": "Where is AlphaTower?", "answer": "ZetaCity"},
                    {"id": 2, "question": "Who built ZetaCity landmarks?", "answer": "Bob"},
                ],
                "paragraphs": [
                    {"idx": 0, "title": "AlphaTower", "paragraphText": "AlphaTower stands in ZetaCity.", "is_supporting": True},
                    {"idx": 1, "title": "OtherTower", "paragraphText": "AlphaTower replica stands elsewhere.", "is_supporting": False},
                    {"idx": 2, "title": "ZetaCity", "paragraphText": "ZetaCity landmarks were built by Bob.", "is_supporting": True},
                    {"idx": 3, "title": "Noise", "paragraphText": "Unrelated topic here.", "is_supporting": False},
                ],
            }
            mq.write_text(json.dumps(m_row) + "\n", encoding="utf-8")

            wa = MOD.run_workload_a(eval_q, se_dir, rc, re_p, seed=20261203, budget_chars=512)
            wb = MOD.run_workload_b(mq, seed=20261203, pooled_questions=1)
            self.assertEqual(wa["evalQuestions"], 2)
            self.assertEqual(wb["devQuestions"], 1)

            with self.assertRaises(MOD.LicenseTextLeak):
                MOD.write_json(p / "bad.json", {"text": "leak"})

            # Fail closed on split leakage
            eval_q_bad = p / "eval_q_bad.jsonl"
            eval_q_bad.write_text(
                json.dumps({"id": "q1", "theme": "t1", "threadKey": "tr1", "question": "alpha", "expectedAnswer": "ok"}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(MOD.SplitLeakage):
                MOD.run_workload_a(eval_q_bad, se_dir, rc, re_p, seed=20261203)


if __name__ == "__main__":
    unittest.main(verbosity=2)
