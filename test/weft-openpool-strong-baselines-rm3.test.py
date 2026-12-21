#!/usr/bin/env python3
"""RM3 port test: three-document toy index with hand-computed expansion and ranking."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "openpool_strong_baselines", ROOT / "scripts" / "run-weft-openpool-strong-baselines.py"
)
assert SPEC and SPEC.loader
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


class RM3PortTests(unittest.TestCase):
    def test_three_document_toy_ranking(self):
        # Both "apple" docs tie (0.470) and the third scores 0, so its feedback
        # weight follows the JS `(row.bm25 || 1)` fallback. "dessert" then has
        # the top feedback weight and lifts d2 above the two apple docs.
        docs = ["apple banana", "apple carrot", "carrot dessert"]
        index = MOD.BENCH.OkapiBM25Index(docs, k1=1.5, b=0.75)

        flat_scores = index.score_query("apple")
        ranked = [(int(i), float(flat_scores[i])) for i in MOD.BENCH.top_k_indices(flat_scores, 8)]
        expanded = MOD.rm3_expand_query("apple", index, ranked, docs, fb_docs=8, fb_terms=1)
        self.assertEqual(expanded, "apple dessert")

        expanded_scores = index.score_query(expanded)
        order = [int(i) for i in MOD.BENCH.top_k_indices(expanded_scores, 3)]
        self.assertEqual(order, [2, 0, 1])


if __name__ == "__main__":
    unittest.main()
