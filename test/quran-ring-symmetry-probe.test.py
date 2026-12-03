#!/usr/bin/env python3
"""Unit tests for scripts/run-quran-ring-symmetry-probe.py."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location(
    "quran_ring_symmetry_probe",
    ROOT / "scripts" / "run-quran-ring-symmetry-probe.py",
)
MOD = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MOD)


class QuranRingSymmetryProbeTests(unittest.TestCase):
    def test_exact_105_matchings_enumerated(self):
        matchings = MOD.all_perfect_matchings([0, 1, 2, 3, 5, 6, 7, 8])
        self.assertEqual(len(matchings), 105)
        for m in matchings:
            self.assertEqual(len(m), 4)
            flat = sorted([x for pair in m for x in pair])
            self.assertEqual(flat, [0, 1, 2, 3, 5, 6, 7, 8])

    def test_zero_text_leak_guard_blocks_arabic_and_forbidden_keys(self):
        with self.assertRaises(MOD.ProbeError):
            MOD.verify_zero_text_leak({"arabic": "test"})
        with self.assertRaises(MOD.ProbeError):
            MOD.verify_zero_text_leak({"note": "\u0627\u0644\u0644\u0647"})
        MOD.verify_zero_text_leak({"score": 0.75, "nested": [1, 2, "clean_ascii"]})

    def test_missing_input_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(MOD.ProbeError) as ctx:
                MOD.run_probe(Path(tmp), Path(tmp) / "out.json")
            self.assertEqual(ctx.exception.code, "MISSING_INPUT")


if __name__ == "__main__":
    unittest.main()
