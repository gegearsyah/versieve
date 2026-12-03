#!/usr/bin/env python3
"""Unit tests for scripts/draw-weft-v2-figures.py (offline, CPU-only)."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = "2"

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = ROOT / "scripts" / "draw-weft-v2-figures.py"
SPEC = importlib.util.spec_from_file_location("draw_weft_v2_figures", SCRIPT_PATH)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


class WeftV2FiguresTests(unittest.TestCase):
    def test_generates_all_four_pdfs_with_truetype_fonts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_figs = Path(td) / "figs"
            summary = MOD.generate_all(ROOT / "results", out_figs)
            self.assertEqual(len(summary), 4)
            for fname, info in summary.items():
                p = Path(info["path"])
                self.assertTrue(p.is_file(), f"missing {fname}")
                self.assertGreater(info["bytes"], 5000, f"PDF too small: {fname}")
                raw = p.read_bytes()
                self.assertTrue(raw.startswith(b"%PDF-"), f"invalid PDF header: {fname}")
                self.assertNotIn(b"/Subtype /Type3", raw, f"Type3 font found in {fname}")

    def test_optional_overlay_and_fail_closed_missing_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            with self.assertRaises(MOD.ReceiptMissing):
                MOD.generate_all(tmp, tmp / "figs")

            # Copy minimal required receipts + add optional weft_v2 overlay
            res = tmp / "results"
            for sub in (
                "weft-v2-saturation-diagnosis",
                "weft-v2-zeroshot-matrix",
                "weft-v2-quran-symmetry-probe",
                "weft-se-ring-assembly-sqa",
                "weft-v2-prefix-cache-bench",
            ):
                (res / sub).mkdir(parents=True)
                shutil.copyfile(ROOT / "results" / sub / "receipt.json", res / sub / "receipt.json")

            # Add optional Weft v2 generalist overlay in zeroshot matrix
            zs_path = res / "weft-v2-zeroshot-matrix" / "receipt.json"
            zs = json.loads(zs_path.read_text(encoding="utf-8"))
            for dk in ("estates_heldout", "se_eval", "ubuntu_irc", "swebench_lite_test"):
                zs["matrix"][dk]["weft_v2"] = {"overall": {"prAuc": 0.90, "rocAuc": 0.95}}
            zs_path.write_text(json.dumps(zs), encoding="utf-8")

            summary = MOD.generate_all(res, tmp / "figs")
            self.assertEqual(len(summary), 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
