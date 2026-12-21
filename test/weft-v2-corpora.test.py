#!/usr/bin/env python3
"""Unit tests for scripts/stage-weft-v2-corpora.py (offline, CPU-only)."""

from __future__ import annotations

import importlib.util
import json
import os
import random
import tempfile
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = ROOT / "scripts" / "stage-weft-v2-corpora.py"
SPEC = importlib.util.spec_from_file_location("stage_weft_v2_corpora", SCRIPT_PATH)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


class WeftV2CorporaTests(unittest.TestCase):
    def test_irc_dag_parsing_and_pair_sampling(self) -> None:
        ascii_a = "\n".join([
            "=== alice joined #ubuntu",
            "[10:00] <alice> apt fails on kernel 5.15",
            "[10:01] <bob> try sudo apt --fix-broken install",
            "[10:02] <carol> anyone know wifi driver for ath9k?",
            "[10:03] <dave> check modprobe ath9k",
        ])
        ann_a = "0 0 -\n1 1 -\n1 2 -\n3 3 -\n3 4 -\n"
        u_a, t_a, st_a = MOD.parse_irc_log("logA", ascii_a, ann_a)
        self.assertEqual(st_a["systemMessagesSkipped"], 1)
        self.assertEqual(st_a["nonSystemUnits"], 4)
        self.assertEqual(st_a["threads"], 2)

        ascii_b = "\n".join([
            "[11:00] <eve> grub rescue prompt after reboot",
            "[11:01] <frank> boot live usb and chroot",
        ])
        ann_b = "0 0 -\n0 1 -\n"
        u_b, t_b, _ = MOD.parse_irc_log("logB", ascii_b, ann_b)

        units = {**u_a, **u_b}
        threads = {**t_a, **t_b}
        rows, info = MOD.sample_irc_pairs(
            units, threads, "train", cap_per_type=10, rng=random.Random(20261203)
        )
        by_type = {r["pairType"]: [] for r in rows}
        for r in rows:
            MOD.validate_load_pairs_row(r, 1, "test.jsonl")
            by_type[r["pairType"]].append(r)

        self.assertGreaterEqual(len(by_type["irc-ring0-same-thread-positive"]), 1)
        self.assertGreaterEqual(len(by_type["irc-ring2-interleaved-window-negative"]), 1)
        self.assertGreaterEqual(len(by_type["irc-ring3-cross-log-negative"]), 1)
        self.assertTrue(all(r["label"] == "positive" for r in by_type["irc-ring0-same-thread-positive"]))
        self.assertTrue(all(r["label"] == "negative" for r in by_type["irc-ring2-interleaved-window-negative"]))
        self.assertEqual(info["sampled"]["irc-ring0-same-thread-positive"], len(by_type["irc-ring0-same-thread-positive"]))

    def test_se_concentric_ring_separation_and_determinism(self) -> None:
        # Four threads across two primary themes:
        # t1 (theme=java, raw={java, selenium}), t2 (theme=java, raw={java})
        # t3 (theme=python, raw={python, selenium}) -> shares raw tag 'selenium' with t1 (Ring 1!)
        # t4 (theme=ruby, raw={ruby}) -> zero shared raw tags with t1,t2,t3 (Ring 3!)
        threads = {
            "t1": {"questionKey": "post-1", "theme": "java"},
            "t2": {"questionKey": "post-2", "theme": "java"},
            "t3": {"questionKey": "post-3", "theme": "python"},
            "t4": {"questionKey": "post-4", "theme": "ruby"},
            "e1": {"questionKey": "post-5", "theme": "java"},
            "e2": {"questionKey": "post-6", "theme": "java"},
            "e3": {"questionKey": "post-7", "theme": "python"},
            "e4": {"questionKey": "post-8", "theme": "ruby"},
        }
        qtags = {
            "post-1": {"java", "selenium"},
            "post-2": {"java"},
            "post-3": {"python", "selenium"},
            "post-4": {"ruby"},
            "post-5": {"java", "selenium"},
            "post-6": {"java"},
            "post-7": {"python", "selenium"},
            "post-8": {"ruby"},
        }
        units = {}
        for tid, info in threads.items():
            for idx in (1, 2):
                uk = f"{tid}-u{idx}"
                units[uk] = {"thread": tid, "theme": info["theme"], "text": f"unit {uk}"}
        units["t1-empty"] = {"thread": "t1", "theme": "java", "text": "   "}
        splits = {
            "trainThreadKeys": ["t1", "t2", "t3", "t4"],
            "evalThreadKeys": ["e1", "e2", "e3", "e4"],
        }

        tr1, ev1, _ = MOD.build_se_ring_pairs_from_data(
            units, threads, splits, qtags, seed=20261203,
            ring0_cap=4, ring1_cap=4, ring2_cap=4, ring3_cap=4, eval_scale=1.0
        )
        tr2, ev2, _ = MOD.build_se_ring_pairs_from_data(
            units, threads, splits, qtags, seed=20261203,
            ring0_cap=4, ring1_cap=4, ring2_cap=4, ring3_cap=4, eval_scale=1.0
        )
        self.assertEqual(tr1, tr2)
        self.assertEqual(ev1, ev2)

        rings = {r["pairType"]: r["provenance"]["ring"] for r in tr1}
        self.assertEqual(rings["se-ring0-same-thread-positive"], 0)
        self.assertEqual(rings["se-ring1-shared-raw-tag-peer-negative"], 1)
        self.assertEqual(rings["se-ring2-same-theme-hard-negative"], 2)
        self.assertEqual(rings["se-ring3-disjoint-theme-negative"], 3)

        # Verify Ring 1 only links selenium-sharing cross-theme threads (java <-> python)
        r1_rows = [r for r in tr1 if r["pairType"] == "se-ring1-shared-raw-tag-peer-negative"]
        self.assertTrue(all(set(r["provenance"]["themes"]) == {"java", "python"} for r in r1_rows))

        # Fail closed on train/eval split overlap
        bad_splits = {"trainThreadKeys": ["t1", "e1"], "evalThreadKeys": ["e1"]}
        with self.assertRaises(MOD.ThreadSplitLeak):
            MOD.build_se_ring_pairs_from_data(units, threads, bad_splits, qtags, seed=1)

    def test_musique_and_swebench_helpers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            raw_m = p / "musique.jsonl"
            out_m = p / "musique_eval.jsonl"
            sample = {
                "id": "2hop__1",
                "question": "Who founded X?",
                "answer": "Alice",
                "answer_aliases": ["A."],
                "question_decomposition": [
                    {"id": 1, "question": "q1", "answer": "a1", "paragraph_support_idx": 0},
                    {"id": 2, "question": "q2", "answer": "Alice", "paragraph_support_idx": 1},
                ],
                "paragraphs": [
                    {"idx": 0, "title": "T0", "paragraph_text": "p0", "is_supporting": True},
                    {"idx": 1, "title": "T1", "paragraph_text": "p1", "is_supporting": True},
                    {"idx": 2, "title": "T2", "paragraph_text": "p2", "is_supporting": False},
                ],
            }
            raw_m.write_text(json.dumps(sample) + "\n", encoding="utf-8")
            stats = MOD.compile_musique_eval(raw_m, out_m)
            self.assertEqual(stats["questions"], 1)
            self.assertEqual(stats["byHops"], {"2": 1})

        patch = "diff --git a/src/app.py b/src/app.py\n--- a/src/app.py\n+++ b/src/app.py\n@@ -1,2 +1,2 @@\n"
        summary = MOD.summarize_patch(patch)
        self.assertIn("a/src/app.py -> b/src/app.py", summary)

    def test_farrin_ring_indices_and_fail_closed_guards(self) -> None:
        idx = MOD.build_farrin_ring_indices()
        secs = idx["surahAlBaqarah"]["sections"]
        covered = []
        for s in secs:
            covered.extend(range(s["startAyah"], s["endAyah"] + 1))
        self.assertEqual(covered, list(range(1, 287)))
        self.assertEqual(len(idx["ayatAlKursi"]["clauses"]), 9)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            with self.assertRaises(MOD.LicenseTextLeak):
                MOD.write_json(p / "bad_receipt.json", {"textA": "secret unit text"})
            with self.assertRaises(MOD.InsufficientDiskSpace):
                MOD.check_disk_space(p, min_free_gb=1e9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
