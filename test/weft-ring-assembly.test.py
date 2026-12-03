#!/usr/bin/env python3
"""Contract and unit tests for scripts/build-weft-ring-assembly.py (Step 4).

Runs purely on CPU using synthetic temporary corpora; never touches committed
corpora or GPU devices.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "build-weft-ring-assembly.py"


def load_module():
    spec = importlib.util.spec_from_file_location("build_weft_ring_assembly", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def write_npz(path: Path, unit_keys: list[str], pairs: list[tuple[int, int, float]]) -> None:
    a = np.array([p[0] for p in pairs], dtype=np.int32)
    b = np.array([p[1] for p in pairs], dtype=np.int32)
    s = np.array([p[2] for p in pairs], dtype=np.float32)
    np.savez(path, unitKeys=np.array(unit_keys), a=a, b=b, linkScore=s)


def make_synthetic_world(base: Path, unit_specs: list[dict], pairs: list[tuple[int, int, float]]):
    corpus_dir = base / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    units = {}
    threads = {}
    train_threads = set()
    eval_threads = set()

    for u in unit_specs:
        units[u["key"]] = {
            "key": u["key"],
            "type": u.get("type", "question"),
            "text": u.get("text", f"body token_{u['key']}"),
            "userId": u.get("userId", 100),
            "createdAt": u.get("createdAt", "2020-01-01T00:00:00Z"),
            "parentKey": None,
            "thread": u["thread"],
            "theme": u["theme"],
            "score": 0,
        }
        th = u["thread"]
        if th not in threads:
            threads[th] = {
                "theme": u["theme"],
                "questionKey": th,
                "unitKeys": [],
                "answerCount": 0,
                "eval": u["side"] == "eval",
            }
        threads[th]["unitKeys"].append(u["key"])
        if u["side"] == "eval":
            eval_threads.add(th)
        else:
            train_threads.add(th)

    splits = {
        "evalThreadKeys": sorted(eval_threads),
        "trainThreadKeys": sorted(train_threads),
        "exemptUserIds": [],
        "achievedEvalUnitShare": 0.2,
    }
    for fname, obj in (
        ("units.json", units),
        ("threads.json", threads),
        ("splits.json", splits),
        ("receipt.json", {"kind": "synthetic-test-corpus", "seed": 20261203}),
    ):
        (corpus_dir / fname).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")

    npz_path = base / "pairs.npz"
    write_npz(npz_path, [u["key"] for u in unit_specs], pairs)
    return corpus_dir, npz_path


class TestBuildWeftRingAssembly(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_scale1_center_and_edge_concentric_ordering(self):
        # 5-unit clique: uX is central pivot (highest sum of scores),
        # (u1, u1p) are inner shell (score 0.96/0.95 to X, disjoint users & words),
        # (u2, u2p) are outer shell (score 0.91/0.90 to X, disjoint users & words).
        specs = [
            {"key": "uX", "theme": "t1", "thread": "th1", "side": "train", "userId": 1, "type": "question", "text": "core pivot alpha"},
            {"key": "u1", "theme": "t1", "thread": "th1", "side": "train", "userId": 2, "type": "answer", "text": "inner left beta"},
            {"key": "u1p", "theme": "t1", "thread": "th1", "side": "train", "userId": 3, "type": "comment", "text": "inner right gamma"},
            {"key": "u2", "theme": "t1", "thread": "th1", "side": "train", "userId": 4, "type": "answer", "text": "outer left delta"},
            {"key": "u2p", "theme": "t1", "thread": "th1", "side": "train", "userId": 5, "type": "comment", "text": "outer right epsilon"},
        ]
        # Make uX strictly highest sum_s and clear affinity ordering to X (>0.9 in float32)
        pairs = [
            (0, 1, 0.98), (0, 2, 0.97), (0, 3, 0.92), (0, 4, 0.91),
            (1, 2, 0.92), (1, 3, 0.92), (1, 4, 0.92),
            (2, 3, 0.92), (2, 4, 0.92), (3, 4, 0.92),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            corpus_dir, npz_path = make_synthetic_world(base, specs, pairs)
            out_corpora = base / "corpora"
            out_receipt = base / "receipt.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--corpus-dir", str(corpus_dir),
                    "--pairs-npz", str(npz_path),
                    "--baseline-dir", "",
                    "--out-corpora", str(out_corpora),
                    "--out-receipt", str(out_receipt),
                    "--threshold", "0.9",
                    "--chunk-tokens", "1024",
                    "--erasure-samples", "2",
                ],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            center_docs = [
                json.loads(line)
                for line in (out_corpora / "weft-ring-center-documents.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            edge_docs = [
                json.loads(line)
                for line in (out_corpora / "weft-ring-edge-documents.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(center_docs), 1)
            self.assertEqual(len(edge_docs), 1)

            c_pieces = self.mod.parse_pieces(center_docs[0]["text"])
            e_pieces = self.mod.parse_pieces(edge_docs[0]["text"])
            c_bodies = [p.splitlines()[1] for p in c_pieces]
            e_bodies = [p.splitlines()[1] for p in e_pieces]

            # Center: [u2, u1, uX, u1p, u2p] -> A - B - X - B' - A'
            self.assertEqual(
                c_bodies,
                ["outer left delta", "inner left beta", "core pivot alpha", "inner right gamma", "outer right epsilon"],
            )
            # Edge: [uX, u1, u2, u2p, u1p] -> X - B - A - A' - B'
            self.assertEqual(
                e_bodies,
                ["core pivot alpha", "inner left beta", "outer left delta", "outer right epsilon", "inner right gamma"],
            )

    def test_scale2_nested_rings_and_erasure_proof_and_determinism(self):
        # 1 multi-unit component (n=5), 1 pair (n=2), 2 singletons (n=1), plus 1 eval thread (must be excluded)
        specs = [
            # n=5 component in th1
            {"key": "c0", "theme": "t1", "thread": "th1", "side": "train", "userId": 10, "type": "question", "text": "p0"},
            {"key": "c1", "theme": "t1", "thread": "th1", "side": "train", "userId": 11, "type": "answer", "text": "p1"},
            {"key": "c2", "theme": "t1", "thread": "th1", "side": "train", "userId": 12, "type": "comment", "text": "p2"},
            {"key": "c3", "theme": "t1", "thread": "th1", "side": "train", "userId": 13, "type": "answer", "text": "p3"},
            {"key": "c4", "theme": "t1", "thread": "th1", "side": "train", "userId": 14, "type": "comment", "text": "p4"},
            # n=2 component in th2
            {"key": "p0", "theme": "t1", "thread": "th2", "side": "train", "userId": 20, "type": "question", "text": "pairA"},
            {"key": "p1", "theme": "t1", "thread": "th2", "side": "train", "userId": 21, "type": "answer", "text": "pairB"},
            # two n=1 singletons in th3, th4
            {"key": "s0", "theme": "t1", "thread": "th3", "side": "train", "userId": 30, "type": "question", "text": "singleA"},
            {"key": "s1", "theme": "t1", "thread": "th4", "side": "train", "userId": 31, "type": "question", "text": "singleB"},
            # separate theme t2 singleton to ensure unaffected doc hashes exist during erasure
            {"key": "o0", "theme": "t2", "thread": "th5", "side": "train", "userId": 40, "type": "question", "text": "otherTheme"},
            # eval unit that must never leak
            {"key": "ev0", "theme": "t1", "thread": "thEval", "side": "eval", "userId": 99, "type": "question", "text": "SECRET_EVAL"},
        ]
        # Clique scores for th1 (idx 0..4) and th2 (idx 5..6) (>0.9 in float32)
        pairs = []
        for i in range(5):
            for j in range(i + 1, 5):
                pairs.append((i, j, 0.98 if i == 0 else 0.92))
        pairs.append((5, 6, 0.95))
        # High cross-theme / eval score that must be ignored
        pairs.append((0, 10, 0.99))

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            corpus_dir, npz_path = make_synthetic_world(base, specs, pairs)
            out1 = base / "out1"
            rec1 = base / "rec1.json"
            out2 = base / "out2"
            rec2 = base / "rec2.json"

            for out_c, out_r in ((out1, rec1), (out2, rec2)):
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(SCRIPT),
                        "--corpus-dir", str(corpus_dir),
                        "--pairs-npz", str(npz_path),
                        "--baseline-dir", "",
                        "--out-corpora", str(out_c),
                        "--out-receipt", str(out_r),
                        "--threshold", "0.9",
                        "--chunk-tokens", "1024",
                        "--erasure-samples", "4",
                    ],
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)

            r1 = json.loads(rec1.read_text(encoding="utf-8"))
            r2 = json.loads(rec2.read_text(encoding="utf-8"))
            self.assertEqual(r1["outputs"], r2["outputs"])
            self.assertTrue(all(r1["gates"].values()))
            self.assertTrue(r1["erasureProof"]["zeroLlmTokens"])
            self.assertGreater(r1["erasureProof"]["totalTrials"], 0)
            for trial in r1["erasureProof"]["trials"]:
                self.assertTrue(trial["unchangedBytesVerified"])
                self.assertTrue(trial["erasedMultisetExact"])
                self.assertEqual(trial["llmTokensUsed"], 0)

            # Check Scale 2 nesting in t1 packed doc: singletons sit at outer edges in center arm
            c_docs = [
                json.loads(line)
                for line in (out1 / "weft-ring-center-documents.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            t1_doc = next(d for d in c_docs if "otherTheme" not in d["text"])
            self.assertNotIn("SECRET_EVAL", t1_doc["text"])
            t1_bodies = [p.splitlines()[1] for p in self.mod.parse_pieces(t1_doc["text"])]
            # Outer edges must be singletons (singleA / singleB) and inner pivot block contains c0..c4
            self.assertIn(t1_bodies[0], {"singleA", "singleB"})
            self.assertIn(t1_bodies[-1], {"singleA", "singleB"})
            self.assertNotEqual(t1_bodies[0], t1_bodies[-1])
            # The n=5 macro-pivot c0 is inside the middle region
            self.assertIn("p0", t1_bodies[2:7])

    def test_oversized_component_partial_erasure_has_no_duplicate_slices(self):
        # 5-unit oversized component split across multiple docs under small budget=12,
        # plus 1 unaffected doc in theme t2; erasing 1 unit must touch only the oversized
        # component's slices without duplicating untouched sibling slices.
        specs = [
            {"key": "c0", "theme": "t1", "thread": "th1", "side": "train", "userId": 10, "text": "x" * 28},
            {"key": "c1", "theme": "t1", "thread": "th1", "side": "train", "userId": 11, "text": "y" * 28},
            {"key": "c2", "theme": "t1", "thread": "th1", "side": "train", "userId": 12, "text": "z" * 28},
            {"key": "c3", "theme": "t1", "thread": "th1", "side": "train", "userId": 13, "text": "w" * 28},
            {"key": "c4", "theme": "t1", "thread": "th1", "side": "train", "userId": 14, "text": "v" * 28},
            {"key": "o0", "theme": "t2", "thread": "th2", "side": "train", "userId": 20, "text": "unaffected"},
        ]
        pairs = [(i, j, 0.95) for i in range(5) for j in range(i + 1, 5)]
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            corpus_dir, npz_path = make_synthetic_world(base, specs, pairs)
            out_c = base / "c"
            out_r = base / "r.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--corpus-dir", str(corpus_dir),
                    "--pairs-npz", str(npz_path),
                    "--baseline-dir", "",
                    "--out-corpora", str(out_c),
                    "--out-receipt", str(out_r),
                    "--threshold", "0.9",
                    "--chunk-tokens", "12",
                    "--erasure-samples", "2",
                ],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            rec = json.loads(out_r.read_text(encoding="utf-8"))
            self.assertTrue(rec["gates"]["erasedMultisetExact"])
            self.assertTrue(rec["gates"]["unchangedBytesVerified"])
            self.assertGreater(rec["nestedPackingStats"]["oversizedSplitDocs"], 1)

    def test_fail_closed_errors_exit_2_without_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # 1. Missing corpus dir
            out_r = base / "no_receipt.json"
            proc1 = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--corpus-dir", str(base / "missing"),
                    "--pairs-npz", str(base / "missing.npz"),
                    "--baseline-dir", "",
                    "--out-corpora", str(base / "c1"),
                    "--out-receipt", str(out_r),
                ],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc1.returncode, 2)
            self.assertEqual(json.loads(proc1.stderr)["error"], "WEFT_RING_ASSEMBLY_CORPUS_NOT_FOUND")
            self.assertFalse(out_r.exists())

            # 2. Split overlap
            specs = [{"key": "u1", "theme": "t1", "thread": "th1", "side": "train"}]
            corpus_dir, npz_path = make_synthetic_world(base / "ov", specs, [])
            splits_p = corpus_dir / "splits.json"
            splits = json.loads(splits_p.read_text(encoding="utf-8"))
            splits["evalThreadKeys"] = ["th1"]
            splits_p.write_text(json.dumps(splits), encoding="utf-8")
            proc2 = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--corpus-dir", str(corpus_dir),
                    "--pairs-npz", str(npz_path),
                    "--baseline-dir", "",
                    "--out-corpora", str(base / "c2"),
                    "--out-receipt", str(out_r),
                ],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc2.returncode, 2)
            self.assertEqual(json.loads(proc2.stderr)["error"], "WEFT_RING_ASSEMBLY_SPLIT_OVERLAP")
            self.assertFalse(out_r.exists())

            # 3. Baseline multiset mismatch fails closed
            specs_ok = [
                {"key": "u1", "theme": "t1", "thread": "th1", "side": "train", "text": "alpha"},
                {"key": "u2", "theme": "t1", "thread": "th1", "side": "train", "text": "beta"},
            ]
            cd_ok, npz_ok = make_synthetic_world(base / "bm", specs_ok, [(0, 1, 0.95)])
            bad_base = base / "bad_baseline"
            bad_base.mkdir(parents=True, exist_ok=True)
            (bad_base / "weft-documents.jsonl").write_text(
                json.dumps({"id": "b0", "text": "## t1 / question\nwrong_body\n\n"}) + "\n",
                encoding="utf-8",
            )
            proc3 = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--corpus-dir", str(cd_ok),
                    "--pairs-npz", str(npz_ok),
                    "--baseline-dir", str(bad_base),
                    "--out-corpora", str(base / "c3"),
                    "--out-receipt", str(out_r),
                ],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc3.returncode, 2)
            self.assertEqual(json.loads(proc3.stderr)["error"], "WEFT_RING_ASSEMBLY_UNIT_MULTISET_MISMATCH")
            self.assertFalse(out_r.exists())


if __name__ == "__main__":
    unittest.main()
