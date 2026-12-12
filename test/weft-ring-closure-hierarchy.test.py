"""Contract and algorithmic tests for scripts/build-weft-ring-closure-hierarchy.py."""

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

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build-weft-ring-closure-hierarchy.py"
PYTHON = sys.executable


def load_module():
    spec = importlib.util.spec_from_file_location("weft_ring_closure_hierarchy", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def cpu_env():
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    return env


class RingClosureHierarchyTests(unittest.TestCase):
    def test_self_test_cli(self):
        proc = subprocess.run(
            [PYTHON, str(SCRIPT), "--mode", "test"],
            capture_output=True, text=True, env=cpu_env(), check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout.strip())
        self.assertTrue(payload["selfTestPassed"])
        self.assertEqual(payload["ringClosureF1"], 1.0)
        self.assertEqual(payload["strictLatchF1"], 1.0)
        self.assertLess(payload["singleF1"], 1.0)
        self.assertLess(payload["completeF1"], 1.0)

    def test_strict_latch_blocks_low_outlier_and_recovers_chain(self):
        mod = load_module()
        # 6-node block: Thread A (0,1,2) has paraphrase pair (0,2)=0.28 and pivots 0.72;
        # Thread B (3,4,5) has pivots 0.75, but (2,3)=0.68 and (0,3)=0.05 (below tau_latch=0.25).
        # Strict-latch (tau_pivot=0.65, tau_latch=0.25) must keep A & B intact and separate!
        n = 6
        mat = np.full((n, n), 0.05, dtype=np.float32)
        np.fill_diagonal(mat, 0.0)
        mat[0, 1] = mat[1, 0] = 0.72
        mat[1, 2] = mat[2, 1] = 0.74
        mat[0, 2] = mat[2, 0] = 0.28
        mat[3, 4] = mat[4, 3] = 0.75
        mat[4, 5] = mat[5, 4] = 0.76
        mat[3, 5] = mat[5, 3] = 0.30
        mat[2, 3] = mat[3, 2] = 0.68
        truth = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
        lbl = mod.cluster_strict_latch_ring_closure(mat, tau_pivot=0.65, tau_latch=0.25, min_witness=1)
        m = mod.aggregate_metrics([mod.theme_contingency_stats(lbl, truth)], [lbl])
        self.assertEqual(m["pairwiseF1"], 1.0)
        self.assertEqual(m["sizes"]["clusterCount"], 2)

    def test_mknn_triangle_blocks_single_false_bridge(self):
        mod = load_module()
        n = 8
        mat = np.full((n, n), 0.05, dtype=np.float32)
        np.fill_diagonal(mat, 0.0)
        for i in range(4):
            for j in range(i + 1, 4):
                mat[i, j] = mat[j, i] = 0.86
        for i in range(4, 8):
            for j in range(i + 1, 8):
                mat[i, j] = mat[j, i] = 0.87
        mat[1, 5] = mat[5, 1] = 0.90  # single noisy cross-thread bridge
        lbl = mod.cluster_mknn_triangle(mat, tau_pivot=0.80, tau_latch=0.50, k=4, min_witness=2)
        truth = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
        metrics = mod.aggregate_metrics([mod.theme_contingency_stats(lbl, truth)], [lbl])
        self.assertEqual(metrics["pairwiseF1"], 1.0)
        self.assertEqual(metrics["sizes"]["clusterCount"], 2)

    def test_fail_closed_missing_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [PYTHON, str(SCRIPT), "--mode", "run",
                 "--v5-dir", str(Path(tmp) / "missing"),
                 "--out-dir", str(Path(tmp) / "out")],
                capture_output=True, text=True, env=cpu_env(), check=False)
            self.assertEqual(proc.returncode, 2)
            err = json.loads(proc.stderr.strip())
            self.assertEqual(err["error"], "WEFT_RING_CLOSURE_INPUT_MISSING")
            self.assertFalse((Path(tmp) / "out" / "receipt.json").exists())

    def test_fail_closed_split_leakage_and_recall_floor(self):
        mod = load_module()
        unit_keys = ["u0", "u1", "u2", "u3"]
        unit_theme = {k: "alpha" for k in unit_keys}
        threads = {"u0": "th0", "u1": "th0", "u2": "th1", "u3": "th1"}
        # Leak th0 across train (u0) and eval (u1)
        eval_mask = np.array([False, True, True, True], dtype=bool)
        lo = np.array([0, 2], dtype=np.int64)
        hi = np.array([1, 3], dtype=np.int64)
        sc = np.array([0.9, 0.9], dtype=np.float32)
        with self.assertRaises(mod.SplitLeakage):
            mod.build_split_blocks(unit_keys, unit_theme, threads, eval_mask, lo, hi, sc, 0.99)

        # Clean split, but drop same-thread pair (2, 3) -> recall < 0.99
        eval_mask_clean = np.array([False, False, True, True], dtype=bool)
        with self.assertRaises(mod.PrefilterRecallBelowFloor):
            mod.build_split_blocks(
                unit_keys, unit_theme, threads, eval_mask_clean,
                np.array([0], dtype=np.int64), np.array([1], dtype=np.int64),
                np.array([0.9], dtype=np.float32), 0.99)

    def test_synthetic_end_to_end_determinism_and_zero_text_leak(self):
        mod = load_module()
        sentinel_secret = "SECRET_BODY_TOKEN_MUST_NOT_APPEAR_IN_RECEIPT"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v5_dir = root / "v5"
            v5_dir.mkdir()
            for est in mod.V5_ESTATES:
                keys = [f"{est}-u{i}" for i in range(16)]
                units = [{"key": k, "theme": "t0" if i < 8 else "t1",
                          "textPreview": sentinel_secret} for i, k in enumerate(keys)]
                threads = {k: f"th-{i // 4}" for i, k in enumerate(keys)}
                # Build exhaustive within-theme pairs
                a_list, b_list, s_list = [], [], []
                for start in (0, 8):
                    for i in range(start, start + 8):
                        for j in range(i + 1, start + 8):
                            a_list.append(i)
                            b_list.append(j)
                            same_th = (i // 4) == (j // 4)
                            s_list.append(0.92 if same_th else 0.12)
                (v5_dir / f"{est}-units.json").write_text(json.dumps({"units": units}), encoding="utf-8")
                (v5_dir / f"{est}-threads.json").write_text(json.dumps(threads), encoding="utf-8")
                np.savez(v5_dir / f"{est}-pairs.npz",
                         unitKeys=np.array(keys), a=np.array(a_list, dtype=np.int64),
                         b=np.array(b_list, dtype=np.int64), score_unused=np.zeros(len(a_list)),
                         linkScore=np.array(s_list, dtype=np.float32))

            # Build synthetic SE corpus with 6 themes & 4 threads per theme
            se_dir = root / "se"
            se_dir.mkdir()
            se_units = {}
            se_keys = []
            vocab_themes = [
                ("alpha", "selenium webdriver browser click driver automation"),
                ("beta", "selenium grid chrome firefox driver browser"),
                ("gamma", "jmeter load performance latency throughput thread"),
                ("delta", "jmeter plugin spike endurance latency metric"),
                ("eps", "junit assertion mock unit test maven"),
                ("zeta", "testng assertion suite maven unit test"),
            ]
            eval_threads = []
            a_l, b_l, s_l = [], [], []
            idx = 0
            theme_indices = {}
            for th_name, words in vocab_themes:
                theme_indices[th_name] = []
                for t_local in range(4):
                    tid = f"post-{th_name}-{t_local}"
                    if t_local == 3:
                        eval_threads.append(tid)
                    for u_local in range(4):
                        uk = f"{tid}-u{u_local}"
                        se_keys.append(uk)
                        se_units[uk] = {
                            "key": uk, "theme": th_name, "thread": tid,
                            "text": f"{sentinel_secret} {words} incident{t_local}",
                        }
                        theme_indices[th_name].append((idx, t_local))
                        idx += 1
            for th_name, items in theme_indices.items():
                for p1 in range(len(items)):
                    for p2 in range(p1 + 1, len(items)):
                        i1, t1 = items[p1]
                        i2, t2 = items[p2]
                        a_l.append(i1)
                        b_l.append(i2)
                        s_l.append(0.88 if t1 == t2 else 0.15)
            (se_dir / "units.json").write_text(json.dumps(se_units), encoding="utf-8")
            (se_dir / "splits.json").write_text(json.dumps({"evalThreadKeys": eval_threads}), encoding="utf-8")
            se_npz = root / "se_pairs.npz"
            np.savez(se_npz, unitKeys=np.array(se_keys), a=np.array(a_l, dtype=np.int64),
                     b=np.array(b_l, dtype=np.int64), linkScore=np.array(s_l, dtype=np.float32))

            cooc_path = root / "cooc.json"
            cooc_path.write_text(json.dumps({
                "induced": [
                    ["alpha", "beta", 50],
                    ["gamma", "delta", 45],
                    ["eps", "zeta", 40],
                ]
            }), encoding="utf-8")

            out1 = root / "out1"
            out2 = root / "out2"
            for out_dir in (out1, out2):
                proc = subprocess.run(
                    [PYTHON, str(SCRIPT), "--mode", "run",
                     "--v5-dir", str(v5_dir), "--se-corpus", str(se_dir),
                     "--se-scores", str(se_npz), "--se-cooc", str(cooc_path),
                     "--out-dir", str(out_dir)],
                    capture_output=True, text=True, env=cpu_env(), check=False)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertNotIn(sentinel_secret, proc.stdout)

            r1 = (out1 / "receipt.json").read_text(encoding="utf-8")
            r2 = (out2 / "receipt.json").read_text(encoding="utf-8")
            self.assertEqual(r1, r2)
            self.assertNotIn(sentinel_secret, r1)
            for fname in ("se-sqa.json", "v5-hospital-network.json"):
                self.assertNotIn(sentinel_secret, (out1 / fname).read_text(encoding="utf-8"))
            parsed = json.loads(r1)
            self.assertTrue(parsed["zeroTorchImport"])
            self.assertTrue(parsed["zeroUnitTextStored"])
            self.assertEqual(parsed["benchmarks"]["se-sqa"]["tunedSummary"]["ring_closure"]["eval"]["pairwiseF1"], 1.0)
            self.assertEqual(parsed["benchmarks"]["se-sqa"]["tunedSummary"]["strict_latch_ring_closure"]["eval"]["pairwiseF1"], 1.0)


if __name__ == "__main__":
    unittest.main()
