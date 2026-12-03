#!/usr/bin/env python3
"""Unit tests for scripts/run-weft-ring-lora-stats.py (CPU-only, synthetic)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "run-weft-ring-lora-stats.py"
BENCH_SCRIPT = ROOT / "scripts" / "run-weft-se-benchmark.py"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


stats_mod = load_module(SCRIPT, "weft_ring_lora_stats")
bench_mod = load_module(BENCH_SCRIPT, "weft_se_bench")


def make_synthetic_fixture(base_dir: Path, include_pending: bool = True, mismatch_f1: bool = False):
    eval_path = base_dir / "eval-questions.jsonl"
    threads_path = base_dir / "threads.json"
    bench_dir = base_dir / "bench"
    bench_dir.mkdir(parents=True, exist_ok=True)

    sentinel_q = "SENSITIVE_RAW_QUESTION_TEXT_DO_NOT_LEAK"
    sentinel_a = "SENSITIVE_RAW_ANSWER_TEXT_DO_NOT_LEAK"
    sentinel_p = "SENSITIVE_RAW_PREDICTION_TEXT_DO_NOT_LEAK"

    threads = {}
    eval_rows = []
    # Create 24 synthetic questions spanning n<=2 (8), n=3..4 (8), n>=5 (8)
    # and different question types.
    prefixes = [
        "How to configure selenium grid",
        "What is page object pattern",
        "Is junit parallel execution safe",
        "Unable to connect webdriver session error",
        "Selenium docker compose setup",
    ]
    for idx in range(24):
        qid = f"q-{idx:03d}"
        tkey = f"t-{idx:03d}"
        unit_count = 2 if idx < 8 else (3 if idx < 16 else 6)
        ans_count = 1 if idx % 2 == 0 else 2
        theme = "theme-alpha" if idx < 20 else "theme-beta"
        threads[tkey] = {
            "answerCount": ans_count,
            "eval": True,
            "questionKey": tkey,
            "theme": theme,
            "unitKeys": [f"u-{idx}-{k}" for k in range(unit_count)],
        }
        q_text = f"{prefixes[idx % len(prefixes)]} {sentinel_q}\n\nbody"
        eval_rows.append({
            "id": qid,
            "threadKey": tkey,
            "theme": theme,
            "question": q_text,
            "expectedAnswer": f"alpha beta gamma delta {sentinel_a}",
        })

    eval_path.write_text(
        "\n".join(json.dumps(r) for r in eval_rows) + "\n",
        encoding="utf-8",
    )
    threads_path.write_text(json.dumps(threads), encoding="utf-8")

    # Populate qwen15-weft (high accuracy), qwen15-random (low accuracy), qwen15-ring-center (highest on n>=5)
    arms_data = {
        "qwen15-random": lambda idx: f"alpha {sentinel_p}",
        "qwen15-weft": lambda idx: f"alpha beta gamma {sentinel_p}",
        "qwen15-ring-center": lambda idx: (
            f"alpha beta gamma delta {sentinel_a}"
            if idx >= 16
            else f"alpha beta gamma {sentinel_p}"
        ),
    }

    for dirname, pred_fn in arms_data.items():
        arm_dir = bench_dir / dirname
        arm_dir.mkdir(parents=True, exist_ok=True)
        model, arm = dirname.split("-", 1)
        pred_rows = []
        f1s = []
        for idx, q in enumerate(eval_rows):
            pred = pred_fn(idx)
            f1s.append(stats_mod.token_f1(pred, q["expectedAnswer"]))
            pred_rows.append({
                "id": q["id"],
                "question": q["question"],
                "expectedAnswer": q["expectedAnswer"],
                "prediction": pred,
            })
        (arm_dir / "predictions.jsonl").write_text(
            "\n".join(json.dumps(r) for r in pred_rows) + "\n",
            encoding="utf-8",
        )
        mean_f1 = round(sum(f1s) / len(f1s), 6)
        if mismatch_f1 and dirname == "qwen15-weft":
            mean_f1 = round(mean_f1 + 0.05, 6)
        (arm_dir / "benchmark-receipt.json").write_text(
            json.dumps({
                "kind": "weft-se-benchmark-eval-v1",
                "model": {"key": model},
                "arm": arm,
                "questionCount": len(eval_rows),
                "meanTokenF1": mean_f1,
            }),
            encoding="utf-8",
        )

    if include_pending:
        pending_dir = bench_dir / "lfm3-theme-control" / "adapter"
        pending_dir.mkdir(parents=True, exist_ok=True)
        superseded_dir = bench_dir / "lfm3-base-weft-superseded"
        superseded_dir.mkdir(parents=True, exist_ok=True)

    return eval_path, threads_path, bench_dir, (sentinel_q, sentinel_a, sentinel_p)


class TestWeftRingLoraStats(unittest.TestCase):
    def test_token_f1_parity_with_se_benchmark(self):
        cases = [
            ("", ""),
            ("Hello, world!", "hello world"),
            ("Use Selenium Grid 4.0.", "selenium grid"),
            ("completely disjoint text", "alpha beta"),
        ]
        for pred, ref in cases:
            self.assertAlmostEqual(
                stats_mod.token_f1(pred, ref),
                bench_mod.token_f1(pred, ref),
                places=12,
            )
            self.assertEqual(
                stats_mod.exact_match(pred, ref),
                bench_mod.exact_match(pred, ref),
            )

    def test_holm_bonferroni_exact_step_down(self):
        recs = [
            {"id": "a", "p": 0.04},
            {"id": "b", "p": 0.002},
            {"id": "c", "p": 0.03},
            {"id": "d", "p": 0.50},
        ]
        stats_mod.apply_holm_bonferroni(recs, "p", "padj")
        # Sorted: b (0.002*4=0.008), c (0.03*3=0.09), a (max(0.09, 0.04*2)=0.09), d (0.5*1=0.5)
        by_id = {r["id"]: r["padj"] for r in recs}
        self.assertAlmostEqual(by_id["b"], 0.008, places=8)
        self.assertAlmostEqual(by_id["c"], 0.09, places=8)
        self.assertAlmostEqual(by_id["a"], 0.09, places=8)
        self.assertAlmostEqual(by_id["d"], 0.5, places=8)

    def test_end_to_end_determinism_auto_detect_and_zero_raw_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            eval_p, threads_p, bench_d, sentinels = make_synthetic_fixture(tmp_path)
            out1 = tmp_path / "out1" / "receipt.json"
            out2 = tmp_path / "out2" / "receipt.json"

            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = "-1"
            env["OMP_NUM_THREADS"] = "2"

            for out_p in (out1, out2):
                proc = subprocess.run(
                    [
                        sys.executable, str(SCRIPT),
                        "--bench-dir", str(bench_d),
                        "--eval-questions", str(eval_p),
                        "--threads-json", str(threads_p),
                        "--out", str(out_p),
                        "--resamples", "500",
                        "--seed", "20261203",
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                for s in sentinels:
                    self.assertNotIn(s, proc.stdout)

            r1_text = out1.read_text(encoding="utf-8")
            r2_text = out2.read_text(encoding="utf-8")
            for s in sentinels:
                self.assertNotIn(s, r1_text)

            r1 = json.loads(r1_text)
            r2 = json.loads(r2_text)
            self.assertEqual(r1["discoveredArms"], r2["discoveredArms"])
            self.assertEqual(r1["withinModelComparisons"], r2["withinModelComparisons"])
            self.assertEqual(r1["stratifiedBreakdowns"], r2["stratifiedBreakdowns"])

            self.assertEqual(len(r1["discoveredArms"]), 3)
            self.assertEqual(r1["pendingOrIncompleteArms"][0]["dirName"], "lfm3-theme-control")
            self.assertEqual(r1["ignoredDirectories"][0]["dirName"], "lfm3-base-weft-superseded")

            by_contrast = {c["contrastName"]: c for c in r1["withinModelComparisons"]}
            rc_vs_weft = by_contrast["qwen15: ring-center - weft"]
            self.assertGreater(rc_vs_weft["meanDelta"], 0.0)
            self.assertLessEqual(rc_vs_weft["permTwoSidedPValue"], rc_vs_weft["pHolmAllWithinModel"])

            # Verify stratified threadUnitCountBucket confirms ring-center > weft strictly on n>=5
            unit_dim = r1["stratifiedBreakdowns"]["threadUnitCountBucket"]
            self.assertEqual(sum(unit_dim["strataSummary"].values()), 24)
            by_stratum_contrast = {
                (c["stratum"], c["contrastName"]): c
                for c in unit_dim["withinModelComparisons"]
            }
            self.assertAlmostEqual(
                by_stratum_contrast[("n_le_2", "qwen15: ring-center - weft")]["meanDelta"],
                0.0,
                places=6,
            )
            self.assertGreater(
                by_stratum_contrast[("n_ge_5", "qwen15: ring-center - weft")]["meanDelta"],
                0.0,
            )

    def test_fail_closed_on_receipt_mismatch_and_no_output_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            eval_p, threads_p, bench_d, _ = make_synthetic_fixture(
                tmp_path, include_pending=False, mismatch_f1=True
            )
            out_p = tmp_path / "should-not-exist" / "receipt.json"
            proc = subprocess.run(
                [
                    sys.executable, str(SCRIPT),
                    "--bench-dir", str(bench_d),
                    "--eval-questions", str(eval_p),
                    "--threads-json", str(threads_p),
                    "--out", str(out_p),
                    "--resamples", "200",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertFalse(out_p.exists())
            err = json.loads(proc.stderr.strip().splitlines()[-1])
            self.assertEqual(err["error"], "WEFT_LORA_STATS_RECEIPT_MISMATCH")


if __name__ == "__main__":
    unittest.main()
