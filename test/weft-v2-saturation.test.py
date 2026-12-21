#!/usr/bin/env python3
"""Unit tests for scripts/diagnose-weft-v2-saturation.py (CPU-only, synthetic fixtures)."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "diagnose-weft-v2-saturation.py"

SPEC = importlib.util.spec_from_file_location("diagnose_weft_v2_saturation", SCRIPT_PATH)
assert SPEC and SPEC.loader
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


def _doc_key(doc_id: str, text: str) -> str:
    return f"{doc_id}#{hashlib.sha256(text.encode('utf-8')).hexdigest()[:12]}"


def _build_fixture(base: Path) -> dict[str, Path]:
    v5_hier = base / "v5-hier"
    v5_pairs = base / "v5-pairs"
    se_corpus = base / "se-corpus"
    se_scores = base / "se-scores"
    for d in (v5_hier, v5_pairs, se_corpus, se_scores):
        d.mkdir(parents=True, exist_ok=True)

    profiles = ("hospital-network", "municipal-office", "regional-logistics")
    train_rows: list[str] = []
    eval_rows: list[str] = []

    for p_idx, prof in enumerate(profiles):
        # 4 units in same theme "theme-alpha": u0,u1 in thread th-1; u2,u3 in thread th-2
        texts = [
            f"SECRET_SYNTH_UNIT_{prof}_0",
            f"SECRET_SYNTH_UNIT_{prof}_1",
            f"SECRET_SYNTH_UNIT_{prof}_2",
            f"SECRET_SYNTH_UNIT_{prof}_3",
        ]
        doc_ids = [f"{prof}-d{i}" for i in range(4)]
        keys = [_doc_key(d, t) for d, t in zip(doc_ids, texts)]

        units_payload = {
            "profile": prof,
            "modelSha256": "deadbeef" * 8,
            "units": [{"key": k, "theme": "theme-alpha", "textPreview": t[:10]} for k, t in zip(keys, texts)],
        }
        threads_payload = {keys[0]: "th-1", keys[1]: "th-1", keys[2]: "th-2", keys[3]: "th-2"}
        (v5_hier / f"{prof}-units.json").write_text(json.dumps(units_payload), encoding="utf-8")
        (v5_hier / f"{prof}-threads.json").write_text(json.dumps(threads_payload), encoding="utf-8")

        # 6 exhaustive unordered pairs among 4 units:
        # (0,1)=pos 1.0, (2,3)=pos 0.96, (0,2)=curated neg 0.20,
        # (0,3)=unseen neg 1.0, (1,2)=unseen neg 0.995, (1,3)=unseen neg 0.50
        a = np.array([0, 2, 0, 0, 1, 1], dtype=np.int32)
        b = np.array([1, 3, 2, 3, 2, 3], dtype=np.int32)
        s = np.array([1.0, 0.96, 0.20, 1.0, 0.995, 0.50], dtype=np.float32)
        np.savez(v5_hier / f"{prof}-pairs.npz", unitKeys=np.array(keys), a=a, b=b, linkScore=s)

        if p_idx == 0:
            eval_rows.append(
                json.dumps(
                    {
                        "id": f"e-{prof}-neg",
                        "policy": "test",
                        "pairType": "private-unit-cross-negative",
                        "label": "negative",
                        "textA": texts[0],
                        "textB": texts[2],
                        "provenance": {"docIds": [doc_ids[0], doc_ids[2]], "themes": ["theme-alpha", "theme-alpha"]},
                    }
                )
            )
        train_rows.append(
            json.dumps(
                {
                    "id": f"t-{prof}-neg",
                    "policy": "test",
                    "pairType": "source-disjoint-near-topic-negative",
                    "label": "negative",
                    "textA": texts[0],
                    "textB": texts[2],
                    "provenance": {"docIds": [doc_ids[0], doc_ids[2]], "themes": ["theme-alpha", "theme-alpha"]},
                }
            )
        )
        train_rows.append(
            json.dumps(
                {
                    "id": f"t-{prof}-pos",
                    "policy": "test",
                    "pairType": "identity-disjoint-same-theme-positive",
                    "label": "positive",
                    "textA": texts[0],
                    "textB": texts[1],
                    "provenance": {"docIds": [doc_ids[0], doc_ids[1]], "themes": ["theme-alpha", "theme-alpha"]},
                }
            )
        )

    with gzip.open(v5_pairs / "train.jsonl.gz", "wt", encoding="utf-8") as fh:
        fh.write("\n".join(train_rows) + "\n")
    (v5_pairs / "eval.jsonl").write_text("\n".join(eval_rows) + "\n", encoding="utf-8")

    gate34_path = base / "gate34.json"
    gate34_path.write_text(
        json.dumps({"gate3": {"perTypeBoundaryComposition": {"source-disjoint-near-topic-negative": {"pairs": 1}}}}),
        encoding="utf-8",
    )

    # SE synthetic fixture: 4 units across 2 threads (1 train, 1 eval)
    se_keys = ["q-1", "a-1", "c-1", "c-2"]
    se_units = {
        "q-1": {"key": "q-1", "thread": "th-tr", "type": "question", "theme": "t1", "text": "SE_SECRET_Q1"},
        "a-1": {"key": "a-1", "thread": "th-tr", "type": "answer", "theme": "t1", "text": "SE_SECRET_A1"},
        "c-1": {"key": "c-1", "thread": "th-ev", "type": "comment", "theme": "t1", "text": "SE_SECRET_C1"},
        "c-2": {"key": "c-2", "thread": "th-ev", "type": "comment", "theme": "t1", "text": "SE_SECRET_C2"},
    }
    se_threads = {
        "th-tr": {"eval": False, "theme": "t1", "unitKeys": ["q-1", "a-1"]},
        "th-ev": {"eval": True, "theme": "t1", "unitKeys": ["c-1", "c-2"]},
    }
    se_splits = {"trainThreadKeys": ["th-tr"], "evalThreadKeys": ["th-ev"]}
    (se_corpus / "units.json").write_text(json.dumps(se_units), encoding="utf-8")
    (se_corpus / "threads.json").write_text(json.dumps(se_threads), encoding="utf-8")
    (se_corpus / "splits.json").write_text(json.dumps(se_splits), encoding="utf-8")
    (se_scores / "pairs-receipt.json").write_text(
        json.dumps({"modelSha256": "se2hash", "scorerMode": "test"}), encoding="utf-8"
    )
    se_a = np.array([0, 2, 0, 1], dtype=np.int32)
    se_b = np.array([1, 3, 2, 3], dtype=np.int32)
    # (0,1) train pos q-a: 0.99; (2,3) eval pos c-c: 1.0; (0,2) cross q-c neg: 0.97; (1,3) cross a-c neg: 0.50
    se_s = np.array([0.99, 1.0, 0.97, 0.50], dtype=np.float32)
    np.savez(se_scores / "pairs.npz", unitKeys=np.array(se_keys), a=se_a, b=se_b, linkScore=se_s)

    return {
        "v5_hier": v5_hier,
        "v5_pairs": v5_pairs,
        "gate34": gate34_path,
        "se_corpus": se_corpus,
        "se_scores": se_scores,
        "out": base / "out" / "receipt.json",
    }


class TestSaturationDiagnostics(unittest.TestCase):
    def test_plan_mode_and_full_run_determinism_and_no_text_leak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = _build_fixture(Path(tmp))
            base_cmd = [
                sys.executable,
                str(SCRIPT_PATH),
                "--v5-hier-dir",
                str(paths["v5_hier"]),
                "--v5-pairs-dir",
                str(paths["v5_pairs"]),
                "--v5-gate34-path",
                str(paths["gate34"]),
                "--se-corpus-dir",
                str(paths["se_corpus"]),
                "--se-scores-dir",
                str(paths["se_scores"]),
                "--out",
                str(paths["out"]),
            ]

            plan_proc = subprocess.run([*base_cmd, "--mode", "plan"], capture_output=True, text=True, check=False)
            self.assertEqual(plan_proc.returncode, 0, plan_proc.stderr)
            plan_json = json.loads(plan_proc.stdout)
            self.assertEqual(plan_json["mode"], "plan")
            self.assertFalse(paths["out"].exists())

            run1 = subprocess.run([*base_cmd, "--mode", "run"], capture_output=True, text=True, check=False)
            self.assertEqual(run1.returncode, 0, run1.stderr)
            self.assertTrue(paths["out"].is_file())
            raw1 = paths["out"].read_text(encoding="utf-8")
            rec1 = json.loads(raw1)

            # Check zero synthetic unit prose leak
            self.assertNotIn("SECRET_SYNTH_UNIT", raw1)
            self.assertNotIn("SE_SECRET_", raw1)

            # Verify exact v5 combined counts (3 profiles * 6 pairs = 18 pairs: 6 pos, 12 neg)
            v5_bands = rec1["v5"]["combined"]["decomposition"]["bands"]
            self.assertEqual(rec1["v5"]["combined"]["decomposition"]["totalPairs"], 18)
            self.assertEqual(v5_bands["eq_1_0"]["sameThreadPositives"], 3)
            self.assertEqual(v5_bands["eq_1_0"]["sameThemeCrossThreadNegatives"], 3)
            self.assertEqual(v5_bands["in_0_45_0_55"]["sameThemeCrossThreadNegatives"], 3)

            # Verify Reading A verdict on fixture (curated negs=0.20 vs unseen negs in {0.50, 0.995, 1.0})
            self.assertEqual(rec1["readingAB"]["verdict"], "reading_a_narrow_curated_boundary")
            self.assertAlmostEqual(rec1["readingAB"]["comparisonDeltas"]["delta_ge_0_95"], 2.0 / 3.0, places=6)

            # Verify SE split & unit-type breakdown
            self.assertEqual(rec1["se"]["splits"]["all"]["decomposition"]["totalPairs"], 4)
            self.assertEqual(rec1["se"]["splits"]["evalOnly"]["decomposition"]["totalPositives"], 1)
            self.assertEqual(rec1["se"]["splits"]["crossSplit"]["decomposition"]["totalNegatives"], 2)
            self.assertEqual(rec1["se"]["unitTypeBreakdown"]["all"]["question-comment"]["neg_ge_0_95"], 1)
            self.assertEqual(rec1["se"]["unitTypeBreakdown"]["evalOnly"]["comment-comment"]["pos_eq_1_0"], 1)

            # Verify determinism across repeated runs
            run2 = subprocess.run([*base_cmd, "--mode", "run"], capture_output=True, text=True, check=False)
            self.assertEqual(run2.returncode, 0, run2.stderr)
            rec2 = json.loads(paths["out"].read_text(encoding="utf-8"))
            self.assertEqual(rec1["payloadSha256"], rec2["payloadSha256"])

    def test_fail_closed_missing_and_corrupt_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = _build_fixture(Path(tmp))
            paths["gate34"].unlink()
            bad_out = Path(tmp) / "should_not_exist.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--v5-hier-dir",
                    str(paths["v5_hier"]),
                    "--v5-pairs-dir",
                    str(paths["v5_pairs"]),
                    "--v5-gate34-path",
                    str(paths["gate34"]),
                    "--se-corpus-dir",
                    str(paths["se_corpus"]),
                    "--se-scores-dir",
                    str(paths["se_scores"]),
                    "--out",
                    str(bad_out),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertEqual(json.loads(proc.stderr)["error"], "missing_input")
            self.assertFalse(bad_out.exists())

        with tempfile.TemporaryDirectory() as tmp:
            paths = _build_fixture(Path(tmp))
            # Corrupt linkScore out of [0,1]
            npz = np.load(paths["se_scores"] / "pairs.npz")
            np.savez(
                paths["se_scores"] / "pairs.npz",
                unitKeys=npz["unitKeys"],
                a=npz["a"],
                b=npz["b"],
                linkScore=np.array([1.5, 0.2, 0.3, 0.4], dtype=np.float32),
            )
            npz.close()
            bad_out = Path(tmp) / "should_not_exist_corrupt.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--v5-hier-dir",
                    str(paths["v5_hier"]),
                    "--v5-pairs-dir",
                    str(paths["v5_pairs"]),
                    "--v5-gate34-path",
                    str(paths["gate34"]),
                    "--se-corpus-dir",
                    str(paths["se_corpus"]),
                    "--se-scores-dir",
                    str(paths["se_scores"]),
                    "--out",
                    str(bad_out),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertEqual(json.loads(proc.stderr)["error"], "schema_validation")
            self.assertFalse(bad_out.exists())


if __name__ == "__main__":
    unittest.main()
