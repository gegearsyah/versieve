#!/usr/bin/env python3
"""Unit tests for scripts/run-weft-v2-zeroshot-matrix.py (CPU-only, fail-closed)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "run-weft-v2-zeroshot-matrix.py"
TRAINER_PATH = REPO_ROOT / "scripts" / "train-weft-specialist.py"

SPEC = importlib.util.spec_from_file_location("run_weft_v2_zeroshot_matrix", SCRIPT_PATH)
assert SPEC and SPEC.loader
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)

TR_SPEC = importlib.util.spec_from_file_location("train_weft_specialist", TRAINER_PATH)
assert TR_SPEC and TR_SPEC.loader
TRAINER = importlib.util.module_from_spec(TR_SPEC)
TR_SPEC.loader.exec_module(TRAINER)


class _DummyBase(nn.Module):
    """Tiny deterministic stand-in for all-MiniLM-L6-v2 with hidden_size=16."""

    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden)
        self.emb = nn.Embedding(64, hidden)
        with torch.no_grad():
            for i in range(64):
                torch.manual_seed(100 + i)
                self.emb.weight[i].normal_()

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **_: object) -> SimpleNamespace:
        return SimpleNamespace(last_hidden_state=self.emb(input_ids))


class _DummyTokenizer:
    def __call__(
        self,
        texts: list[str],
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 128,
        return_tensors: str = "pt",
        return_offsets_mapping: bool = False,
    ) -> dict[str, torch.Tensor]:
        del padding, truncation, max_length, return_tensors
        seq_len = 4
        ids = torch.zeros((len(texts), seq_len), dtype=torch.long)
        mask = torch.ones((len(texts), seq_len), dtype=torch.long)
        for row_idx, txt in enumerate(texts):
            # Deterministic token IDs driven by text prefix token bucket
            bucket = 1 + (sum(ord(ch) for ch in txt[:12]) % 30)
            ids[row_idx, :] = bucket
            if "ALPHA" in txt:
                ids[row_idx, 0] = 40
            elif "BETA" in txt:
                ids[row_idx, 0] = 50
        out = {"input_ids": ids, "attention_mask": mask}
        if return_offsets_mapping:
            out["offset_mapping"] = torch.zeros((len(texts), seq_len, 2), dtype=torch.long)
        return out


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _build_synthetic_workspace(base: Path) -> dict[str, Path]:
    w5_dir = base / "w5"
    se2_dir = base / "se2"
    w5_dir.mkdir()
    se2_dir.mkdir()

    torch.manual_seed(7)
    base_a = _DummyBase(16)
    m_w5 = TRAINER.build_model(base_a, 128, 256)
    torch.save(m_w5.state_dict(), w5_dir / "model.pt")

    torch.manual_seed(9)
    base_b = _DummyBase(16)
    m_se2 = TRAINER.build_model(base_b, 128, 256)
    torch.save(m_se2.state_dict(), se2_dir / "model.pt")

    estates = base / "estates.jsonl"
    _write_jsonl(
        estates,
        [
            {
                "id": "e1",
                "label": "positive",
                "pairType": "source-disjoint-same-theme-positive",
                "textA": "ALPHA SECRET_EST_A1 incident",
                "textB": "ALPHA SECRET_EST_B1 incident",
            },
            {
                "id": "e2",
                "label": "negative",
                "pairType": "source-disjoint-near-topic-negative",
                "textA": "ALPHA SECRET_EST_A2 incident",
                "textB": "BETA SECRET_EST_B2 other",
            },
            {
                "id": "e3",
                "label": "positive",
                "pairType": "identity-disjoint-same-theme-positive",
                "textA": "ALPHA SECRET_EST_A3 shared",
                "textB": "ALPHA SECRET_EST_B3 shared",
            },
            {
                "id": "e4",
                "label": "negative",
                "pairType": "identity-disjoint-theme-different-negative",
                "textA": "ALPHA SECRET_EST_A4 unique1",
                "textB": "BETA SECRET_EST_B4 unique2",
            },
        ],
    )

    se_eval = base / "se_eval.jsonl"
    _write_jsonl(
        se_eval,
        [
            {
                "id": "s1",
                "label": "positive",
                "pairType": "se-same-thread-positive",
                "textA": "ALPHA SECRET_SE_Q1 thread",
                "textB": "ALPHA SECRET_SE_A1 thread",
            },
            {
                "id": "s2",
                "label": "negative",
                "pairType": "se-same-theme-different-thread-negative",
                "textA": "ALPHA SECRET_SE_Q2 topic",
                "textB": "BETA SECRET_SE_A2 topic",
            },
            {
                "id": "s3",
                "label": "negative",
                "pairType": "se-different-theme-negative",
                "textA": "ALPHA SECRET_SE_Q3 one",
                "textB": "BETA SECRET_SE_A3 two",
            },
        ],
    )

    irc_eval = base / "irc_eval.jsonl"
    _write_jsonl(
        irc_eval,
        [
            {
                "id": "i1",
                "label": "positive",
                "pairType": "irc-ring0-same-thread-positive",
                "textA": "ALPHA SECRET_IRC_1 log",
                "textB": "ALPHA SECRET_IRC_2 log",
            },
            {
                "id": "i2",
                "label": "negative",
                "pairType": "irc-ring2-interleaved-window-negative",
                "textA": "ALPHA SECRET_IRC_3 chat",
                "textB": "BETA SECRET_IRC_4 chat",
            },
            {
                "id": "i3",
                "label": "negative",
                "pairType": "irc-ring3-cross-log-negative",
                "textA": "ALPHA SECRET_IRC_5 foo",
                "textB": "BETA SECRET_IRC_6 bar",
            },
        ],
    )

    swebench_eval = base / "swebench_eval.jsonl"
    _write_jsonl(
        swebench_eval,
        [
            {
                "id": "sw1",
                "label": "positive",
                "pairType": "swebench-issue-to-patch-positive",
                "textA": "ALPHA SECRET_SWE_1 bugfix",
                "textB": "ALPHA SECRET_SWE_2 patch",
            },
            {
                "id": "sw2",
                "label": "negative",
                "pairType": "swebench-same-repo-diff-issue-negative",
                "textA": "ALPHA SECRET_SWE_3 bugfix",
                "textB": "BETA SECRET_SWE_4 wrongpatch",
            },
            {
                "id": "sw3",
                "label": "negative",
                "pairType": "swebench-cross-repo-negative",
                "textA": "ALPHA SECRET_SWE_5 one",
                "textB": "BETA SECRET_SWE_6 two",
            },
        ],
    )

    return {
        "w5": w5_dir,
        "se2": se2_dir,
        "estates": estates,
        "se_eval": se_eval,
        "irc_eval": irc_eval,
        "swebench_eval": swebench_eval,
        "out": base / "out" / "receipt.json",
    }


class TestZeroshotMatrix(unittest.TestCase):
    def test_ranking_and_threshold_metrics(self) -> None:
        labels = np.array([True, True, False, False])
        scores = np.array([0.9, 0.4, 0.4, 0.1])
        # Verify tie-aware ROC-AUC:
        # sorted ascending: 0.1(F, r=1), 0.4(T, avg_r=2.5), 0.4(F, avg_r=2.5), 0.9(T, r=4)
        # pos rank sum = 6.5 -> (6.5 - 3) / 4 = 0.875
        self.assertAlmostEqual(MOD.compute_roc_auc(labels, scores), 0.875, places=6)
        pr_auc = MOD.compute_pr_auc(labels, scores)
        # At >=0.9: R=0.5, P=1.0 -> 0.5*1.0=0.5; at >=0.4: TP=2,FP=1 -> R=1.0, P=2/3 -> +0.5*(2/3)=1/3 => 5/6
        self.assertAlmostEqual(pr_auc, 5.0 / 6.0, places=6)
        sweep = MOD.sweep_max_f1(labels, scores)
        self.assertAlmostEqual(sweep["f1"], 0.8, places=6)

    def test_fail_closed_hash_mismatch_and_missing_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = _build_synthetic_workspace(Path(tmp))
            bad_out = Path(tmp) / "nope.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--w5-model-dir",
                    str(paths["w5"]),
                    "--se2-model-dir",
                    str(paths["se2"]),
                    "--expected-w5-sha256",
                    "0" * 64,
                    "--expected-se2-sha256",
                    MOD.sha256_file(paths["se2"] / "model.pt"),
                    "--estates-eval",
                    str(paths["estates"]),
                    "--se-eval",
                    str(paths["se_eval"]),
                    "--irc-eval",
                    str(paths["irc_eval"]),
                    "--swebench-eval",
                    str(paths["swebench_eval"]),
                    "--out",
                    str(bad_out),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertEqual(json.loads(proc.stderr)["error"], "model_hash_mismatch")
            self.assertFalse(bad_out.exists())

            paths["irc_eval"].unlink()
            proc2 = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--mode",
                    "plan",
                    "--w5-model-dir",
                    str(paths["w5"]),
                    "--se2-model-dir",
                    str(paths["se2"]),
                    "--expected-w5-sha256",
                    MOD.sha256_file(paths["w5"] / "model.pt"),
                    "--expected-se2-sha256",
                    MOD.sha256_file(paths["se2"] / "model.pt"),
                    "--estates-eval",
                    str(paths["estates"]),
                    "--se-eval",
                    str(paths["se_eval"]),
                    "--irc-eval",
                    str(paths["irc_eval"]),
                    "--swebench-eval",
                    str(paths["swebench_eval"]),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc2.returncode, 2)
            self.assertEqual(json.loads(proc2.stderr)["error"], "missing_input")

    def test_end_to_end_matrix_with_stub_encoder_and_zero_text_leak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = _build_synthetic_workspace(Path(tmp))
            w5_sha = MOD.sha256_file(paths["w5"] / "model.pt")
            se2_sha = MOD.sha256_file(paths["se2"] / "model.pt")

            args = MOD.parse_args(
                [
                    "--mode",
                    "run",
                    "--w5-model-dir",
                    str(paths["w5"]),
                    "--se2-model-dir",
                    str(paths["se2"]),
                    "--expected-w5-sha256",
                    w5_sha,
                    "--expected-se2-sha256",
                    se2_sha,
                    "--estates-eval",
                    str(paths["estates"]),
                    "--se-eval",
                    str(paths["se_eval"]),
                    "--irc-eval",
                    str(paths["irc_eval"]),
                    "--swebench-eval",
                    str(paths["swebench_eval"]),
                    "--out",
                    str(paths["out"]),
                ]
            )

            with (
                mock.patch.object(MOD.AutoTokenizer, "from_pretrained", return_value=_DummyTokenizer()),
                mock.patch.object(MOD.AutoModel, "from_pretrained", side_effect=lambda *a, **kw: _DummyBase(16)),
            ):
                res1 = MOD.run_matrix(args)
                res2 = MOD.run_matrix(args)

            self.assertEqual(res1["payloadSha256"], res2["payloadSha256"])
            serialized = json.dumps(res1)
            self.assertNotIn("SECRET_EST_", serialized)
            self.assertNotIn("SECRET_SE_", serialized)
            self.assertNotIn("SECRET_IRC_", serialized)
            self.assertNotIn("SECRET_SWE_", serialized)

            for ds in ("estates_heldout", "se_eval", "ubuntu_irc", "swebench_lite_test"):
                self.assertIn(ds, res1["matrix"])
                for sc in ("w5_v5", "se2", "minilm_l6_cosine", "bm25"):
                    self.assertIn(sc, res1["matrix"][ds])
                    ov = res1["matrix"][ds][sc]["overall"]
                    self.assertIsNotNone(ov["prAuc"])
                    self.assertIsNotNone(ov["maxF1"]["f1"])
                    if sc in ("w5_v5", "se2"):
                        self.assertIsNotNone(ov["fixedAtOwnValThreshold"])
                    else:
                        self.assertIsNone(ov["fixedAtOwnValThreshold"])
                self.assertEqual(len(res1["matrix"][ds]["w5_v5"]["slices"]), 2)

            # Verify --merge-existing produces identical payloadSha256 when cached receipt is valid
            paths["out"].parent.mkdir(parents=True, exist_ok=True)
            paths["out"].write_text(json.dumps(res1), encoding="utf-8")
            merge_args = MOD.parse_args(
                [
                    "--mode",
                    "run",
                    "--w5-model-dir",
                    str(paths["w5"]),
                    "--se2-model-dir",
                    str(paths["se2"]),
                    "--expected-w5-sha256",
                    w5_sha,
                    "--expected-se2-sha256",
                    se2_sha,
                    "--estates-eval",
                    str(paths["estates"]),
                    "--se-eval",
                    str(paths["se_eval"]),
                    "--irc-eval",
                    str(paths["irc_eval"]),
                    "--swebench-eval",
                    str(paths["swebench_eval"]),
                    "--merge-existing",
                    str(paths["out"]),
                    "--out",
                    str(paths["out"]),
                ]
            )
            with (
                mock.patch.object(MOD.AutoTokenizer, "from_pretrained", return_value=_DummyTokenizer()),
                mock.patch.object(MOD.AutoModel, "from_pretrained", side_effect=lambda *a, **kw: _DummyBase(16)),
            ):
                res_merged = MOD.run_matrix(merge_args)
            self.assertEqual(res_merged["payloadSha256"], res1["payloadSha256"])

            # Verify tampered cached receipt fails closed
            tampered = dict(res1)
            tampered["seed"] = 999
            paths["out"].write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaises(MOD.ModelHashMismatchError):
                MOD.run_matrix(merge_args)


if __name__ == "__main__":
    unittest.main()
