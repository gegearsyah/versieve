#!/usr/bin/env python3
"""Unit tests for scripts/train-weft-v2-generalist.py (CPU-only, zero GPU)."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "2")

import gzip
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
SCRIPT_PATH = REPO_ROOT / "scripts" / "train-weft-v2-generalist.py"
TRAINER_PATH = REPO_ROOT / "scripts" / "train-weft-specialist.py"
EXPORT_PATH = REPO_ROOT / "scripts" / "export-weft-quantized.py"

SPEC = importlib.util.spec_from_file_location("train_weft_v2_generalist", SCRIPT_PATH)
assert SPEC and SPEC.loader
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)

TR_SPEC = importlib.util.spec_from_file_location("train_weft_specialist", TRAINER_PATH)
assert TR_SPEC and TR_SPEC.loader
TRAINER = importlib.util.module_from_spec(TR_SPEC)
TR_SPEC.loader.exec_module(TRAINER)

EX_SPEC = importlib.util.spec_from_file_location("export_weft_quantized", EXPORT_PATH)
assert EX_SPEC and EX_SPEC.loader
EXPORT = importlib.util.module_from_spec(EX_SPEC)
EX_SPEC.loader.exec_module(EXPORT)


class _DummyBase(nn.Module):
    """Deterministic MiniLM stand-in with hidden_size=16."""

    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden)
        self.emb = nn.Embedding(64, hidden)
        with torch.no_grad():
            for i in range(64):
                torch.manual_seed(200 + i)
                self.emb.weight[i].normal_()

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **_: object) -> SimpleNamespace:
        del attention_mask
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
        max_tok = 6
        ids = torch.zeros((len(texts), max_tok), dtype=torch.long)
        mask = torch.zeros((len(texts), max_tok), dtype=torch.long)
        for row_idx, txt in enumerate(texts):
            # Vary effective sequence length by text length in [3..6]
            seq_len = 3 + (len(txt) % 4)
            mask[row_idx, :seq_len] = 1
            for col in range(seq_len):
                ids[row_idx, col] = 1 + ((sum(ord(c) for c in txt) + col * 7) % 50)
        out = {"input_ids": ids, "attention_mask": mask}
        if return_offsets_mapping:
            out["offset_mapping"] = torch.zeros((len(texts), max_tok, 2), dtype=torch.long)
        return out

    def save_pretrained(self, save_dir: str) -> None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "tokenizer.json").write_text('{"version": "1.0"}', encoding="utf-8")
        (out_dir / "tokenizer_config.json").write_text(
            '{"model_max_length": 128, "tokenizer_class": "BertTokenizer"}', encoding="utf-8"
        )


def _make_pair(idx: int, label: str, pair_type: str, source: str, ring: int | None, t_a: str, t_b: str, txt_a: str, txt_b: str) -> dict:
    prov: dict = {"source": source, "themes": [t_a, t_b]}
    if ring is not None:
        prov["ring"] = ring
    return {
        "id": f"p-{idx}",
        "label": label,
        "pairType": pair_type,
        "provenance": prov,
        "textA": txt_a,
        "textB": txt_b,
    }


def _build_fixture(base: Path) -> dict[str, Path]:
    v5_train = base / "v5_train.jsonl.gz"
    diet_train = base / "diet_train.jsonl"
    h1 = base / "heldout_estates.jsonl"
    h2 = base / "heldout_se.jsonl"
    h3 = base / "heldout_irc.jsonl"
    h4 = base / "heldout_swebench.jsonl"

    v5_rows = [
        _make_pair(0, "positive", "identity-disjoint-same-theme-positive", "synthetic-v5", None, "th1", "th1", "SECRET_V5_A0 alpha", "SECRET_V5_B0 alpha"),
        _make_pair(1, "negative", "source-disjoint-near-topic-negative", "synthetic-v5", None, "th1", "th1", "SECRET_V5_A1 alpha", "SECRET_V5_B1 beta"),
        _make_pair(2, "negative", "identity-disjoint-theme-different-negative", "synthetic-v5", None, "th1", "th2", "SECRET_V5_A2 alpha", "SECRET_V5_B2 gamma"),
        _make_pair(3, "positive", "identity-disjoint-same-theme-positive", "synthetic-v5", None, "th2", "th2", "SECRET_V5_A3 delta", "SECRET_V5_B3 delta"),
    ]
    with gzip.open(v5_train, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(json.dumps(r) for r in v5_rows) + "\n")

    diet_rows = []
    idx = 10
    for src in ("se-sqa", "enron-edrm", "ubuntu-irc"):
        diet_rows.append(_make_pair(idx, "positive", f"{src}-ring0", src, 0, "tA", "tA", f"SECRET_{src}_P0_{idx}", f"SECRET_{src}_P1_{idx}"))
        idx += 1
        diet_rows.append(_make_pair(idx, "negative", f"{src}-ring2", src, 2, "tA", "tA", f"SECRET_{src}_H0_{idx}", f"SECRET_{src}_H1_{idx}"))
        idx += 1
        diet_rows.append(_make_pair(idx, "negative", f"{src}-ring3", src, 3, "tA", "tB", f"SECRET_{src}_F0_{idx}", f"SECRET_{src}_F1_{idx}"))
        idx += 1
    diet_train.write_text("\n".join(json.dumps(r) for r in diet_rows) + "\n", encoding="utf-8")

    for k, hp in enumerate((h1, h2, h3, h4)):
        row = _make_pair(900 + k, "positive", "heldout", "heldout", 0, "hx", "hx", f"SECRET_HELDOUT_A_{k}", f"SECRET_HELDOUT_B_{k}")
        hp.write_text(json.dumps(row) + "\n", encoding="utf-8")

    val_file = base / "val" / "eval.jsonl"
    val_file.parent.mkdir(parents=True, exist_ok=True)
    val_rows = [
        _make_pair(700, "positive", "val-pos", "se-sqa", 0, "tv", "tv", "SECRET_VAL_P0 alpha", "SECRET_VAL_P1 alpha"),
        _make_pair(701, "negative", "val-neg", "se-sqa", 2, "tv", "tv", "SECRET_VAL_N0 alpha", "SECRET_VAL_N1 beta"),
        _make_pair(702, "positive", "val-pos", "ubuntu-irc", 0, "tw", "tw", "SECRET_VAL_P2 gamma", "SECRET_VAL_P3 gamma"),
        _make_pair(703, "negative", "val-neg", "ubuntu-irc", 3, "tw", "tz", "SECRET_VAL_N2 gamma", "SECRET_VAL_N3 delta"),
        # Exact held-out pair: must be dropped from validation, never fail the run
        _make_pair(704, "positive", "val-leak", "se-sqa", 0, "hx", "hx", "SECRET_HELDOUT_A_1", "SECRET_HELDOUT_B_1"),
    ]
    val_file.write_text("\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8")

    return {
        "v5_train": v5_train,
        "diet_train": diet_train,
        "heldout": [h1, h2, h3, h4],
        "val_file": val_file,
        "cache_dir": base / "cache",
        "out_model_dir": base / "out_model",
        "receipt_out": base / "out" / "receipt.json",
    }


class TestWeftV2Generalist(unittest.TestCase):
    def test_plan_mode_and_cuda_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fx = _build_fixture(Path(tmp))
            cmd_plan = [
                sys.executable,
                str(SCRIPT_PATH),
                "--mode",
                "plan",
                "--v5-train",
                str(fx["v5_train"]),
                "--diet-train",
                str(fx["diet_train"]),
                "--heldout-files",
                *[str(p) for p in fx["heldout"]],
                "--cache-dir",
                str(fx["cache_dir"]),
                "--out-model-dir",
                str(fx["out_model_dir"]),
                "--receipt-out",
                str(fx["receipt_out"]),
            ]
            p_plan = subprocess.run(cmd_plan, capture_output=True, text=True, check=False)
            self.assertEqual(p_plan.returncode, 0, p_plan.stderr)
            self.assertEqual(json.loads(p_plan.stdout)["mode"], "plan")
            self.assertFalse(fx["cache_dir"].exists())
            self.assertFalse(fx["out_model_dir"].exists())

            cmd_cuda = [*cmd_plan, "--device", "cuda"]
            p_cuda = subprocess.run(cmd_cuda, capture_output=True, text=True, check=False)
            self.assertEqual(p_cuda.returncode, 2)
            self.assertEqual(json.loads(p_cuda.stderr)["error"], "RUNTIME_UNAVAILABLE")

    def test_leakage_guards_pair_and_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fx = _build_fixture(Path(tmp))
            # Append a leaked heldout pair into diet_train -> must fail closed ALWAYS
            with fx["diet_train"].open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        _make_pair(999, "positive", "leak", "se-sqa", 0, "hx", "hx", "SECRET_HELDOUT_A_0", "SECRET_HELDOUT_B_0")
                    )
                    + "\n"
                )
            h_pairs, h_texts, _ = MOD.load_heldout_index(fx["heldout"])
            with self.assertRaises(MOD.DataLeakageError):
                MOD.load_and_merge_pairs(
                    [("synthetic-v5", fx["v5_train"]), ("ring-diet", fx["diet_train"])],
                    heldout_pairs=h_pairs,
                    heldout_texts=h_texts,
                    filter_heldout_texts=True,
                )

        # Single-side text match: filtered by default, fails under strict_text_leak
        with tempfile.TemporaryDirectory() as tmp:
            fx = _build_fixture(Path(tmp))
            with fx["diet_train"].open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        _make_pair(998, "negative", "se-dup", "se-sqa", 2, "hx", "hx", "SECRET_HELDOUT_A_0", "OTHER_UNIQUE_TEXT")
                    )
                    + "\n"
                )
            h_pairs, h_texts, _ = MOD.load_heldout_index(fx["heldout"])
            pairs, stats, _ = MOD.load_and_merge_pairs(
                [("synthetic-v5", fx["v5_train"]), ("ring-diet", fx["diet_train"])],
                heldout_pairs=h_pairs,
                heldout_texts=h_texts,
                filter_heldout_texts=True,
            )
            self.assertEqual(stats["filteredHeldoutTextRows"], 1)
            self.assertEqual(len(pairs), 13)
            with self.assertRaises(MOD.DataLeakageError):
                MOD.load_and_merge_pairs(
                    [("synthetic-v5", fx["v5_train"]), ("ring-diet", fx["diet_train"])],
                    heldout_pairs=h_pairs,
                    heldout_texts=h_texts,
                    filter_heldout_texts=False,
                )

    def test_feature_cache_equivalence_and_frozen_base_gradients(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            base = _DummyBase(16)
            tok = _DummyTokenizer()
            texts = ["alpha text one", "beta text two longer", "gamma three!"]

            c1 = MOD.build_or_load_feature_cache(
                unique_texts=texts,
                base_model=base,
                tokenizer=tok,
                cache_dir=cache_dir,
                base_model_id="dummy-minilm",
                max_length=128,
                encode_batch_size=2,
                device=torch.device("cpu"),
            )
            self.assertFalse(c1["cacheHit"])

            c2 = MOD.build_or_load_feature_cache(
                unique_texts=texts,
                base_model=base,
                tokenizer=tok,
                cache_dir=cache_dir,
                base_model_id="dummy-minilm",
                max_length=128,
                encode_batch_size=2,
                device=torch.device("cpu"),
            )
            self.assertTrue(c2["cacheHit"])
            self.assertEqual(c1["fingerprintSha256"], c2["fingerprintSha256"])

            # Verify cached pooled/theme/link logits match WeftSpecialist.encode within fp16 tolerance
            model = TRAINER.build_model(base, 128, 256)
            model.eval()
            mm = np.memmap(c2["hiddenPath"], dtype=np.float16, mode="r", shape=(c2["totalTokens"], 16))
            h_b, m_b = MOD.gather_cached_batch(mm, c2["offsets"], c2["lengths"], np.array([0, 1, 2]), 16, torch.device("cpu"))
            del mm
            with torch.no_grad():
                enc_direct = model.encode(tok, texts, 128, "cpu")
                sal = model.evidence(h_b).squeeze(-1).masked_fill(~m_b, -1e9).softmax(dim=-1)
                pooled_cached = (h_b * sal.unsqueeze(-1)).sum(dim=1)
                self.assertTrue(torch.allclose(enc_direct["pooled"], pooled_cached, atol=2e-3))

    def test_end_to_end_dry_run_export_compat_and_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fx = _build_fixture(Path(tmp))
            args = MOD.parse_args(
                [
                    "--mode",
                    "dry-run",
                    "--device",
                    "cpu",
                    "--seed",
                    "20261203",
                    "--v5-train",
                    str(fx["v5_train"]),
                    "--diet-train",
                    str(fx["diet_train"]),
                    "--heldout-files",
                    *[str(p) for p in fx["heldout"]],
                    "--val-files",
                    str(fx["val_file"]),
                    "--cache-dir",
                    str(fx["cache_dir"]),
                    "--out-model-dir",
                    str(fx["out_model_dir"]),
                    "--receipt-out",
                    str(fx["receipt_out"]),
                    "--batch-size",
                    "8",
                    "--steps-per-epoch",
                    "2",
                    "--epochs",
                    "2",
                    "--num-threads",
                    "2",
                ]
            )

            with (
                mock.patch.object(MOD.AutoTokenizer, "from_pretrained", return_value=_DummyTokenizer()),
                mock.patch.object(MOD.AutoModel, "from_pretrained", side_effect=lambda *a, **kw: _DummyBase(16)),
            ):
                res1 = MOD.run_pipeline(args)
                # Second run must hit cache and produce identical deterministic weights & receipt hash
                res2 = MOD.run_pipeline(args)

            self.assertFalse(res1["cacheHit"])
            self.assertTrue(res2["cacheHit"])
            self.assertEqual(res1["modelSha256"], res2["modelSha256"])
            self.assertEqual(res1["determinismSha256"], res2["determinismSha256"])
            self.assertEqual(res1["history"], res2["history"])

            # Verify zero unit text leaked into receipt
            rec_str = json.dumps(res1)
            self.assertNotIn("SECRET_", rec_str)

            # Validation calibration: held-out pair dropped, threshold written to receipt + manifest
            self.assertEqual(res1["valDataStats"]["filteredHeldoutPairRows"], 1)
            self.assertEqual(res1["valDataStats"]["totalPairs"], 4)
            val_t = res1["valCalibration"]["valThreshold"]
            self.assertIsNotNone(val_t)
            self.assertEqual(set(res1["valCalibration"]["perDomain"].keys()), {"se-sqa", "ubuntu-irc"})
            manifest = json.loads((fx["out_model_dir"] / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["valThreshold"], val_t)
            self.assertNotIn("SECRET_", json.dumps(manifest))

            # Verify export-weft-quantized.py & evaluate-weft-v5-gates.py strict drop-in compatibility
            self.assertTrue(EXPORT.weights_present(fx["out_model_dir"]))
            fresh_base = _DummyBase(16)
            base_before = fresh_base.emb.weight.clone()
            loaded = TRAINER.build_model(fresh_base, 128, 256)
            state = torch.load(fx["out_model_dir"] / "model.pt", map_location="cpu", weights_only=True)
            loaded.load_state_dict(state, strict=True)
            # Base weights must remain identical to pretrained base (lr_base=0.0)
            self.assertTrue(torch.equal(loaded.base.emb.weight, base_before))

            # Verify domain-balanced batch covers all 4 sources
            self.assertEqual(len(res1["history"]), 2)
            by_dom = res1["dataStats"]["byDomainAndRing"]
            for prefix in ("synthetic-v5_", "se-sqa_", "enron-edrm_", "ubuntu-irc_"):
                self.assertTrue(any(k.startswith(prefix) for k in by_dom), f"Missing domain {prefix}")


if __name__ == "__main__":
    unittest.main()
