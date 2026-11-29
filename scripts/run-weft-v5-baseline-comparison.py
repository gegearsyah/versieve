"""Baseline comparison on the v5 eval and held-out corpora (issue #59, W5-v5).

Computes the two non-specialist scorers on the same pairs and with the same
in-sample max-F1 sweep convention as the gate evaluation, so the paper can
compare the specialist against them bucket by bucket:

- in-repo BM25 (k1=1.2, b=0.75, W1 harness tokenize, symmetrized by the mean),
  the same class evaluate-weft-v5-gates.py uses for gate 5;
- pooled cosine over the trained model's pooled output (the ruled product
  scorer's representation), symmetrized by construction (cosine is symmetric).

Fail-closed: a missing model or eval file, or a row without
textA/textB/label/pairType, is a typed error (exit 2) and nothing is written.
Thresholds are in-sample max-F1 sweeps, disclosed as such; a sweep whose best
point is the answer-everything edge (threshold at or below the minimum score)
is reported with its threshold so the edge is visible.

Artifact: one JSON file per run (default results/weft-v5-baseline-comparison.json),
never appended to silently.

Usage:
  python scripts/run-weft-v5-baseline-comparison.py --mode plan
  python scripts/run-weft-v5-baseline-comparison.py \
    --model-dir models/weft-specialist \
    --eval-jsonl results/weft-training-pairs-fullscale-live-v5/eval.jsonl \
    --heldout-jsonl results/weft-training-pairs-fullscale-live-v5/heldout-eval.jsonl \
    --out results/weft-v5-baseline-comparison.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
GATES = ROOT / "scripts" / "evaluate-weft-v5-gates.py"
HARNESS = ROOT / "scripts" / "run-weft-baseline-shootout.py"
TRAINER = ROOT / "scripts" / "train-weft-specialist.py"
BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EVAL = ROOT / "results" / "weft-training-pairs-fullscale-live-v5" / "eval.jsonl"
DEFAULT_HELDOUT = ROOT / "results" / "weft-training-pairs-fullscale-live-v5" / "heldout-eval.jsonl"
DEFAULT_MODEL = ROOT / "models" / "weft-specialist"
DEFAULT_OUT = ROOT / "results" / "weft-v5-baseline-comparison.json"

STRATA_TYPES = ("source-disjoint-same-theme-positive", "source-disjoint-near-topic-negative")
COMPLIANCE_TYPES = ("source-disjoint-compliance-positive", "compliance-near-requirement-negative")


class BaselineComparisonError(Exception):
    code = "WEFT_BASELINE_COMPARISON"


def load_module(name, path):
    if not path.exists():
        raise BaselineComparisonError(f"module script is missing: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bm25_scores(rows, tokenize):
    # Positional scoring exactly as evaluate-weft-v5-gates.py does it: the
    # corpus is [textA of each row] + [textB of each row], and row i scores
    # (i, offset + i). Mapping through a deduplicated text list misaligns the
    # indices and scores the wrong documents.
    bm25 = gate_mod.BM25([r["textA"] for r in rows] + [r["textB"] for r in rows], tokenize)
    offset = len(rows)
    return np.array([bm25.score(i, offset + i) for i in range(len(rows))])


def pooled_cosine_scores(rows, model, tokenizer):
    texts = sorted({r["textA"] for r in rows} | {r["textB"] for r in rows})
    with torch.no_grad():
        enc = model.encode(tokenizer, texts, 128, "cpu")
        pooled = enc["pooled"]
        pooled = pooled / pooled.norm(dim=1, keepdim=True).clamp_min(1e-9)
        idx = {t: i for i, t in enumerate(texts)}
        ai = torch.tensor([idx[r["textA"]] for r in rows])
        cj = torch.tensor([idx[r["textB"]] for r in rows])
        return ((pooled[ai] * pooled[cj]).sum(1)).numpy()


def run(name, rows, scores):
    labels = np.array([r["label"] == "positive" for r in rows])
    out = {"overall": gate_mod.sweep(labels, scores)}
    for bucket, types in (("strataParaphrase", STRATA_TYPES), ("complianceControl", COMPLIANCE_TYPES)):
        m = np.array([r["pairType"] in types for r in rows])
        out[bucket] = gate_mod.sweep(labels[m], scores[m])
    return out


def main():
    global gate_mod
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("plan", "run"), default="run")
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL))
    ap.add_argument("--eval-jsonl", default=str(DEFAULT_EVAL))
    ap.add_argument("--heldout-jsonl", default=str(DEFAULT_HELDOUT))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    if args.mode == "plan":
        print(__doc__)
        return

    gate_mod = load_module("weft_gate_eval", GATES)
    harness = load_module("weft_w1_harness", HARNESS)
    trainer = load_module("weft_trainer", TRAINER)
    model_dir = Path(args.model_dir)
    if not (model_dir / "model.pt").exists():
        raise BaselineComparisonError(f"trained model is missing: {model_dir / 'model.pt'}")
    eval_rows = gate_mod.read_pairs(Path(args.eval_jsonl))
    heldout_rows = gate_mod.read_pairs(Path(args.heldout_jsonl))

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    base = AutoModel.from_pretrained(BASE_MODEL)
    model = trainer.build_model(base, 128, 256)
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True))
    model.eval()

    result = {
        "kind": "weft-v5-baseline-comparison",
        "schemaVersion": 1,
        "appendOnly": True,
        "note": "BM25 and pooled cosine on the v5 eval and held-out pairs; in-sample max-F1 sweeps, disclosed; the specialist-head numbers for the same buckets live in results/weft-v5-gate-evaluation.json",
        "sources": {
            "evalJsonl": str(Path(args.eval_jsonl).relative_to(ROOT)),
            "heldoutJsonl": str(Path(args.heldout_jsonl).relative_to(ROOT)),
            "modelDir": str(model_dir.relative_to(ROOT)),
        },
        "baselines": {
            "bm25": {
                "modelId": "in-repo BM25 (k1=1.2, b=0.75), W1 harness tokenize, symmetrized by the mean",
                "eval": run("eval", eval_rows, bm25_scores(eval_rows, harness.tokenize)),
                "heldout": run("heldout", heldout_rows, bm25_scores(heldout_rows, harness.tokenize)),
            },
            "pooledCosine": {
                "modelId": "cosine over the trained model's pooled output (frozen all-MiniLM-L6-v2 base, 128-token encode)",
                "eval": run("eval", eval_rows, pooled_cosine_scores(eval_rows, model, tokenizer)),
                "heldout": run("heldout", heldout_rows, pooled_cosine_scores(heldout_rows, model, tokenizer)),
            },
        },
    }
    out = Path(args.out)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    print(json.dumps(result["baselines"]["bm25"]["eval"]["overall"], indent=None))
    print(json.dumps(result["baselines"]["pooledCosine"]["eval"]["overall"], indent=None))


if __name__ == "__main__":
    try:
        main()
    except BaselineComparisonError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)
