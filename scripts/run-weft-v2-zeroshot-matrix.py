#!/usr/bin/env python3
"""CPU-only Zero-Shot Cross-Domain Gate 2 Baseline Matrix for Weft v2.

Evaluates 4 scorers (`w5_v5`, `se2`, frozen `minilm_l6_cosine`, and `bm25`)
across 4 cross-domain eval sets (`estates_heldout`, `se_eval`, `ubuntu_irc`,
`swebench_lite_test`) with fail-closed SHA-256 weight verification and zero raw
unit text in outputs.
"""

from __future__ import annotations

import os

# Must be set to "-1" before importing torch so CUDA is never initialized on the active GPU.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
HARNESS_PATH = ROOT / "scripts" / "run-weft-baseline-shootout.py"
TRAINER_PATH = ROOT / "scripts" / "train-weft-specialist.py"
DEFAULT_BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

EXPECTED_W5_SHA256 = "82594ec2b4cec3b4079d948340e8837c9a723c0a809e48c110390c12bb1f1d1f"
EXPECTED_SE2_SHA256 = "c7347c76c70066ccc64c86a53678592f41fd03393fb7b15998885683229c3885"
DEFAULT_W5_VAL_THRESHOLD = 0.500423014163971
DEFAULT_SE2_VAL_THRESHOLD = 0.04111509770154953

FORBIDDEN_KEYS = {"text", "textA", "textB", "textPreview"}


class ZeroshotMatrixError(Exception):
    """Base typed fail-closed error."""

    code = "zeroshot_matrix_error"


class MissingInputError(ZeroshotMatrixError):
    code = "missing_input"


class CorruptInputError(ZeroshotMatrixError):
    code = "corrupt_input"


class SchemaValidationError(ZeroshotMatrixError):
    code = "schema_validation"


class ModelHashMismatchError(ZeroshotMatrixError):
    code = "model_hash_mismatch"


class SafetyLeakError(ZeroshotMatrixError):
    code = "safety_leak"


def sha256_file(path: Path) -> str:
    """Compute streaming SHA-256 hex digest of a file."""
    if not path.is_file():
        raise MissingInputError(f"Required file not found: {path}")
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def load_module(name: str, path: Path) -> Any:
    """Load an in-repo Python module by path."""
    if not path.is_file():
        raise MissingInputError(f"Required repo script missing: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise CorruptInputError(f"Unable to load module spec from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_eval_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read and validate JSONL pairwise eval rows fail-closed."""
    if not path.is_file():
        raise MissingInputError(f"Eval JSONL file not found: {path}")
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                for req in ("textA", "textB", "label", "pairType"):
                    if req not in row:
                        raise SchemaValidationError(f"{path}:{lineno} missing '{req}'")
                lab = str(row["label"])
                if lab not in ("positive", "negative"):
                    raise SchemaValidationError(f"{path}:{lineno} invalid label '{lab}'")
                rows.append(row)
    except ZeroshotMatrixError:
        raise
    except (OSError, json.JSONDecodeError) as exc:
        raise CorruptInputError(f"Failed reading {path}: {exc}") from exc
    if not rows:
        raise SchemaValidationError(f"Eval JSONL file is empty: {path}")
    return rows


class BM25Scorer:
    """In-repo BM25 (k1=1.2, b=0.75), symmetrized by mean."""

    def __init__(self, texts: list[str], tokenize_fn: Any, k1: float = 1.2, b: float = 0.75) -> None:
        self.token_docs = [tokenize_fn(t) for t in texts]
        df: dict[str, int] = {}
        for toks in self.token_docs:
            for term in set(toks):
                df[term] = df.get(term, 0) + 1
        n = len(self.token_docs)
        self.avg_len = sum(len(t) for t in self.token_docs) / n if n else 0.0
        self.idf = {t: math.log((n - c + 0.5) / (c + 0.5) + 1.0) for t, c in df.items()}
        self.k1 = k1
        self.b = b

    def score_pair(self, i: int, j: int) -> float:
        def one(query: list[str], doc: list[str]) -> float:
            if not doc or self.avg_len <= 0.0:
                return 0.0
            tf: dict[str, int] = {}
            for term in doc:
                tf[term] = tf.get(term, 0) + 1
            dl = len(doc)
            total = 0.0
            for term in query:
                f = tf.get(term)
                if f is None:
                    continue
                denom = f + self.k1 * (1.0 - self.b + self.b * dl / self.avg_len)
                total += self.idf.get(term, 0.0) * (f * (self.k1 + 1.0)) / denom
            return total

        return 0.5 * (one(self.token_docs[i], self.token_docs[j]) + one(self.token_docs[j], self.token_docs[i]))


def score_bm25(rows: list[dict[str, Any]], tokenize_fn: Any) -> np.ndarray:
    """Score pairwise rows using BM25 over [textA... + textB...] collection."""
    texts = [r["textA"] for r in rows] + [r["textB"] for r in rows]
    bm25 = BM25Scorer(texts, tokenize_fn)
    offset = len(rows)
    out = np.empty(len(rows), dtype=np.float64)
    for idx in range(len(rows)):
        out[idx] = bm25.score_pair(idx, offset + idx)
    return out


def encode_specialist_pooled(
    model: Any,
    tokenizer: Any,
    unique_texts: list[str],
    batch_size: int,
    max_length: int = 128,
) -> torch.Tensor:
    """Encode deduplicated texts through WeftSpecialist in CPU batches."""
    chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(unique_texts), batch_size):
            batch = unique_texts[start : start + batch_size]
            enc = model.encode(tokenizer, batch, max_length, "cpu")
            chunks.append(enc["pooled"].cpu())
    return torch.cat(chunks, dim=0)


def score_specialist(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    batch_size: int,
) -> np.ndarray:
    """Compute symmetrized mean sigmoid link probabilities on CPU."""
    unique_texts = sorted({r["textA"] for r in rows} | {r["textB"] for r in rows})
    text_to_idx = {t: i for i, t in enumerate(unique_texts)}
    pooled = encode_specialist_pooled(model, tokenizer, unique_texts, batch_size=batch_size)
    ai = torch.tensor([text_to_idx[r["textA"]] for r in rows], dtype=torch.long)
    cj = torch.tensor([text_to_idx[r["textB"]] for r in rows], dtype=torch.long)
    out = np.empty(len(rows), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(rows), 2048):
            sl = slice(start, start + 2048)
            pa = pooled[ai[sl]]
            pb = pooled[cj[sl]]
            fwd = model.link_logits(pa, pb).sigmoid()
            bwd = model.link_logits(pb, pa).sigmoid()
            out[sl] = (0.5 * (fwd + bwd)).cpu().numpy()
    return out


def score_minilm_cosine(
    base_model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    batch_size: int,
    max_length: int = 128,
) -> np.ndarray:
    """Compute frozen all-MiniLM-L6-v2 mean-pooled L2-normalized cosine similarity."""
    unique_texts = sorted({r["textA"] for r in rows} | {r["textB"] for r in rows})
    text_to_idx = {t: i for i, t in enumerate(unique_texts)}
    vecs: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(unique_texts), batch_size):
            batch = unique_texts[start : start + batch_size]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            h = base_model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            normed = torch.nn.functional.normalize(pooled, p=2, dim=-1)
            vecs.append(normed.cpu())
    emb = torch.cat(vecs, dim=0)
    ai = torch.tensor([text_to_idx[r["textA"]] for r in rows], dtype=torch.long)
    cj = torch.tensor([text_to_idx[r["textB"]] for r in rows], dtype=torch.long)
    cos = (emb[ai] * emb[cj]).sum(dim=-1).numpy().astype(np.float64)
    return cos


def compute_pr_auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    """Compute exact step-wise average precision (tie-grouped PR-AUC)."""
    n_pos = int(np.sum(labels))
    if n_pos == 0 or n_pos == len(labels):
        return None
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = labels[order].astype(np.int64)
    s_sorted = scores[order]

    # Group ties by locating the last index of each distinct score value
    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    threshold_ends = np.append(distinct_idx, len(s_sorted) - 1)

    tp_cum = np.cumsum(y_sorted)[threshold_ends]
    total_cum = threshold_ends + 1
    recalls = tp_cum / float(n_pos)
    precisions = tp_cum / total_cum.astype(np.float64)

    prev_recalls = np.concatenate(([0.0], recalls[:-1]))
    return float(np.sum((recalls - prev_recalls) * precisions))


def compute_roc_auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    """Compute exact tie-aware Mann-Whitney ROC-AUC."""
    n_pos = int(np.sum(labels))
    n_neg = int(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = labels[order]

    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    n = len(scores)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[i:j] = avg_rank
        i = j
    pos_rank_sum = float(np.sum(ranks[y_sorted]))
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def sweep_max_f1(labels: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    """In-sample max-F1 sweep matching evaluate-weft-v5-gates.py convention."""
    n_pos = int(np.sum(labels))
    if n_pos == 0 or n_pos == len(labels):
        return {"f1": None, "precision": None, "recall": None, "threshold": None}
    order = np.argsort(-scores, kind="mergesort")
    y = labels[order]
    s = scores[order]
    distinct_idx = np.where(np.diff(s) != 0)[0]
    ends = np.append(distinct_idx, len(s) - 1)

    tp = np.cumsum(y)[ends]
    fp = (ends + 1) - tp
    fn = n_pos - tp
    f1 = (2.0 * tp) / np.maximum(1, 2 * tp + fp + fn)
    k = int(np.argmax(f1))
    prec = float(tp[k] / max(1, tp[k] + fp[k]))
    rec = float(tp[k] / max(1, tp[k] + fn[k]))
    return {
        "f1": float(f1[k]),
        "precision": prec,
        "recall": rec,
        "threshold": float(s[ends[k]]),
    }


def evaluate_at_threshold(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    """Compute F1, precision, recall, FPR, and accuracy at a fixed threshold."""
    pred = scores >= threshold
    tp = int(np.sum(pred & labels))
    fp = int(np.sum(pred & (~labels)))
    fn = int(np.sum((~pred) & labels))
    tn = int(np.sum((~pred) & (~labels)))
    f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
    prec = tp / max(1, tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / max(1, tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / max(1, fp + tn) if (fp + tn) > 0 else 0.0
    acc = (tp + tn) / max(1, len(labels))
    return {
        "threshold": float(threshold),
        "f1": float(f1),
        "precision": float(prec),
        "recall": float(rec),
        "fpr": float(fpr),
        "accuracy": float(acc),
        "accepted": int(np.sum(pred)),
    }


def compute_metric_bundle(
    labels: np.ndarray,
    scores: np.ndarray,
    own_val_threshold: float | None,
) -> dict[str, Any]:
    """Compute overall ranking + fixed-threshold + swept-threshold metrics."""
    n_pos = int(np.sum(labels))
    n_neg = int(len(labels) - n_pos)
    pos_scores = scores[labels]
    neg_scores = scores[~labels]
    qs = np.quantile(scores, (0.10, 0.25, 0.50, 0.75, 0.90))
    return {
        "pairs": int(len(labels)),
        "positives": n_pos,
        "negatives": n_neg,
        "prAuc": compute_pr_auc(labels, scores),
        "rocAuc": compute_roc_auc(labels, scores),
        "maxF1": sweep_max_f1(labels, scores),
        "fixedAt050": evaluate_at_threshold(labels, scores, 0.50),
        "fixedAtOwnValThreshold": (
            evaluate_at_threshold(labels, scores, own_val_threshold) if own_val_threshold is not None else None
        ),
        "scoreSummary": {
            "min": float(np.min(scores)),
            "p10": float(qs[0]),
            "p25": float(qs[1]),
            "p50": float(qs[2]),
            "p75": float(qs[3]),
            "p90": float(qs[4]),
            "max": float(np.max(scores)),
            "meanPos": float(np.mean(pos_scores)) if n_pos else None,
            "meanNeg": float(np.mean(neg_scores)) if n_neg else None,
        },
    }


def compute_slice_metrics(
    dataset_key: str,
    pair_types: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    own_val_threshold: float | None,
) -> dict[str, Any]:
    """Compute hard-same-theme vs cross-theme slice bundles per eval dataset."""
    slice_defs: dict[str, tuple[set[str], set[str]]] = {
        "estates_heldout": {
            "hard_near_topic": (
                {"source-disjoint-same-theme-positive"},
                {"source-disjoint-near-topic-negative"},
            ),
            "coverage_cross_theme": (
                {"identity-disjoint-same-theme-positive", "identity-masked-positive"},
                {"identity-disjoint-theme-different-negative", "identity-matched-theme-different-negative"},
            ),
        },
        "se_eval": {
            "hard_same_theme": (
                {"se-same-thread-positive"},
                {"se-same-theme-different-thread-negative"},
            ),
            "cross_theme": (
                {"se-same-thread-positive"},
                {"se-different-theme-negative"},
            ),
        },
        "ubuntu_irc": {
            "hard_interleaved_window": (
                {"irc-ring0-same-thread-positive"},
                {"irc-ring2-interleaved-window-negative"},
            ),
            "cross_log": (
                {"irc-ring0-same-thread-positive"},
                {"irc-ring3-cross-log-negative"},
            ),
        },
        "swebench_lite_test": {
            "same_repo_hard": (
                {"swebench-issue-to-patch-positive"},
                {"swebench-same-repo-diff-issue-negative"},
            ),
            "cross_repo": (
                {"swebench-issue-to-patch-positive"},
                {"swebench-cross-repo-negative"},
            ),
        },
    }.get(dataset_key, {})

    out: dict[str, Any] = {}
    for slice_name, (pos_pts, neg_pts) in slice_defs.items():
        mask = np.array([pt in pos_pts or pt in neg_pts for pt in pair_types], dtype=bool)
        if np.any(mask) and np.any(labels[mask]) and np.any(~labels[mask]):
            out[slice_name] = compute_metric_bundle(labels[mask], scores[mask], own_val_threshold)
    return out


OVERLAP_BUCKETS = (("low_lt_0.20", -1.0, 0.20), ("mid_0.20_0.35", 0.20, 0.35), ("high_ge_0.35", 0.35, 2.0))


def compute_overlap_buckets(
    labels: np.ndarray,
    scores: np.ndarray,
    minilm_cosine: np.ndarray,
    own_val_threshold: float | None,
) -> dict[str, Any]:
    """Score metrics split by how similar the pair looks to frozen MiniLM cosine."""
    out: dict[str, Any] = {}
    for name, lo, hi in OVERLAP_BUCKETS:
        m = (minilm_cosine >= lo) & (minilm_cosine < hi)
        if not np.any(m):
            continue
        b = compute_metric_bundle(labels[m], scores[m], own_val_threshold)
        out[name] = {
            "pairs": b["pairs"],
            "positives": b["positives"],
            "prAuc": b["prAuc"],
            "maxF1": b["maxF1"]["f1"],
            "f1OwnValThreshold": None if b["fixedAtOwnValThreshold"] is None else b["fixedAtOwnValThreshold"]["f1"],
        }
    return out


def compute_per_pair_type_summary(
    pair_types: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    own_val_threshold: float | None,
) -> dict[str, Any]:
    """Summarize score mean and threshold acceptance rates per pairType."""
    out: dict[str, Any] = {}
    for pt in sorted(set(pair_types.tolist())):
        m = pair_types == pt
        sub_s = scores[m]
        sub_y = labels[m]
        out[pt] = {
            "count": int(np.sum(m)),
            "positives": int(np.sum(sub_y)),
            "meanScore": float(np.mean(sub_s)),
            "p50Score": float(np.median(sub_s)),
            "rate_ge_0_50": float(np.mean(sub_s >= 0.50)),
            "rate_ge_ownValThreshold": (
                float(np.mean(sub_s >= own_val_threshold)) if own_val_threshold is not None else None
            ),
        }
    return out


def load_verified_specialist(
    model_dir: Path,
    expected_sha256: str,
    trainer_mod: Any,
    base_model_id: str,
) -> tuple[Any, str]:
    """Load WeftSpecialist with strict SHA-256 verification and fresh base weights."""
    pt_path = model_dir / "model.pt"
    actual_sha = sha256_file(pt_path)
    if expected_sha256 and actual_sha != expected_sha256:
        raise ModelHashMismatchError(
            f"SHA-256 mismatch for {pt_path}: expected {expected_sha256}, got {actual_sha}"
        )
    base = AutoModel.from_pretrained(base_model_id, local_files_only=True)
    model = trainer_mod.build_model(base, 128, 256)
    state = torch.load(pt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, actual_sha


def assert_no_text_leak(obj: Any, path: str = "root") -> None:
    """Fail-closed check ensuring zero raw unit text enters JSON receipts."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_KEYS:
                raise SafetyLeakError(f"Forbidden key {k} at {path}")
            assert_no_text_leak(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            assert_no_text_leak(item, f"{path}[{idx}]")
    elif isinstance(obj, str) and len(obj) > 160:
        raise SafetyLeakError(f"Unexpected long string ({len(obj)} chars) at {path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CPU-only Zero-Shot Cross-Domain Gate 2 Baseline Matrix")
    parser.add_argument("--mode", choices=("plan", "run"), default="run")
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--w5-model-dir", type=Path, default=ROOT / "models" / "weft-specialist")
    parser.add_argument("--se2-model-dir", type=Path, default=ROOT / "models" / "weft-specialist-se")
    parser.add_argument("--weft-v2-model-dir", type=Path, default=None)
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--expected-w5-sha256", default=EXPECTED_W5_SHA256)
    parser.add_argument("--expected-se2-sha256", default=EXPECTED_SE2_SHA256)
    parser.add_argument("--expected-weft-v2-sha256", default="")
    parser.add_argument("--w5-val-threshold", type=float, default=DEFAULT_W5_VAL_THRESHOLD)
    parser.add_argument("--se2-val-threshold", type=float, default=DEFAULT_SE2_VAL_THRESHOLD)
    parser.add_argument("--weft-v2-val-threshold", type=float, default=None)
    parser.add_argument(
        "--estates-eval",
        type=Path,
        default=ROOT / "results" / "weft-training-pairs-fullscale-live-v5" / "heldout-eval.jsonl",
    )
    parser.add_argument(
        "--se-eval",
        type=Path,
        default=ROOT / "results" / "weft-se-pairs-crosstheme-sqa" / "eval.jsonl",
    )
    parser.add_argument(
        "--irc-eval",
        type=Path,
        default=Path("D:/weft-v2-corpora/ubuntu-irc/heldout_test_eval.jsonl"),
    )
    parser.add_argument(
        "--swebench-eval",
        type=Path,
        default=Path("D:/weft-v2-corpora/swe-bench-lite/test_eval_pairs.jsonl"),
    )
    parser.add_argument("--pawsx-eval", type=Path, default=None, help="Optional PAWS-X en canary eval JSONL")
    parser.add_argument("--twitter-eval", type=Path, default=None, help="Optional TwitterSemEval2015 canary eval JSONL")
    parser.add_argument("--enron-eval", type=Path, default=None, help="Optional Enron eval JSONL (for the Enron leave-one-out fold)")
    parser.add_argument(
        "--merge-existing",
        type=Path,
        default=None,
        help="Optional existing receipt JSON to reuse SHA-verified cached dataset entries",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "weft-v2-zeroshot-matrix" / "receipt.json",
    )
    return parser.parse_args(argv)


def _load_verified_existing(
    path: Path,
    input_digests: dict[str, str],
    seed: int,
    base_model: str,
) -> dict[str, Any]:
    """Load existing receipt and verify payloadSha256 and model/eval input digests."""
    if not path.is_file():
        raise MissingInputError(f"Existing receipt not found: {path}")
    try:
        prev = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CorruptInputError(f"Failed parsing existing receipt {path}: {exc}") from exc

    recorded_hash = prev.pop("payloadSha256", None)
    check_bytes = json.dumps(prev, sort_keys=True, separators=(",", ":")).encode("utf-8")
    actual_hash = hashlib.sha256(check_bytes).hexdigest()
    if not recorded_hash or recorded_hash != actual_hash:
        raise ModelHashMismatchError(
            f"Existing receipt payloadSha256 mismatch: expected {recorded_hash}, got {actual_hash}"
        )
    if prev.get("seed") != seed or prev.get("baseModelId") != base_model:
        raise SchemaValidationError("Existing receipt seed/baseModelId does not match current run")
    prev_digests = prev.get("inputSha256s", {})
    for req_key in ("w5_v5_model_pt", "se2_model_pt"):
        if prev_digests.get(req_key) != input_digests[req_key]:
            raise ModelHashMismatchError(f"Existing receipt digest mismatch for {req_key}")

    reusable: dict[str, Any] = {}
    prev_weft_v2_sha = prev_digests.get("weft_v2_model_pt")
    for ds_name, entry in prev.get("matrix", {}).items():
        ev_key = f"eval_{ds_name}"
        if ev_key in input_digests and prev_digests.get(ev_key) == input_digests[ev_key]:
            cached_entry = dict(entry)
            if "weft_v2" in cached_entry and prev_weft_v2_sha != input_digests.get("weft_v2_model_pt"):
                cached_entry.pop("weft_v2", None)
            reusable[ds_name] = cached_entry
    return reusable


def _resolve_weft_v2_meta(args: argparse.Namespace) -> tuple[str | None, float | None]:
    """Verify weft_v2 model.pt digest against manifest/expected hash and resolve threshold."""
    if args.weft_v2_model_dir is None:
        return None, None
    pt_path = args.weft_v2_model_dir / "model.pt"
    actual_sha = sha256_file(pt_path)
    manifest_path = args.weft_v2_model_dir / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CorruptInputError(f"Corrupt manifest {manifest_path}: {exc}") from exc
    expected = args.expected_weft_v2_sha256 or manifest.get("modelSha256") or ""
    if expected and actual_sha != expected:
        raise ModelHashMismatchError(
            f"weft_v2 SHA-256 mismatch: expected {expected}, got {actual_sha}"
        )
    val_t = args.weft_v2_val_threshold
    if val_t is None:
        val_t = manifest.get("valThreshold")
    if val_t is None:
        val_t = 0.50
    return actual_sha, float(val_t)


def run_matrix(args: argparse.Namespace) -> dict[str, Any]:
    """Verify hashes, load models & datasets on CPU, score all cells, and return receipt."""
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.num_threads)

    w5_pt = args.w5_model_dir / "model.pt"
    se2_pt = args.se2_model_dir / "model.pt"
    eval_paths = {
        "estates_heldout": args.estates_eval,
        "se_eval": args.se_eval,
        "ubuntu_irc": args.irc_eval,
        "swebench_lite_test": args.swebench_eval,
    }
    for key, path in (("pawsx_en", args.pawsx_eval), ("twitter_semeval2015", args.twitter_eval), ("enron_edrm", args.enron_eval)):
        if path is not None:
            eval_paths[key] = path

    w5_sha = sha256_file(w5_pt)
    if args.expected_w5_sha256 and w5_sha != args.expected_w5_sha256:
        raise ModelHashMismatchError(
            f"W5-v5 SHA-256 mismatch: expected {args.expected_w5_sha256}, got {w5_sha}"
        )
    se2_sha = sha256_file(se2_pt)
    if args.expected_se2_sha256 and se2_sha != args.expected_se2_sha256:
        raise ModelHashMismatchError(
            f"SE2 SHA-256 mismatch: expected {args.expected_se2_sha256}, got {se2_sha}"
        )
    weft_v2_sha, weft_v2_val_t = _resolve_weft_v2_meta(args)

    datasets: dict[str, list[dict[str, Any]]] = {}
    input_digests: dict[str, str] = {"w5_v5_model_pt": w5_sha, "se2_model_pt": se2_sha}
    if weft_v2_sha is not None:
        input_digests["weft_v2_model_pt"] = weft_v2_sha
    for name, path in eval_paths.items():
        input_digests[f"eval_{name}"] = sha256_file(path)
        datasets[name] = read_eval_jsonl(path)

    reusable_matrix: dict[str, Any] = {}
    if args.merge_existing is not None:
        reusable_matrix = _load_verified_existing(
            args.merge_existing, input_digests, args.seed, args.base_model
        )

    base_scorers = ("w5_v5", "se2", "minilm_l6_cosine", "bm25")
    expected_scorers = list(base_scorers) + (["weft_v2"] if weft_v2_sha is not None else [])
    missing_by_ds: dict[str, list[str]] = {}
    for ds_name in eval_paths:
        cached = reusable_matrix.get(ds_name, {})
        missing = [
            sc for sc in expected_scorers if sc not in cached or "overlapBuckets" not in cached[sc]
        ]
        if missing:
            missing_by_ds[ds_name] = missing

    if args.mode == "plan":
        return {
            "kind": "weft-v2-zeroshot-matrix-plan",
            "mode": "plan",
            "seed": args.seed,
            "cudaAvailable": bool(torch.cuda.is_available()),
            "numThreads": args.num_threads,
            "inputSha256s": input_digests,
            "datasetCounts": {k: len(v) for k, v in datasets.items()},
            "reusableDatasets": [k for k in eval_paths if k not in missing_by_ds],
            "datasetsToScore": missing_by_ds,
            "outPath": str(args.out),
        }

    needed_scorers = {sc for m in missing_by_ds.values() for sc in m}
    matrix: dict[str, Any] = {}
    if needed_scorers:
        harness_mod = load_module("weft_w1_harness", HARNESS_PATH) if "bm25" in needed_scorers else None
        trainer_mod = (
            load_module("weft_trainer", TRAINER_PATH)
            if any(sc in needed_scorers for sc in ("w5_v5", "se2", "weft_v2"))
            else None
        )
        tokenizer = (
            AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
            if any(sc in needed_scorers for sc in ("w5_v5", "se2", "weft_v2", "minilm_l6_cosine"))
            else None
        )

        w5_model = (
            load_verified_specialist(args.w5_model_dir, args.expected_w5_sha256, trainer_mod, args.base_model)[0]
            if "w5_v5" in needed_scorers
            else None
        )
        se2_model = (
            load_verified_specialist(args.se2_model_dir, args.expected_se2_sha256, trainer_mod, args.base_model)[0]
            if "se2" in needed_scorers
            else None
        )
        weft_v2_model = (
            load_verified_specialist(args.weft_v2_model_dir, weft_v2_sha or "", trainer_mod, args.base_model)[0]
            if "weft_v2" in needed_scorers and args.weft_v2_model_dir is not None
            else None
        )
        frozen_minilm = None
        if needed_scorers:
            # always loaded: its cosine defines the surface-overlap buckets for every scorer
            frozen_minilm = AutoModel.from_pretrained(args.base_model, local_files_only=True)
            frozen_minilm.eval()

        scorer_val_thresholds: dict[str, float | None] = {
            "w5_v5": args.w5_val_threshold,
            "se2": args.se2_val_threshold,
            "minilm_l6_cosine": None,
            "bm25": None,
            "weft_v2": weft_v2_val_t,
        }

        for ds_name in eval_paths:
            ds_entry: dict[str, Any] = dict(reusable_matrix.get(ds_name, {}))
            missing = missing_by_ds.get(ds_name, [])
            if missing:
                rows = datasets[ds_name]
                labels = np.array([r["label"] == "positive" for r in rows], dtype=bool)
                pair_types = np.array([str(r["pairType"]) for r in rows])
                minilm_scores = score_minilm_cosine(frozen_minilm, tokenizer, rows, batch_size=args.batch_size)
                for scorer_name in missing:
                    if scorer_name == "w5_v5":
                        sc = score_specialist(w5_model, tokenizer, rows, batch_size=args.batch_size)
                    elif scorer_name == "se2":
                        sc = score_specialist(se2_model, tokenizer, rows, batch_size=args.batch_size)
                    elif scorer_name == "weft_v2":
                        sc = score_specialist(weft_v2_model, tokenizer, rows, batch_size=args.batch_size)
                    elif scorer_name == "minilm_l6_cosine":
                        sc = minilm_scores
                    else:
                        sc = score_bm25(rows, harness_mod.tokenize)
                    val_t = scorer_val_thresholds[scorer_name]
                    ds_entry[scorer_name] = {
                        "overall": compute_metric_bundle(labels, sc, val_t),
                        "slices": compute_slice_metrics(ds_name, pair_types, labels, sc, val_t),
                        "perPairType": compute_per_pair_type_summary(pair_types, labels, sc, val_t),
                        "overlapBuckets": compute_overlap_buckets(labels, sc, minilm_scores, val_t),
                    }
            matrix[ds_name] = {sc: ds_entry[sc] for sc in expected_scorers}
    else:
        for ds_name in eval_paths:
            cached = reusable_matrix[ds_name]
            matrix[ds_name] = {sc: cached[sc] for sc in expected_scorers}

    verified_models: dict[str, Any] = {
        "w5_v5": {"sha256": w5_sha, "valThreshold": args.w5_val_threshold},
        "se2": {"sha256": se2_sha, "valThreshold": args.se2_val_threshold},
    }
    if weft_v2_sha is not None:
        verified_models["weft_v2"] = {"sha256": weft_v2_sha, "valThreshold": weft_v2_val_t}

    payload: dict[str, Any] = {
        "kind": "weft-v2-zeroshot-matrix",
        "seed": args.seed,
        "cpuOnly": not torch.cuda.is_available(),
        "torchNumThreads": args.num_threads,
        "baseModelId": args.base_model,
        "verifiedModels": verified_models,
        "inputSha256s": dict(sorted(input_digests.items())),
        "matrix": matrix,
    }
    assert_no_text_leak(payload)
    payload_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["payloadSha256"] = hashlib.sha256(payload_bytes).hexdigest()
    return payload


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = run_matrix(args)
        if args.mode == "plan":
            print(json.dumps(result, indent=2))
            return 0
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = args.out.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        tmp_path.replace(args.out)
        summary = {
            ds: {
                sc: {
                    "prAuc": round(vals["overall"]["prAuc"], 4) if vals["overall"]["prAuc"] is not None else None,
                    "maxF1": round(vals["overall"]["maxF1"]["f1"], 4) if vals["overall"]["maxF1"]["f1"] is not None else None,
                    "f1_050": round(vals["overall"]["fixedAt050"]["f1"], 4),
                    "f1_val": (
                        round(vals["overall"]["fixedAtOwnValThreshold"]["f1"], 4)
                        if vals["overall"]["fixedAtOwnValThreshold"] is not None
                        else None
                    ),
                }
                for sc, vals in sc_map.items()
            }
            for ds, sc_map in result["matrix"].items()
        }
        print(json.dumps({"status": "ok", "out": str(args.out), "payloadSha256": result["payloadSha256"], "summary": summary}))
        return 0
    except ZeroshotMatrixError as exc:
        print(json.dumps({"error": exc.code, "detail": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
