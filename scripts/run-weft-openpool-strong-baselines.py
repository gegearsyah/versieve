#!/usr/bin/env python3
"""Weft open-pool strong zero-training baselines (spec 2026-12-11, step 2 / issue #101).

Adds two stronger proposers beside the ring walk on the MuSiQue open pool
(21,100 passages, 2,417 answerable 2-4 hop questions), each measured flat and
with the existing Dual-Substrate ring walk applied on top:

  - Okapi BM25 (k1=1.5, b=0.75), reused from run-weft-openpool-ringwalk-bench.py
  - BM25 + RM3 pseudo-relevance feedback (port of scripts/probe-app-airgap-retrieval.mjs)
  - cross-encoder/ms-marco-MiniLM-L-6-v2 re-ranking the union of the top-100 BM25
    and top-100 all-MiniLM-L6-v2 candidates per question

Strictly CPU-only, zero training, no dev tuning, no raw corpus text in receipts.

This task owns only the MuSiQue open-pool part of the wave; Stack Exchange and
Ubuntu IRC counterpart retrieval is a separate script.
"""

from __future__ import annotations

import os

# Offline + zero-GPU guards must be set before torch/transformers import.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("HF_HOME", "D:/weft-models/huggingface")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BENCH_PATH = ROOT / "scripts" / "run-weft-openpool-ringwalk-bench.py"
DEFAULT_OUT_DIR = ROOT / "results" / "weft-openpool-strong-baselines"

SEED = 20261203
KS = (5, 10)
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MINILM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CE_MAX_LENGTH = 256
CE_BATCH_SIZE = 64
CANDIDATE_K = 100
RM3_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


def _load_bench():
    spec = importlib.util.spec_from_file_location("openpool_ringwalk_bench", BENCH_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BENCH = _load_bench()


# ---------------------------------------------------------------------------
# RM3 pseudo-relevance feedback (port of rm3Expand in
# scripts/probe-app-airgap-retrieval.mjs, lines 211-230)
# ---------------------------------------------------------------------------

def rm3_expand_query(
    query: str,
    index: Any,
    ranked: list[tuple[int, float]],
    texts: list[str],
    fb_docs: int = 8,
    fb_terms: int = 12,
) -> str:
    """Append the top feedback terms from the BM25-ranked top-fb_docs passages.

    Mirrors the JavaScript: candidate terms are doc tokens of length >= 3 that
    are not in the query; weight is tf * idf * feedback-doc BM25 score, with the
    JS `(row.bm25 || 1)` fallback for zero-scoring documents. Ties break by term
    so the expansion is deterministic.
    """
    q_tokens = set(RM3_TOKEN_RE.findall(query.lower()))
    term_score: dict[str, float] = {}
    for doc_idx, doc_score in ranked[:fb_docs]:
        toks = RM3_TOKEN_RE.findall(texts[doc_idx].lower())
        tf = Counter(t for t in toks if len(t) >= 3 and t not in q_tokens)
        for term, count in tf.items():
            tid = index.vocab.get(term)
            if tid is None:
                continue
            weight = float(index.idf[tid]) * (doc_score if doc_score else 1.0)
            term_score[term] = term_score.get(term, 0.0) + count * weight
    added = [t for t, _ in sorted(term_score.items(), key=lambda kv: (-kv[1], kv[0]))[:fb_terms]]
    return " ".join([query, *added])


# ---------------------------------------------------------------------------
# Cross-encoder candidate pool and scoring
# ---------------------------------------------------------------------------

def build_cross_encoder_scores(
    questions: list[str],
    q_indices: list[int],
    uniq_texts: list[str],
    bm25_scores: np.ndarray,
    minilm_scores: np.ndarray,
    cross_encoder: Any,
) -> tuple[np.ndarray, list[int], float]:
    """Re-rank the union of top-100 BM25 and top-100 MiniLM candidates per question.

    Non-candidates receive a constant sentinel (-100.0) well below any CE logit,
    so the ring walk sees the CE ordering on the pool and can still latch graph
    candidates outside it.
    """
    n_u = len(uniq_texts)
    out = np.full((len(q_indices), n_u), -100.0, dtype=np.float32)
    cand_counts: list[int] = []
    t0 = time.perf_counter()
    for local_i, qi in enumerate(q_indices):
        bm_top = np.argpartition(-bm25_scores[qi], CANDIDATE_K - 1)[:CANDIDATE_K]
        mm_top = np.argpartition(-minilm_scores[local_i], CANDIDATE_K - 1)[:CANDIDATE_K]
        cand = np.unique(np.concatenate([bm_top, mm_top]))
        pairs = [(questions[qi], uniq_texts[int(c)]) for c in cand]
        scores = np.asarray(
            cross_encoder.predict(pairs, batch_size=CE_BATCH_SIZE, show_progress_bar=False),
            dtype=np.float32,
        ).ravel()
        out[local_i, cand] = scores
        cand_counts.append(int(cand.shape[0]))
        if (local_i + 1) % 50 == 0 or local_i + 1 == len(q_indices):
            elapsed = time.perf_counter() - t0
            done = local_i + 1
            print(
                f"  cross_encoder: {done}/{len(q_indices)} ({100.0 * done / len(q_indices):.1f}%) "
                f"elapsed={elapsed:.1f}s eta={elapsed / done * (len(q_indices) - done):.1f}s",
                flush=True,
            )
    return out, cand_counts, round(time.perf_counter() - t0, 2)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def render_report(receipt: dict[str, Any], receipt_sha256: str) -> str:
    lines = [
        "# Weft open-pool strong zero-training baselines (MuSiQue, issue #101 step 2)",
        "",
        f"- **Receipt SHA-256**: `{receipt_sha256}`",
        f"- **Questions**: `{receipt['inputs']['questionCount']}`, **passages**: `{receipt['inputs']['distinctParagraphs']}`",
        f"- **CPU-only / zero training / zero raw text**: `cudaAvailable={receipt['gates']['cudaAvailable']}`, `zeroTextInReceipt={receipt['gates']['zeroTextInReceipt']}`",
        f"- **Metric**: `all_hops@10` = all supporting passages in the top 10; `Rec@10` = support recall at 10",
        "",
        "| Arm | Flat `all_hops@10` | `+Ring Walk` `all_hops@10` | Walk - Flat (95% CI) | Flat `Rec@10` | `+RW Rec@10` | Seconds |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    for name, arm in receipt["arms"].items():
        fk = arm["flat"]["k10"]
        wk = arm["ringWalk"]["k10"]
        ci = arm["pairedBootstrap"]["allHopsAt10"]
        lines.append(
            f"| `{name}` | {fk['allHopsHitRate']:.4f} | {wk['allHopsHitRate']:.4f} "
            f"| {ci['meanDelta']:+.4f} `[{ci['ci95Low']:+.4f}, {ci['ci95High']:+.4f}]` "
            f"| {fk['supportRecall']:.4f} | {wk['supportRecall']:.4f} | {arm['timingsSec']:.1f} |"
        )
    lines.append("")

    ce = receipt["arms"].get("cross_encoder")
    if ce:
        p = ce["params"]
        lines.append(
            f"Cross-encoder: `{p['modelId']}`, pool = union of top {p['candidateK']} BM25 and "
            f"top {p['candidateK']} `{p['minilmModelId']}` candidates, mean candidate count "
            f"{p['meanCandidateCount']:.1f}, max length {p['maxLength']}, batch {p['batchSize']}."
        )
        if p["questionsScored"] < receipt["inputs"]["questionCount"]:
            lines.append(
                f"Cross-encoder scored a fixed-seed sample of {p['questionsScored']} questions "
                f"(seed {p['sampleSeed']}); its metrics are on that sample only."
            )
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Weft open-pool strong zero-training baselines (CPU)")
    ap.add_argument("--musique-dev", type=Path, default=BENCH.DEFAULT_MUSIQUE_DEV)
    ap.add_argument("--counterpart-dir", type=Path, default=BENCH.DEFAULT_COUNTERPART_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--torch-threads", type=int, default=4)
    ap.add_argument("--arms", nargs="+", default=["bm25_okapi", "bm25_rm3", "cross_encoder"])
    ap.add_argument(
        "--ce-sample",
        type=int,
        default=0,
        help="Fixed-seed sample of questions for the cross-encoder (0 = all).",
    )
    args = ap.parse_args()

    assert not torch.cuda.is_available(), "CUDA must remain disabled."
    torch.set_num_threads(args.torch_threads)
    t_start = time.perf_counter()

    print("Loading MuSiQue dev corpus & cached S1 entities...", flush=True)
    corpus = BENCH.load_musique_open_corpus(args.musique_dev, args.counterpart_dir)
    questions = corpus["questions"]
    uniq_texts = corpus["uniq_texts"]
    uniq_titles = corpus["uniq_titles"]
    open_records = corpus["open_records"]
    n_q = len(questions)
    n_u = len(uniq_texts)
    print(f"Loaded {n_q} questions, {n_u} unique passages", flush=True)

    t_idx = time.perf_counter()
    ring_index = BENCH.DualSubstrateRingWalkIndex(
        texts=uniq_texts,
        titles=uniq_titles,
        s1_docs=corpus["s1_docs"],
        min_df=2,
        max_df_share=0.05,
        max_s2_df_share=0.02,
        max_title_df_share=0.02,
    )
    query_anchors = [ring_index.extract_query_anchors(q) for q in questions]
    print(f"Built ring walk index in {time.perf_counter() - t_idx:.2f}s", flush=True)

    bm25 = BENCH.OkapiBM25Index(uniq_texts, k1=1.5, b=0.75)
    bm25_scores = bm25.score_batch(questions)

    arms: dict[str, Any] = {}
    model_meta: dict[str, Any] = {}

    if "bm25_okapi" in args.arms:
        t0 = time.perf_counter()
        print("Running arm: bm25_okapi...", flush=True)
        arms["bm25_okapi"] = BENCH.evaluate_pool_for_proposer(
            bm25_scores, open_records, ring_index, query_anchors, bootstrap=True
        )
        arms["bm25_okapi"]["params"] = {"k1": 1.5, "b": 0.75}
        arms["bm25_okapi"]["timingsSec"] = round(time.perf_counter() - t0, 2)
        print(
            f"  bm25_okapi flat={arms['bm25_okapi']['flat']['k10']['allHopsHitRate']:.4f} "
            f"rw={arms['bm25_okapi']['ringWalk']['k10']['allHopsHitRate']:.4f}",
            flush=True,
        )

    if "bm25_rm3" in args.arms:
        t0 = time.perf_counter()
        print("Running arm: bm25_rm3 (fb_docs=8, fb_terms=12)...", flush=True)
        expanded: list[str] = []
        for qi in range(n_q):
            row = bm25_scores[qi]
            top_idx = BENCH.top_k_indices(row, 8)
            ranked = [(int(i), float(row[i])) for i in top_idx]
            expanded.append(rm3_expand_query(questions[qi], bm25, ranked, uniq_texts))
        rm3_scores = np.empty_like(bm25_scores)
        for s in range(0, n_q, 256):
            e = min(n_q, s + 256)
            rm3_scores[s:e] = bm25.score_batch(expanded[s:e])
        arms["bm25_rm3"] = BENCH.evaluate_pool_for_proposer(
            rm3_scores, open_records, ring_index, query_anchors, bootstrap=True
        )
        arms["bm25_rm3"]["params"] = {
            "k1": 1.5,
            "b": 0.75,
            "fbDocs": 8,
            "fbTerms": 12,
            "meanExpandedTerms": round(float(np.mean([len(q.split()) for q in expanded])), 3),
        }
        arms["bm25_rm3"]["timingsSec"] = round(time.perf_counter() - t0, 2)
        print(
            f"  bm25_rm3 flat={arms['bm25_rm3']['flat']['k10']['allHopsHitRate']:.4f} "
            f"rw={arms['bm25_rm3']['ringWalk']['k10']['allHopsHitRate']:.4f}",
            flush=True,
        )
        del rm3_scores

    if "cross_encoder" in args.arms:
        t0 = time.perf_counter()
        if args.ce_sample and args.ce_sample < n_q:
            rng = np.random.default_rng(SEED)
            ce_idx = sorted(int(i) for i in rng.choice(n_q, args.ce_sample, replace=False))
        else:
            ce_idx = list(range(n_q))
        print(
            f"Running arm: cross_encoder on {len(ce_idx)} questions "
            f"({CROSS_ENCODER_MODEL})...",
            flush=True,
        )
        t_embed = time.perf_counter()
        minilm = BENCH.CPUEncoder(
            model_id=MINILM_MODEL, pooling="mean", batch_size=64, max_length=BENCH.MAX_TOKENS
        )
        q_vecs = minilm.embed([questions[i] for i in ce_idx])
        p_vecs = minilm.embed(uniq_texts, progress_label="cross_encoder:minilm_passages")
        minilm_scores = (q_vecs @ p_vecs.T).astype(np.float32)
        minilm_embed_sec = round(time.perf_counter() - t_embed, 2)
        del minilm, q_vecs, p_vecs

        from sentence_transformers import CrossEncoder

        cross_encoder = CrossEncoder(
            CROSS_ENCODER_MODEL,
            max_length=CE_MAX_LENGTH,
            device="cpu",
            local_files_only=True,
        )
        ce_scores, cand_counts, ce_score_sec = build_cross_encoder_scores(
            questions, ce_idx, uniq_texts, bm25_scores, minilm_scores, cross_encoder
        )
        del cross_encoder, minilm_scores

        ce_records = [open_records[i] for i in ce_idx]
        ce_anchors = [query_anchors[i] for i in ce_idx]
        arms["cross_encoder"] = BENCH.evaluate_pool_for_proposer(
            ce_scores, ce_records, ring_index, ce_anchors, bootstrap=True
        )
        arms["cross_encoder"]["params"] = {
            "modelId": CROSS_ENCODER_MODEL,
            "minilmModelId": MINILM_MODEL,
            "candidateK": CANDIDATE_K,
            "candidatePool": "union_top100_bm25_and_top100_minilm",
            "maxLength": CE_MAX_LENGTH,
            "batchSize": CE_BATCH_SIZE,
            "questionsScored": len(ce_idx),
            "sampleSeed": SEED if args.ce_sample else None,
            "meanCandidateCount": round(float(np.mean(cand_counts)), 3),
            "minCandidateCount": int(min(cand_counts)),
            "maxCandidateCount": int(max(cand_counts)),
            "minilmEmbedSec": minilm_embed_sec,
            "crossEncodeSec": ce_score_sec,
        }
        arms["cross_encoder"]["timingsSec"] = round(time.perf_counter() - t0, 2)
        print(
            f"  cross_encoder flat={arms['cross_encoder']['flat']['k10']['allHopsHitRate']:.4f} "
            f"rw={arms['cross_encoder']['ringWalk']['k10']['allHopsHitRate']:.4f} "
            f"({arms['cross_encoder']['timingsSec']}s, embed {minilm_embed_sec}s, "
            f"encode {ce_score_sec}s)",
            flush=True,
        )

    model_meta["cross_encoder"] = {"modelId": CROSS_ENCODER_MODEL, "maxLength": CE_MAX_LENGTH}

    receipt: dict[str, Any] = {
        "kind": "weft-openpool-strong-baselines-v1",
        "schemaVersion": 1,
        "seed": SEED,
        "torchThreads": args.torch_threads,
        "elapsedSec": round(time.perf_counter() - t_start, 2),
        "gates": {
            "cudaAvailable": bool(torch.cuda.is_available()),
            "zeroTextInReceipt": True,
            "zeroDevTuning": True,
        },
        "inputs": {
            "musiqueDev": {
                "path": str(args.musique_dev).replace("\\", "/"),
                "sha256": BENCH.sha256_file(args.musique_dev),
            },
            "questionCount": n_q,
            "distinctParagraphs": n_u,
            "scriptSha256": BENCH.sha256_file(Path(__file__).resolve()),
            "benchScriptSha256": BENCH.sha256_file(BENCH_PATH),
        },
        "models": model_meta,
        "arms": arms,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = args.out_dir / "receipt.json"
    receipt_sha = BENCH.write_receipt_json(receipt_path, receipt)
    report_path = args.out_dir / "REPORT.md"
    report_path.write_text(render_report(receipt, receipt_sha), encoding="utf-8", newline="\n")

    print(
        json.dumps(
            {
                "receipt": str(receipt_path).replace("\\", "/"),
                "receiptSha256": receipt_sha,
                "report": str(report_path).replace("\\", "/"),
                "elapsedSec": receipt["elapsedSec"],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
