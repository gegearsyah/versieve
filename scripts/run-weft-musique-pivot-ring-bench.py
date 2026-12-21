#!/usr/bin/env python3
"""Transfer the Stack Exchange pivot-witnessed ring arm to MuSiQue dev questions.

The Stack Exchange arm (scripts/run-weft-pivot-closure-bench.py) attaches every
non-question unit to its best question, compiles one concentric ring per question
with the question pinned first, seeds retrieval from the top dense cosine unit and
walks the ring through RingKnowledgeIndex. MuSiQue has no question unit inside the
corpus, so the query text becomes the pinned OPENING anchor of a per-query ring.
Everything else (attachment score, threshold, top-12 cap, witness rescue, concentric
compiler, ring index, dense seed) is the same rule.

Reuses run-weft-openpool-ringwalk-bench.py for the 21,100-passage open pool loader,
the all-hops / support recall metric and the local CPU encoder, and
run-weft-pivot-closure-bench.py for the compiler, ring index and lexical guard.

CPU only, no training, no downloads.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("HF_HOME", "D:/weft-models/huggingface")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import importlib.util
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

torch.set_num_threads(2)
assert not torch.cuda.is_available(), "CUDA must remain disabled."

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MUSIQUE_DEV = Path("D:/weft-v2-corpora/musique/musique_dev_eval.jsonl")
DEFAULT_COUNTERPART_DIR = Path("D:/weft-v2-corpora/musique/counterpart")
DEFAULT_OUT_DIR = ROOT / "results" / "weft-public-multihop-bench"
ENCODER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
KS = (5, 10)
ATTACH_THRESHOLD = 0.28
WITNESS_THRESHOLD = 0.52
RESCUE_THRESHOLD = 0.50
MAX_ATTACHED = 12
MAX_RESCUED = 2

ADAPTATION = (
    "MuSiQue has no question unit inside the corpus, therefore the query text is the "
    "pinned OPENING anchor of a per-query ring. Every passage is scored against the "
    "query with the Stack Exchange attachment score (dense cosine plus the anchor IDF "
    "bonus, threshold 0.28); the top 12 attach and the strongest attached witnesses "
    "with score at least 0.52 can rescue up to two further passages whose witness "
    "score is at least 0.50. Passages are CLOSING units. Authors and timestamps are "
    "unavailable, so the author term is unset and the temporal bonus is zero. Rings "
    "are compiled with the same concentric role rule and retrieved from the top dense "
    "cosine seed through the same ring knowledge index, then scored with the existing "
    "all-hops and support recall metric on the same 21,100-passage open pool."
)


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def load_passage_vectors(
    counterpart_dir: Path,
    uniq_texts: list[str],
    encoder: Any,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Reuse the cached MiniLM passage matrix when its row order can be recovered."""
    cache_path = (
        counterpart_dir
        / "vec-cache-sentence-transformers--all-MiniLM-L6-v2"
        / "musique-dev-corpus.fp16.npy"
    )
    corpus_path = counterpart_dir / "musique-dev-corpus.jsonl"
    if cache_path.is_file() and corpus_path.is_file():
        rows = [
            json.loads(line)
            for line in corpus_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        text_to_row = {str(r["text"]): i for i, r in enumerate(rows)}
        arr = np.load(cache_path)
        if arr.shape[0] == len(rows) and all(t in text_to_row for t in uniq_texts):
            order = [text_to_row[t] for t in uniq_texts]
            meta = {
                "source": "cache",
                "path": str(cache_path).replace("\\", "/"),
                "sha256": sha256_file(cache_path),
                "rows": int(arr.shape[0]),
            }
            return arr[order].astype(np.float32), meta
    vecs = encoder.embed(uniq_texts, progress_label="passages")
    return vecs, {"source": "encoded", "rows": int(vecs.shape[0])}


def shared_idf_into(
    anchor_set: set[str],
    candidate_ids: np.ndarray,
    cand_pos: np.ndarray,
    postings: dict[str, list[int]],
    idf: dict[str, float],
) -> np.ndarray:
    """Accumulate anchor IDF shared with each candidate passage."""
    shared = np.zeros(candidate_ids.size, dtype=np.float32)
    for anchor in anchor_set:
        ids = postings.get(anchor)
        if not ids:
            continue
        loc = cand_pos[ids]
        hit = loc >= 0
        if hit.any():
            shared[loc[hit]] += idf[anchor]
    return shared


def run(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.perf_counter()

    open_mod = load_module(
        "weft_openpool", ROOT / "scripts" / "run-weft-openpool-ringwalk-bench.py"
    )
    pivot_mod = load_module(
        "weft_pivot", ROOT / "scripts" / "run-weft-pivot-closure-bench.py"
    )
    torch.set_num_threads(args.torch_threads)

    corpus = open_mod.load_musique_open_corpus(args.musique_dev, args.counterpart_dir)
    all_questions = corpus["questions"]
    limit = len(all_questions) if args.question_limit <= 0 else min(
        args.question_limit, len(all_questions)
    )
    questions = all_questions[:limit]
    records = corpus["open_records"][:limit]
    uniq_texts = corpus["uniq_texts"]
    n_pass = len(uniq_texts)
    print(f"Loaded {len(all_questions)} questions, {n_pass} passages; using {limit}", flush=True)

    encoder = open_mod.CPUEncoder(
        ENCODER_NAME, pooling="mean", batch_size=32, max_length=256
    )
    q_vecs = encoder.embed(questions, progress_label="queries")
    vecs, vec_meta = load_passage_vectors(args.counterpart_dir, uniq_texts, encoder)
    print(f"Passage vectors: {vec_meta['source']}", flush=True)

    t_scores = time.perf_counter()
    sims = q_vecs @ vecs.T
    print(f"Dense score matrix {sims.shape} in {time.perf_counter() - t_scores:.1f}s", flush=True)

    t_anchors = time.perf_counter()
    passage_sets = [
        set(a["s2"]) | set(a["s1"])
        for a in map(open_mod.extract_technical_and_vault_anchors, uniq_texts)
    ]
    df: Counter[str] = Counter()
    for anchors in passage_sets:
        df.update(anchors)
    max_df = max(3, int(0.03 * n_pass))
    keep = {a for a, c in df.items() if 2 <= c <= max_df}
    idf = {a: math.log((n_pass + 1.0) / (df[a] + 0.5)) for a in keep}
    postings: dict[str, list[int]] = {a: [] for a in keep}
    for pid, anchors in enumerate(passage_sets):
        for anchor in anchors:
            if anchor in postings:
                postings[anchor].append(pid)
    query_sets = []
    for question in questions:
        ext = open_mod.extract_technical_and_vault_anchors(question)
        query_sets.append((set(ext["s2"]) | set(ext["s1"])) & keep)
    print(
        f"Anchors kept={len(keep)} extracted in {time.perf_counter() - t_anchors:.1f}s",
        flush=True,
    )

    flat_preds: dict[int, list[list[int]]] = {k: [] for k in KS}
    ring_preds: dict[int, list[list[int]]] = {k: [] for k in KS}
    max_k = max(KS)
    ring_sizes: list[int] = []
    rescued_total = 0
    q_vid = n_pass
    t_loop = time.perf_counter()

    for qi, question in enumerate(questions):
        shared = np.zeros(n_pass, dtype=np.float32)
        for anchor in query_sets[qi]:
            ids = postings.get(anchor)
            if ids:
                shared[ids] += idf[anchor]
        attachment = sims[qi] + np.minimum(0.32, 0.045 * shared)
        attached_mask = attachment >= ATTACH_THRESHOLD
        attached = np.nonzero(attached_mask)[0]
        if attached.size:
            order = np.argsort(-attachment[attached], kind="stable")
            attached_sorted = attached[order]
            attached_scores = attachment[attached_sorted]
            ring_members = attached_sorted[:MAX_ATTACHED].tolist()
            witness_ids = attached_sorted[attached_scores >= WITNESS_THRESHOLD]
            witness_scores = attached_scores[attached_scores >= WITNESS_THRESHOLD]
        else:
            ring_members, witness_ids, witness_scores = [], np.array([], dtype=np.int64), np.array([], dtype=np.float32)

        unassigned = np.nonzero(~attached_mask)[0]
        rescued: list[tuple[int, float]] = []
        if witness_ids.size and unassigned.size:
            cos_wu = vecs[witness_ids] @ vecs.T
            max_cos = cos_wu.max(axis=0)
            candidates = unassigned[max_cos[unassigned] >= 0.18]
            if candidates.size:
                cand_pos = np.full(n_pass, -1, dtype=np.int32)
                cand_pos[candidates] = np.arange(candidates.size, dtype=np.int32)
                cand_scores = np.full(candidates.size, -1e9, dtype=np.float32)
                for wi, wid in enumerate(witness_ids):
                    shared_c = shared_idf_into(
                        passage_sets[int(wid)] & keep,
                        candidates,
                        cand_pos,
                        postings,
                        idf,
                    )
                    score_c = cos_wu[wi, candidates] + np.minimum(0.32, 0.05 * shared_c)
                    better = score_c > cand_scores
                    cand_scores[better] = score_c[better]
                for local in np.nonzero(cand_scores >= RESCUE_THRESHOLD)[0]:
                    pid = int(candidates[local])
                    if (
                        pivot_mod.lexical_inversion_and_swap_penalty(
                            question, uniq_texts[pid]
                        )
                        < 0.15
                    ):
                        rescued.append((pid, float(cand_scores[local])))
                rescued.sort(key=lambda item: -item[1])
                rescued = rescued[:MAX_RESCUED]

        score_by_passage = {int(u): float(attachment[u]) for u in ring_members}
        score_by_passage.update({u: s for u, s in rescued})
        members = [q_vid] + list(ring_members) + [u for u, _ in rescued]
        ring_sizes.append(len(members) - 1)
        rescued_total += len(rescued)

        if len(members) > 1:
            roles = {q_vid: "OPENING"}
            tok_sets = {q_vid: set(pivot_mod.tokenize(question))}
            for u in members[1:]:
                roles[u] = "CLOSING"
                tok_sets[u] = set(pivot_mod.tokenize(uniq_texts[u]))
            pair_scores: dict[tuple[int, int], float] = {}
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    a, b = members[i], members[j]
                    if a == q_vid:
                        value = score_by_passage[b]
                    else:
                        value = max(0.30, float(vecs[a] @ vecs[b]))
                    pair_scores[(a, b)] = min(1.0, value)
            ring, pivot_id = pivot_mod.compile_role_concentric_ring(
                members, pair_scores, roles, {}, tok_sets
            )
            assert sorted(ring) == sorted(members)
        else:
            ring, pivot_id = [], -1

        dense_order = open_mod.top_k_indices(sims[qi], max_k + 2)
        for k in KS:
            flat_preds[k].append(dense_order[:k])
            if ring:
                index = pivot_mod.RingKnowledgeIndex()
                index.add_ring(ring, pivot_id)
                picked, _ = index.retrieve(int(dense_order[0]), k + 1, dense_order)
                pred = [u for u in picked if u != q_vid][:k]
                for u in dense_order:
                    if len(pred) >= k:
                        break
                    if u not in pred:
                        pred.append(u)
            else:
                pred = dense_order[:k]
            ring_preds[k].append(pred)

        if (qi + 1) % 200 == 0:
            print(f"  {qi + 1}/{limit} queries", flush=True)

    elapsed_loop = time.perf_counter() - t_loop
    flat_metrics, _, _ = open_mod.eval_retrieval_metrics(records, flat_preds)
    ring_metrics, _, _ = open_mod.eval_retrieval_metrics(records, ring_preds)
    elapsed = time.perf_counter() - t_start

    receipt = {
        "kind": "weft-musique-pivot-ring-bench",
        "schemaVersion": 1,
        "encoder": ENCODER_NAME,
        "device": "cpu",
        "inputs": {
            "musiqueDev": {
                "path": str(args.musique_dev).replace("\\", "/"),
                "sha256": sha256_file(args.musique_dev),
            },
            "questionCount": limit,
            "distinctParagraphs": n_pass,
            "passageEmbedding": vec_meta,
            "driverSha256": sha256_file(Path(__file__)),
        },
        "kValues": list(KS),
        "flatCosine": flat_metrics,
        "pivotRing": ring_metrics,
        "adaptation": ADAPTATION,
        "noTrainingOnMuSiQue": True,
        "zeroDevTuning": True,
        "pivotRingSizes": {
            "count": len(ring_sizes),
            "size4Plus": sum(1 for s in ring_sizes if s >= 4),
            "sizeMax": max(ring_sizes) if ring_sizes else 0,
            "rescuedPassages": rescued_total,
        },
        "elapsedSec": round(elapsed, 2),
        "elapsedLoopSec": round(elapsed_loop, 2),
        "torchThreads": args.torch_threads,
        "cudaInitialised": bool(torch.cuda.is_initialized()),
    }

    for arm in ("flatCosine", "pivotRing"):
        for k in KS:
            cell = receipt[arm][f"k{k}"]
            for key in ("supportRecall", "allHopsHitRate"):
                assert 0.0 <= cell[key] <= 1.0, f"{arm} k{k} {key} out of range"
    assert not receipt["cudaInitialised"], "CUDA was initialised during the run"
    assert not torch.cuda.is_initialized(), "CUDA was initialised during the run"
    pivot_mod.assert_no_text_leak(receipt)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"receipt-musique-pivot-ring-q{limit}.json"
    out_path.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote {out_path} in {elapsed:.1f}s", flush=True)
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Pivot-witnessed ring arm on MuSiQue dev (CPU only)"
    )
    ap.add_argument("--musique-dev", type=Path, default=DEFAULT_MUSIQUE_DEV)
    ap.add_argument("--counterpart-dir", type=Path, default=DEFAULT_COUNTERPART_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--question-limit", type=int, default=0)
    ap.add_argument("--torch-threads", type=int, default=2)
    args = ap.parse_args()
    assert args.torch_threads <= 2, "Use at most two torch threads."
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
