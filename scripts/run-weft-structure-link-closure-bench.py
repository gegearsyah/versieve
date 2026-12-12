#!/usr/bin/env python3
"""Structure-link closure bench on a document corpus (CPU only, no training).

Question: does the ring group and retrieve from ordinary documents better than
plain methods when the provenance slot carries "same document" links instead of
reply chains? See docs/2026-12-09-spec-structure-link-closure-bench.md and
issue #100.

Corpora: contracts (CUAD, the issue #100 primary test) and peps (PEP sections
linked by header-declared Superseded-By / Supersedes / Requires links, step 4 of
docs/2026-12-11-spec-ring-readiness-wave.md).

Arms: B1 flat cosine top-4, B2 Okapi BM25 top-4, B3 average-linkage clustering
(threshold tuned on even-index documents), B4 ring strict-only, B5 ring strict
plus same-document provenance links. Measures: over-merge, recall@4 on
header-declared / same-category neighbours, build time.

Usage: python scripts/run-weft-structure-link-closure-bench.py --corpus contracts|peps
"""

from __future__ import annotations

import os

os.environ["HF_HOME"] = "D:/weft-models/huggingface"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")

import argparse
import bisect
import hashlib
import importlib.util
import json
import re
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASET = Path("D:/weft-v2-corpora/raw/cuad/CUAD_v1/CUAD_v1.json")
DATASET_SHA = "ed0b77d85bdf4014d7495800e8e4a70565b48ee6f8a2e5dca9cf8655dbf10eae"
PEPS_CORPUS = Path("D:/weft-v2-corpora/peps")
CUAD_OUT_DIR = ROOT / "results" / "weft-structure-link-closure-bench"
PEPS_OUT_DIR = ROOT / "results" / "weft-pep-structure-link-closure-bench"
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
WORKER = ROOT / "scripts" / "weft-structure-link-engine-worker.mjs"
CATEGORY_RE = re.compile(r'"([^"]+)"')
BLANK_RE = re.compile(r"\n[ \t]*\n")
DEFAULT_TAUS = {"tauPivot": 0.60, "tauLatch": 0.34, "tauCore": 0.56}
PASSAGE_CHARS = 1200
TOP_K = 20
QUERY_K = 4
Corpus = dict  # texts, docOf, byDoc, docCount, dataset, makeQueries, outDir, dataSummary, unitWord, docWord


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_passages(ctx: str) -> list[tuple[int, int]]:
    """Blank-line split, then merge consecutive pieces to about PASSAGE_CHARS."""
    pieces: list[tuple[int, str]] = []
    start = 0
    for m in BLANK_RE.finditer(ctx):
        piece = ctx[start : m.start()]
        if piece.strip():
            pieces.append((start, piece))
        start = m.end()
    tail = ctx[start:]
    if tail.strip():
        pieces.append((start, tail))

    spans: list[tuple[int, int]] = []
    cur_start: int | None = None
    cur_end = 0
    cur_len = 0
    for s, piece in pieces:
        if cur_start is not None and cur_len + len(piece) > PASSAGE_CHARS:
            spans.append((cur_start, cur_end))
            cur_start, cur_len = None, 0
        if cur_start is None:
            cur_start = s
        cur_end = s + len(piece)
        cur_len += len(piece)
    if cur_start is not None:
        spans.append((cur_start, cur_end))
    return spans


def build_corpus(data: list[dict]) -> tuple[list[str], np.ndarray, dict[int, list[int]], dict[int, dict[str, set[int]]]]:
    texts: list[str] = []
    contract_of: list[int] = []
    by_contract: dict[int, list[int]] = defaultdict(list)
    labels: dict[int, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))

    for c_idx, contract in enumerate(data):
        ctx = "\n\n".join(p.get("context", "") for p in contract.get("paragraphs", []))
        spans = split_passages(ctx)
        starts = [s for s, _ in spans]
        global_ids: list[int] = []
        for s, e in spans:
            gi = len(texts)
            texts.append(ctx[s:e])
            contract_of.append(c_idx)
            by_contract[c_idx].append(gi)
            global_ids.append(gi)

        for para in contract.get("paragraphs", []):
            for qa in para.get("qas", []):
                cats = CATEGORY_RE.findall(qa.get("question", ""))
                if not cats:
                    continue
                cat = cats[-1]
                for ans in qa.get("answers", []):
                    a_start = ans.get("answer_start", -1)
                    if not isinstance(a_start, int) or a_start < 0:
                        continue
                    p_idx = bisect.bisect_right(starts, a_start) - 1
                    if p_idx < 0 or not (spans[p_idx][0] <= a_start < spans[p_idx][1]):
                        continue
                    labels[c_idx][cat].add(global_ids[p_idx])

    return texts, np.asarray(contract_of, dtype=np.int32), by_contract, labels


def global_topk(vecs: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(vecs)
    kk = min(k, n - 1)
    top_idx = np.zeros((n, kk), dtype=np.int32)
    top_score = np.zeros((n, kk), dtype=np.float32)
    for s in range(0, n, 512):
        e = min(n, s + 512)
        sims = vecs[s:e] @ vecs.T
        rows = np.arange(e - s)
        sims[rows, s + rows] = -2.0
        part = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]
        part_scores = np.take_along_axis(sims, part, axis=1)
        order = np.argsort(-part_scores, axis=1, kind="stable")
        top_idx[s:e] = np.take_along_axis(part, order, axis=1)
        top_score[s:e] = np.take_along_axis(part_scores, order, axis=1)
    return top_idx, top_score


def run_worker(payload: dict, tmpdir: Path, tag: str) -> tuple[dict, float]:
    in_path = tmpdir / f"{tag}.in.json"
    out_path = tmpdir / f"{tag}.out.json"
    in_path.write_text(json.dumps(payload), encoding="utf-8")
    t0 = time.perf_counter()
    subprocess.run(["node", str(WORKER), str(in_path), str(out_path)], check=True)
    elapsed = time.perf_counter() - t0
    return json.loads(out_path.read_text(encoding="utf-8")), elapsed


def contract_queries(contracts: list[int], labels: dict[int, dict[str, set[int]]]) -> list[tuple[int, frozenset[int]]]:
    queries: list[tuple[int, frozenset[int]]] = []
    for c in contracts:
        for members in labels.get(c, {}).values():
            if len(members) < 2:
                continue
            for q in sorted(members):
                others = frozenset(members - {q})
                if others:
                    queries.append((q, others))
    return queries


def link_queries(
    pairs: set[tuple[int, int]],
    docs: set[int],
    doc_of: np.ndarray,
    by_doc: dict[int, list[int]],
) -> list[tuple[int, frozenset[int]]]:
    """For each header-declared link, every section of either side queries the other side."""
    queries: list[tuple[int, frozenset[int]]] = []
    for a, b in sorted(pairs):
        for u in by_doc[a]:
            if int(doc_of[u]) in docs:
                queries.append((u, frozenset(by_doc[b])))
        for v in by_doc[b]:
            if int(doc_of[v]) in docs:
                queries.append((v, frozenset(by_doc[a])))
    return queries


def load_contracts_corpus() -> Corpus:
    assert sha256_file(DATASET) == DATASET_SHA, "CUAD dataset hash mismatch"
    data = json.loads(DATASET.read_text(encoding="utf-8"))["data"]
    assert len(data) == 510
    texts, doc_of, by_doc, labels = build_corpus(data)
    n_labelled = sum(len(cats) for cats in labels.values())
    return {
        "name": "contracts",
        "texts": texts,
        "docOf": doc_of,
        "byDoc": by_doc,
        "docCount": len(data),
        "dataset": {"path": str(DATASET), "sha256": DATASET_SHA, "contracts": len(data), "passages": len(texts)},
        "makeQueries": lambda docs: contract_queries(docs, labels),
        "outDir": CUAD_OUT_DIR,
        "reportHead": f"CPU only, encoder `{ENCODER}`, dataset SHA-256 `{DATASET_SHA}`.",
        "reportLabel": "CUAD",
        "queryLine": "odd-index contracts",
        "dataSummary": f"contracts={len(data)} passages={len(texts)} contract_categories={n_labelled}",
        "unitWord": "Passages",
        "docWord": "contracts",
        "docWord1": "contract",
    }


def load_peps_corpus() -> Corpus:
    assert PEPS_CORPUS.is_dir(), "build the PEP corpus first: python scripts/build-weft-pep-corpus.py"
    units = [json.loads(line) for line in (PEPS_CORPUS / "units.jsonl").read_text(encoding="utf-8").splitlines() if line]
    links = [json.loads(line) for line in (PEPS_CORPUS / "links.jsonl").read_text(encoding="utf-8").splitlines() if line]
    build_receipt = json.loads((PEPS_CORPUS / "receipt.json").read_text(encoding="utf-8"))
    assert build_receipt.get("kind") == "weft-pep-corpus", "unexpected corpus receipt kind"

    peps = sorted({u["pep"] for u in units})
    doc_index = {p: i for i, p in enumerate(peps)}
    by_pep: dict[int, list[str]] = defaultdict(list)
    for u in units:
        by_pep[u["pep"]].append(u["text"])
    assert len(units) == sum(len(v) for v in by_pep.values()), "unit count differs from sections in units.jsonl"

    texts: list[str] = []
    doc_of: list[int] = []
    by_doc: dict[int, list[int]] = defaultdict(list)
    for p in peps:
        d = doc_index[p]
        for text in by_pep[p]:
            gi = len(texts)
            texts.append(text)
            doc_of.append(d)
            by_doc[d].append(gi)

    pairs: set[tuple[int, int]] = set()
    for l in links:
        a, b = doc_index.get(l["source"]), doc_index.get(l["target"])
        assert a is not None and b is not None and a != b, (
            f"declared link {l['source']}->{l['target']} does not point at two corpus PEPs"
        )
        pairs.add((min(a, b), max(a, b)))
    links_by_type: dict[str, int] = defaultdict(int)
    for l in links:
        links_by_type["%s" % l["type"]] += 1

    return {
        "name": "peps",
        "texts": texts,
        "docOf": np.asarray(doc_of, dtype=np.int32),
        "byDoc": by_doc,
        "docCount": len(peps),
        "dataset": {
            "path": str(PEPS_CORPUS),
            "buildReceiptSha256": sha256_file(PEPS_CORPUS / "receipt.json"),
            "sourceCommit": build_receipt["source"]["commit"],
            "peps": build_receipt["peps"],
            "units": len(units),
            "linksDeclared": dict(links_by_type),
            "goldPairs": len(pairs),
        },
        "makeQueries": lambda docs: link_queries(pairs, set(docs), doc_of, by_doc),
        "outDir": PEPS_OUT_DIR,
        "reportHead": f"CPU only, encoder `{ENCODER}`, corpus receipt SHA-256 `{sha256_file(PEPS_CORPUS / 'receipt.json')}`.",
        "reportLabel": "PEP documents",
        "queryLine": "odd-index PEPs",
        "dataSummary": f"peps={len(peps)} sections={len(texts)} links={dict(links_by_type)}",
        "unitWord": "Sections",
        "docWord": "PEPs",
        "docWord1": "PEP",
    }


def evaluate(queries: list[tuple[int, frozenset[int]]], top4_fn) -> dict[str, Any]:
    recall: list[float] = []
    hits = 0
    possible = 0
    for q, others in queries:
        got = top4_fn(q)
        h = len(set(got) & others)
        hits += h
        possible += len(others)
        recall.append(h / len(others))
    return {
        "meanRecallAt4": float(np.mean(recall)) if recall else 0.0,
        "queries": len(queries),
        "hits": int(hits),
        "possibleNeighbours": int(possible),
    }


def over_merge(cluster_lists: list[list[int]], doc_of: np.ndarray, keep: set[int], doc_sizes: dict[int, int]) -> dict[str, Any]:
    sizes: list[int] = []
    best: dict[int, int] = defaultdict(int)
    for cl in cluster_lists:
        members = [u for u in cl if int(doc_of[u]) in keep]
        if not members:
            continue
        sizes.append(len(members))
        per: dict[int, int] = defaultdict(int)
        for u in members:
            per[int(doc_of[u])] += 1
        for d, v in per.items():
            if v > best[d]:
                best[d] = v
    shares = [best[d] / doc_sizes[d] for d in keep if doc_sizes.get(d, 0) > 0]
    return {
        "clusters": len(sizes),
        "meanSize": float(np.mean(sizes)) if sizes else 0.0,
        "maxSize": int(max(sizes)) if sizes else 0,
        "meanLargestClusterShare": float(np.mean(shares)) if shares else 0.0,
    }


def cluster_docs(doc_ids: list[int], by_doc: dict[int, list[int]], pdist_by_doc: dict[int, np.ndarray], threshold: float) -> dict[int, int]:
    from scipy.cluster.hierarchy import fcluster, linkage

    out: dict[int, int] = {}
    for d in doc_ids:
        idxs = by_doc[d]
        if len(idxs) == 1:
            out[idxs[0]] = 0
            continue
        z = linkage(pdist_by_doc[d], method="average")
        lab = fcluster(z, t=threshold, criterion="distance")
        for k, gi in enumerate(idxs):
            out[gi] = int(lab[k])
    return out


def b3_threshold(
    even_docs: list[int],
    even_queries: list[tuple[int, frozenset[int]]],
    by_doc: dict[int, list[int]],
    pdist_by_doc: dict[int, np.ndarray],
    top_idx: np.ndarray,
    cos,
    doc_of: np.ndarray,
) -> tuple[float, float]:
    t0 = time.perf_counter()
    grid = np.round(np.arange(0.20, 0.9801, 0.02), 2)
    best_t, best_score = float(grid[0]), -1.0
    for t in grid:
        labels = cluster_docs(even_docs, by_doc, pdist_by_doc, float(t))

        def top4(q: int, labels=labels) -> list[int]:
            d = int(doc_of[q])
            mates = [j for j in by_doc[d] if j != q and labels.get(j) == labels.get(q)]
            mates.sort(key=lambda j: -cos(q, j))
            picked = mates[:QUERY_K]
            if len(picked) < QUERY_K:
                for j in top_idx[q]:
                    j = int(j)
                    if len(picked) >= QUERY_K:
                        break
                    if j != q and j not in picked:
                        picked.append(j)
            return picked

        score = evaluate(even_queries, top4)["meanRecallAt4"]
        if score > best_score + 1e-12:
            best_score, best_t = score, float(t)
    return best_t, time.perf_counter() - t0


def bootstrap_ci(diffs: np.ndarray, seed: int = 20261203, n: int = 2000) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return {
        "meanDiff": float(diffs.mean()),
        "ci95Low": float(np.percentile(means, 2.5)),
        "ci95High": float(np.percentile(means, 97.5)),
        "resamples": n,
        "seed": seed,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Structure-link closure bench (CUAD or PEPs, CPU only)")
    ap.add_argument("--corpus", choices=("contracts", "peps"), default="contracts")
    ap.add_argument("--out-dir", type=Path, default=None, help="override output directory (verification runs)")
    args = ap.parse_args()
    corpus = load_contracts_corpus() if args.corpus == "contracts" else load_peps_corpus()
    out_dir = args.out_dir or corpus["outDir"]

    bench = load_module("weft_pivot_closure_bench", ROOT / "scripts" / "run-weft-pivot-closure-bench.py")
    import torch

    assert torch.cuda.is_available() is False, "CUDA must not be available"

    texts = corpus["texts"]
    doc_of = corpus["docOf"]
    by_doc = corpus["byDoc"]
    n = len(texts)
    doc_count = corpus["docCount"]
    print(f"[data] {corpus['dataSummary']}", flush=True)

    tmp_ctx = tempfile.TemporaryDirectory(prefix="weft-slcb-")
    tmpdir = Path(tmp_ctx.name)

    t_embed = time.perf_counter()
    vecs = bench.embed_texts_cpu(ENCODER, texts, tmpdir / "passage-emb.npy")
    vecs = np.ascontiguousarray(vecs, dtype=np.float32)
    embed_sec = time.perf_counter() - t_embed
    assert vecs.shape == (n, 384)
    print(f"[embed] {embed_sec:.1f}s device=cpu", flush=True)

    # --- candidate pairs: same-document pairs + global top-20 per passage ---
    t0 = time.perf_counter()
    top_idx, top_score = global_topk(vecs, TOP_K)
    flat_build_sec = time.perf_counter() - t0

    pair_score: dict[tuple[int, int], float] = {}
    for d, idxs in by_doc.items():
        sub = vecs[idxs] @ vecs[idxs].T
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                pair_score[(idxs[a], idxs[b])] = float(sub[a, b])
    for i in range(n):
        for j, sc in zip(top_idx[i], top_score[i]):
            a, b = (i, int(j)) if i < int(j) else (int(j), i)
            prev = pair_score.get((a, b))
            if prev is None or sc > prev:
                pair_score[(a, b)] = float(sc)

    keys = sorted(pair_score)
    pair_list = [[i, j, pair_score[(i, j)]] for i, j in keys]
    provenance = [[i, j] for i, j in keys if doc_of[i] == doc_of[j]]

    pos_in_doc: dict[int, int] = {}
    for d, idxs in by_doc.items():
        for p, gi in enumerate(idxs):
            pos_in_doc[gi] = p
    unit_ids = [f"{int(doc_of[i])}:{pos_in_doc[i]}" for i in range(n)]
    id_to_global = {u: i for i, u in enumerate(unit_ids)}
    assert len(id_to_global) == n

    def cos(a: int, b: int) -> float:
        return pair_score.get((a, b) if a < b else (b, a), 0.0)

    print(f"[pairs] candidate={len(pair_list)} provenance={len(provenance)}", flush=True)

    # --- thresholds ---
    best = top_score[:, 0].astype(np.float64)
    p90 = float(np.percentile(best, 90))
    threshold_sets = {
        "default": dict(DEFAULT_TAUS),
        "percentile": {"tauPivot": p90, "tauLatch": 0.57 * p90, "tauCore": p90},
    }
    cosine_dist = {
        "min": float(best.min()),
        "p10": float(np.percentile(best, 10)),
        "p50": float(np.percentile(best, 50)),
        "p90": p90,
        "p99": float(np.percentile(best, 99)),
        "max": float(best.max()),
    }

    # --- query set: odd-index documents, same construction for every arm ---
    odd_docs = [d for d in range(doc_count) if d % 2 == 1]
    even_docs = [d for d in range(doc_count) if d % 2 == 0]
    odd_set = set(odd_docs)
    queries = corpus["makeQueries"](odd_docs)
    even_queries = corpus["makeQueries"](even_docs)
    unique_q = sorted({q for q, _ in queries})
    q_count = len(queries)
    print(f"[queries] eval={q_count} unique_passages={len(unique_q)} even_tuning={len(even_queries)}", flush=True)

    doc_sizes = {d: len(idxs) for d, idxs in by_doc.items()}
    flat_rank = {q: [int(j) for j in top_idx[q][:8]] for q in unique_q}

    # --- B1 flat cosine top-4 ---
    b1 = evaluate(queries, lambda q: [int(j) for j in top_idx[q][:QUERY_K]])

    # --- B2 Okapi BM25 top-4 ---
    t0 = time.perf_counter()
    bm25 = bench.OkapiBM25Index(texts, k1=1.5, b=0.75)
    bm25_build_sec = time.perf_counter() - t0
    bm25_top: dict[int, list[int]] = {}
    for q in unique_q:
        scores = bm25.score_query(texts[q])
        scores[q] = -np.inf
        top = np.argpartition(-scores, QUERY_K - 1)[:QUERY_K]
        top = top[np.argsort(-scores[top], kind="stable")]
        bm25_top[q] = [int(j) for j in top]
    b2 = evaluate(queries, lambda q: bm25_top[q])

    # --- B3 average linkage, threshold tuned on even documents ---
    from scipy.spatial.distance import pdist

    pdist_by_doc = {d: pdist(vecs[idxs], metric="cosine") for d, idxs in by_doc.items() if len(idxs) > 1}
    b3_thr, b3_tune_sec = b3_threshold(even_docs, even_queries, by_doc, pdist_by_doc, top_idx, cos, doc_of)
    t0 = time.perf_counter()
    b3_labels = cluster_docs(odd_docs, by_doc, pdist_by_doc, b3_thr)
    b3_build_sec = b3_tune_sec + (time.perf_counter() - t0)

    def b3_top4(q: int) -> list[int]:
        d = int(doc_of[q])
        mates = [j for j in by_doc[d] if j != q and b3_labels.get(j) == b3_labels.get(q)]
        mates.sort(key=lambda j: -cos(q, j))
        picked = mates[:QUERY_K]
        if len(picked) < QUERY_K:
            for j in flat_rank[q]:
                if len(picked) >= QUERY_K:
                    break
                if j != q and j not in picked:
                    picked.append(j)
        return picked

    b3 = evaluate(queries, b3_top4)
    b3_clusters: list[list[int]] = []
    for d in odd_docs:
        groups: dict[int, list[int]] = defaultdict(list)
        for gi in by_doc[d]:
            groups[b3_labels[gi]].append(gi)
        b3_clusters.extend(groups.values())
    assert sorted(i for c in b3_clusters for i in c) == sorted(i for d in odd_docs for i in by_doc[d]), (
        "B3 clusters lost units"
    )
    b3_over = over_merge(b3_clusters, doc_of, odd_set, doc_sizes)
    print(f"[B3] threshold={b3_thr} recall={b3['meanRecallAt4']:.4f}", flush=True)

    # --- B4 / B5 engine arms per threshold set ---
    seeds = [[unit_ids[q], QUERY_K, [unit_ids[j] for j in flat_rank[q]]] for q in unique_q]
    arms: dict[str, dict[str, Any]] = {
        "B1_flat": {}, "B2_bm25": {}, "B3_average_linkage": {}, "B4_strict_only": {}, "B5_strict_plus_links": {},
    }
    paired: dict[str, Any] = {}

    for set_name, taus in threshold_sets.items():
        b4_out, b4_sec = run_worker({
            "mode": "cluster", "unitIds": unit_ids, "pairScores": pair_list, "provenance": None, **taus,
        }, tmpdir, f"b4-{set_name}")
        b5_out, b5_sec = run_worker({
            "mode": "cluster", "unitIds": unit_ids, "pairScores": pair_list, "provenance": provenance, **taus,
        }, tmpdir, f"b5-{set_name}")

        b4_clusters = [[id_to_global[u] for u in cl] for cl in b4_out["clusters"]]
        b5_clusters = [[id_to_global[u] for u in cl] for cl in b5_out["clusters"]]
        assert sorted(i for c in b4_clusters for i in c) == list(range(n)), "B4 partition lost units"
        assert sorted(i for c in b5_clusters for i in c) == list(range(n)), "B5 partition lost units"

        ret4, _ = run_worker({"mode": "retrieve", "rings": b4_out["rings"], "seeds": seeds}, tmpdir, f"ret4-{set_name}")
        ret5, _ = run_worker({"mode": "retrieve", "rings": b5_out["rings"], "seeds": seeds}, tmpdir, f"ret5-{set_name}")
        map4 = {q: [id_to_global[u] for u in sel if u != unit_ids[q]][:QUERY_K]
                for q, sel in zip(unique_q, ret4["retrieval"])}
        map5 = {q: [id_to_global[u] for u in sel if u != unit_ids[q]][:QUERY_K]
                for q, sel in zip(unique_q, ret5["retrieval"])}

        b4 = evaluate(queries, lambda q: map4[q])
        b5 = evaluate(queries, lambda q: map5[q])
        assert b1["queries"] == b2["queries"] == b3["queries"] == b4["queries"] == b5["queries"], "query count differs by arm"

        diffs = np.array([
            (len(set(map5[q]) & others) - len(set(map4[q]) & others)) / len(others)
            for q, others in queries
        ])
        paired[set_name] = bootstrap_ci(diffs)
        print(f"[{set_name}] B4 recall={b4['meanRecallAt4']:.4f} B5 recall={b5['meanRecallAt4']:.4f}", flush=True)

        for name, block, sec in (
            ("B4_strict_only", b4, b4_sec),
            ("B5_strict_plus_links", b5, b5_sec),
        ):
            arms[name][set_name] = {
                "overMerge": over_merge(
                    b4_clusters if name == "B4_strict_only" else b5_clusters,
                    doc_of, odd_set, doc_sizes,
                ),
                "recallAt4": block,
                "buildSeconds": round(sec, 3),
            }

    b1_block = {"overMerge": None, "recallAt4": b1, "buildSeconds": round(flat_build_sec, 3)}
    b2_block = {"overMerge": None, "recallAt4": b2, "buildSeconds": round(bm25_build_sec, 3)}
    b3_block = {"overMerge": b3_over, "recallAt4": b3, "buildSeconds": round(b3_build_sec, 3)}
    for set_name in threshold_sets:
        arms["B1_flat"][set_name] = b1_block
        arms["B2_bm25"][set_name] = b2_block
        arms["B3_average_linkage"][set_name] = b3_block

    assert b1["queries"] == q_count
    assert torch.cuda.is_available() is False

    receipt = {
        "kind": "weft-structure-link-closure-bench",
        "dataset": corpus["dataset"],
        "encoder": ENCODER,
        "device": "cpu",
        "cudaInitialised": False,
        "noTrainingUsed": True,
        "thresholdSets": threshold_sets,
        "thresholdSetNote": f"B1/B2/B3 do not consume engine thresholds; B3 threshold is tuned on even-index {corpus['docWord']} only.",
        "b3TunedThreshold": b3_thr,
        "cosineBestNeighbourDistribution": cosine_dist,
        "measure2": {"evaluationContracts": "odd index", "queries": q_count, "k": QUERY_K},
        "arms": arms,
        "pairedB5MinusB4": paired,
        "engineSettings": {
            "maxClusterSize": 24, "maxTrapPenalty": 0.15, "hubClearanceMargin": 0.08,
            "retrieval": "RingKnowledgeIndex.retrieve(seedId,4,flatTop8); query removed before scoring",
        },
        "fallbacks": ["none: RingKnowledgeIndex was driven through compileConcentricRingAssembly rings"],
        "embedSeconds": round(embed_sec, 3),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    assert not any(out_dir.iterdir()), f"output directory {out_dir} is not empty; refusing to overwrite"
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def row(name: str, s: str) -> str:
        a = arms[name][s]
        r = a["recallAt4"]
        if a["overMerge"] is None:
            return f"| {name} | n/a | n/a | n/a | n/a | {r['meanRecallAt4']:.4f} | {r['queries']} | {a['buildSeconds']:.1f} |"
        o = a["overMerge"]
        return (f"| {name} | {o['clusters']} | {o['meanSize']:.2f} | {o['maxSize']} | "
                f"{o['meanLargestClusterShare']:.4f} | {r['meanRecallAt4']:.4f} | {r['queries']} | {a['buildSeconds']:.1f} |")

    def table(s: str) -> str:
        head = ("| Arm | Clusters | Mean size | Max size | Mean largest-cluster share | Recall@4 | Queries | Build s |\n"
                "|---|---|---|---|---|---|---|---|")
        return head + "\n" + "\n".join(row(nm, s) for nm in arms)

    pd_ = paired["default"]
    pp = paired["percentile"]
    b3d = arms["B3_average_linkage"]["default"]["recallAt4"]["meanRecallAt4"]
    b4d = arms["B4_strict_only"]["default"]["recallAt4"]["meanRecallAt4"]
    b5d = arms["B5_strict_plus_links"]["default"]["recallAt4"]["meanRecallAt4"]
    b1d = b1["meanRecallAt4"]
    o5 = arms["B5_strict_plus_links"]["default"]["overMerge"]
    o4 = arms["B4_strict_only"]["default"]["overMerge"]
    b5_no_worse_merge = (o5["maxSize"] <= o4["maxSize"]
                         and o5["meanLargestClusterShare"] <= o4["meanLargestClusterShare"])
    b5_eq_b4 = pd_["ci95Low"] <= 0.0 <= pd_["ci95High"]
    if b5d > b4d and b5d > b3d and b5_no_worse_merge:
        outcome = "Ring generalist off-thread: B5 beats B4 and B3 on recall@4 without worse over-merge."
    elif b5d > b4d and not b5d > b3d:
        outcome = "Unclear: B5 beats B4 but not B3."
    elif not b5d > b4d and b5_eq_b4:
        outcome = "Ring is a forum feature: B5 equals B4."
    else:
        outcome = "B5 trails B4 on recall@4; reported as measured. No decision-rule outcome."

    lines = [
        f"1. Paired recall@4, B5 minus B4: {pd_['meanDiff']:+.4f} [{pd_['ci95Low']:+.4f}, {pd_['ci95High']:+.4f}] "
        f"at default and {pp['meanDiff']:+.4f} [{pp['ci95Low']:+.4f}, {pp['ci95High']:+.4f}] at the percentile set.",
        f"2. Mean recall@4 at default: B1 {b1d:.4f}, B2 {b2['meanRecallAt4']:.4f}, B3 {b3d:.4f}, B4 {b4d:.4f}, B5 {b5d:.4f}.",
        f"3. B5 minus B3 at default is {b5d - b3d:+.4f}; B5 minus B1 is {b5d - b1d:+.4f}.",
        f"4. Over-merge at default: B5 has {o5['clusters']} clusters, max size {o5['maxSize']}, mean largest-cluster share "
        f"{o5['meanLargestClusterShare']:.4f}; B4 has {o4['clusters']} clusters, max size {o4['maxSize']}, share "
        f"{o4['meanLargestClusterShare']:.4f}.",
        f"5. Build seconds at default: B1 {b1_block['buildSeconds']:.1f}, B2 {b2_block['buildSeconds']:.1f}, "
        f"B3 {b3_block['buildSeconds']:.1f}, B4 {arms['B4_strict_only']['default']['buildSeconds']:.1f}, "
        f"B5 {arms['B5_strict_plus_links']['default']['buildSeconds']:.1f}; embedding {embed_sec:.1f}.",
    ]
    decision = "" if corpus["name"] != "peps" else f"Decision rule (issue #100) outcome: {outcome}\n\n"

    report = f"""# Structure-link closure bench ({corpus['reportLabel']})

{corpus['reportHead']}
{corpus['unitWord']}: {n} from {doc_count} {corpus['docWord']}. Query set: {corpus['queryLine']}, {q_count} queries, same for every arm.
B5/B4 engine retrieval returns 4 ids including the query, which is removed before scoring, so B4/B5 score over at most 3 slots while B1/B2/B3 score over 4.

## Default thresholds (tauPivot {threshold_sets['default']['tauPivot']}, tauLatch {threshold_sets['default']['tauLatch']}, tauCore {threshold_sets['default']['tauCore']})

{table('default')}

## Percentile thresholds (tauPivot = tauCore = {p90:.4f}, tauLatch = {threshold_sets['percentile']['tauLatch']:.4f})

{table('percentile')}

## What the numbers show

{decision}{chr(10).join(lines)}
"""
    (out_dir / "REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({"receipt": str(out_dir / "receipt.json"), "report": str(out_dir / "REPORT.md")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
