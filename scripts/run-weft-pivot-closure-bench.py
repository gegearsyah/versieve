#!/usr/bin/env python3
"""Weft v2 Slice [N2]: Pivot-Witnessed Concentric Closure, Zero-Copy Causal Fold
& Semantic-Chunking Baseline (CPU-Only).

Strictly CPU-only (`CUDA_VISIBLE_DEVICES="-1"` set BEFORE importing torch,
`torch.set_num_threads(3)`, `assert not torch.cuda.is_available()`) so active GPU
workloads remain 100% untouched.

Zero external graph databases (no Neo4j). Zero LLM indexing/judge calls.
Zero customer training. Zero raw corpus text keys in receipt JSON or reports.

Public Seams:
  - `OkapiBM25Index(texts, k1=1.5, b=0.75)`
  - `strict_latch_cluster(node_ids, pair_scores, tau_pivot, tau_latch)`
  - `pivot_witnessed_cluster(node_ids, pair_scores, roles, texts, ...)`
  - `fold_ring_for_causal_view(ring_order, pivot_id=None)`
  - `semantic_passage_chunk(units, vecs, ...)`
  - `SemanticChunkDenseIndex(chunks, unit_vecs)`
  - `assert_no_text_leak(obj)`

Benchmarks (6 arms: Okapi BM25, Flat Frozen Cosine, Positional Window,
Semantic-Chunked Dense RAG, Strict-Latch Rings, Pivot-Witnessed Concentric Rings):
  1. Ubuntu IRC Held-Out Interleaved Streams (296 threads, 248 low-overlap Jaccard < 0.10)
  2. Stack Exchange SQA Held-Out Multi-Unit Threads (865 queries, 7,447 units)
  3. Estates v5 Held-Out Cross-Department Counterpart Closure (2,200 pairs)
  4. Slice S4 Adversarial Lexical-Trap Guard (PAWS-X + Estates high-overlap traps)
"""

from __future__ import annotations

import os

if os.environ.get("WEFT_ALLOW_GPU") != "1":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import hashlib
import importlib.util
import json
import math
import re
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import sparse

torch.set_num_threads(3)
assert os.environ.get("WEFT_ALLOW_GPU") == "1" or not torch.cuda.is_available(), \
    "CUDA must remain completely disabled for CPU-only slice N2 (set WEFT_ALLOW_GPU=1 to opt in)"
DEVICE = torch.device("cpu")

ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_KEYS = {
    "text", "body", "textA", "textB", "question", "expectedAnswer",
    "answer", "query", "textPreview", "paragraphText", "paragraph_text",
    "sentence1", "sentence2",
}

TOKEN_RE = re.compile(r"[a-z0-9_]+")
IRC_SPEAKER_RE = re.compile(r"^(?:\[\d{2}:\d{2}\]\s+)?<([^>]+)>\s*(.*)$")
IRC_ADDRESSEE_RE = re.compile(r"^\s*([A-Za-z0-9_\[\]|`^-]{2,22})\s*[:,]\s+")
NUM_TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
PROPER_SPAN_RE = re.compile(r"\b[A-Z][a-zA-Z0-9_-]{2,}\b")

NEGATION_TOKENS = {
    "not", "no", "never", "neither", "nor", "without", "none", "cannot", "cant",
    "wont", "dont", "doesnt", "didnt", "isnt", "arent", "wasnt", "werent",
    "failed", "fails", "failure", "invalid", "disabled", "forbid", "forbidden",
    "prohibited", "denied", "reject", "rejected", "unverified", "unsafe",
}

PII_IDENTITY_RE = re.compile(
    r"(?:<pii:(?:person|name|email|phone|ssn|user)[a-z0-9_:.-]*>"
    r"|\bent:person:[a-f0-9]{6,}\b"
    r"|\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Typed fail-closed errors & receipt hygiene
# ---------------------------------------------------------------------------

class PivotClosureBenchError(Exception):
    code = "WEFT_PIVOT_CLOSURE_BENCH_ERROR"


class PivotClosureLeakError(PivotClosureBenchError):
    code = "WEFT_PIVOT_CLOSURE_TEXT_LEAK"


def assert_no_text_leak(obj: Any) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k) in FORBIDDEN_KEYS:
                raise PivotClosureLeakError(f"forbidden text key in receipt: {k}")
            assert_no_text_leak(v)
    elif isinstance(obj, list):
        for item in obj:
            assert_no_text_leak(item)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def jaccard_tokens(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    u = len(a | b)
    return (len(a & b) / u) if u else 0.0


def strip_irc_header(line: str) -> tuple[str | None, str]:
    m = IRC_SPEAKER_RE.match(line.strip())
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return None, line.strip()


def make_opener_query(body_text: str) -> str:
    words = body_text.split()
    if len(words) >= 8:
        keep = max(4, int(math.ceil(0.70 * len(words))))
        return " ".join(words[:keep])
    return body_text


def compute_pr_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    n_pos = int(np.sum(labels))
    if n_pos == 0 or n_pos == len(labels):
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = labels[order].astype(np.int64)
    s_sorted = scores[order]
    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    threshold_ends = np.append(distinct_idx, len(s_sorted) - 1)
    tp_cum = np.cumsum(y_sorted)[threshold_ends]
    total_cum = threshold_ends + 1
    recalls = tp_cum / float(n_pos)
    precisions = tp_cum / total_cum.astype(np.float64)
    prev_recalls = np.concatenate(([0.0], recalls[:-1]))
    return float(np.sum((recalls - prev_recalls) * precisions))


# ---------------------------------------------------------------------------
# True Okapi BM25 (k1=1.5, b=0.75)
# ---------------------------------------------------------------------------

class OkapiBM25Index:
    """True sparse-matrix Okapi BM25 (k1=1.5, b=0.75) with Robertson-Sparck Jones IDF."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.n = len(texts)
        self.k1 = float(k1)
        self.b = float(b)
        self.doc_tokens = [tokenize(t) for t in texts]
        self.doc_lens = np.array([len(t) for t in self.doc_tokens], dtype=np.float64)
        self.avg_len = float(self.doc_lens.mean()) if self.n else 1.0
        if self.avg_len <= 0.0:
            self.avg_len = 1.0

        self.vocab: dict[str, int] = {}
        df: dict[int, int] = defaultdict(int)
        rows_idx: list[int] = []
        cols_idx: list[int] = []
        tfs: list[int] = []

        for doc_id, toks in enumerate(self.doc_tokens):
            tf_map: dict[int, int] = {}
            for w in toks:
                wid = self.vocab.get(w)
                if wid is None:
                    wid = len(self.vocab)
                    self.vocab[w] = wid
                tf_map[wid] = tf_map.get(wid, 0) + 1
            for wid, cnt in tf_map.items():
                df[wid] += 1
                rows_idx.append(wid)
                cols_idx.append(doc_id)
                tfs.append(cnt)

        if rows_idx:
            r_arr = np.asarray(rows_idx, dtype=np.int32)
            c_arr = np.asarray(cols_idx, dtype=np.int32)
            tf_arr = np.asarray(tfs, dtype=np.float64)
            idf_arr = np.array(
                [math.log((self.n - df[wid] + 0.5) / (df[wid] + 0.5) + 1.0) for wid in r_arr],
                dtype=np.float64,
            )
            dl_arr = self.doc_lens[c_arr]
            denom = tf_arr + self.k1 * (1.0 - self.b + self.b * dl_arr / self.avg_len)
            vals = idf_arr * (tf_arr * (self.k1 + 1.0)) / denom
            self.term_doc_csr = sparse.csr_matrix(
                (vals, (r_arr, c_arr)), shape=(len(self.vocab), self.n), dtype=np.float64
            )
        else:
            self.term_doc_csr = sparse.csr_matrix((0, self.n), dtype=np.float64)

    def score_query(self, query_text: str) -> np.ndarray:
        if self.n == 0 or self.term_doc_csr.shape[0] == 0:
            return np.zeros(self.n, dtype=np.float64)
        q_counts: dict[int, float] = {}
        for w in tokenize(query_text):
            wid = self.vocab.get(w)
            if wid is not None:
                q_counts[wid] = q_counts.get(wid, 0.0) + 1.0
        if not q_counts:
            return np.zeros(self.n, dtype=np.float64)
        wids = list(q_counts.keys())
        weights = np.asarray([q_counts[wid] for wid in wids], dtype=np.float64)
        scores = weights @ self.term_doc_csr[wids, :]
        return np.asarray(scores, dtype=np.float64).ravel()

    def topk(self, query_text: str, k: int) -> list[int]:
        scores = self.score_query(query_text)
        if k >= self.n:
            return np.lexsort((np.arange(self.n), -scores)).tolist()
        tie_broken = scores - np.arange(self.n, dtype=np.float64) * 1e-12
        top_idx = np.argpartition(-tie_broken, k - 1)[:k]
        top_idx = top_idx[np.argsort(-tie_broken[top_idx])]
        return top_idx.tolist()


# ---------------------------------------------------------------------------
# Adversarial Lexical-Trap / Polarity-Inversion / Argument-Swap Guard
# ---------------------------------------------------------------------------

def lexical_inversion_and_swap_penalty(text_a: str, text_b: str) -> float:
    toks_a = re.findall(r"[a-z0-9']+", text_a.lower().replace("'", ""))
    toks_b = re.findall(r"[a-z0-9']+", text_b.lower().replace("'", ""))
    set_a, set_b = set(toks_a), set(toks_b)
    union_n = len(set_a | set_b)
    if union_n == 0:
        return 0.0
    jacc = len(set_a & set_b) / union_n
    if jacc < 0.35:
        return 0.0

    penalty = 0.0

    neg_a = sum(1 for t in toks_a if t in NEGATION_TOKENS)
    neg_b = sum(1 for t in toks_b if t in NEGATION_TOKENS)
    if (neg_a % 2) != (neg_b % 2) or (bool(neg_a) != bool(neg_b)):
        penalty += 0.35

    passive_aux = {"was", "were", "been", "being"}
    has_passive_a = ("by" in set_a) and bool(set_a & passive_aux)
    has_passive_b = ("by" in set_b) and bool(set_b & passive_aux)
    same_voice = has_passive_a == has_passive_b

    shared_content = [
        t for t in toks_a
        if t in set_b and len(t) >= 3 and t not in {
            "the", "and", "for", "with", "that", "this", "was", "were", "are", "has", "have", "had"
        }
    ]
    if jacc >= 0.55 and len(shared_content) >= 4:
        seen_u: list[str] = []
        for t in shared_content:
            if t not in seen_u:
                seen_u.append(t)
        pos_b = {t: toks_b.index(t) for t in seen_u if t in toks_b}
        seq_b = [pos_b[t] for t in seen_u if t in pos_b]
        if len(seq_b) >= 4:
            inv = 0
            total_pairs = 0
            for i in range(len(seq_b)):
                for j in range(i + 1, len(seq_b)):
                    total_pairs += 1
                    if seq_b[i] > seq_b[j]:
                        inv += 1
            inv_rate = inv / max(1, total_pairs)
            prep_objs_a = {
                (toks_a[i], toks_a[i + 1])
                for i in range(len(toks_a) - 1)
                if toks_a[i] in ("from", "to", "by", "in", "at", "of", "than", "with", "for", "on", "as")
            }
            prep_objs_b = {
                (toks_b[i], toks_b[i + 1])
                for i in range(len(toks_b) - 1)
                if toks_b[i] in ("from", "to", "by", "in", "at", "of", "than", "with", "for", "on", "as")
            }
            prep_conflict = len(prep_objs_a ^ prep_objs_b) >= 2
            bigrams_a = {(toks_a[i], toks_a[i + 1]) for i in range(len(toks_a) - 1)}
            bigrams_b = {(toks_b[i], toks_b[i + 1]) for i in range(len(toks_b) - 1)}
            bg_union = len(bigrams_a | bigrams_b)
            bg_jacc = (len(bigrams_a & bigrams_b) / bg_union) if bg_union else 1.0
            swap_under_same_voice = same_voice and (inv >= 1 or (jacc >= 0.72 and bg_jacc < jacc - 0.08))
            if inv_rate >= 0.12 or prep_conflict or swap_under_same_voice:
                penalty += 0.32

    nums_a = set(NUM_TOKEN_RE.findall(text_a))
    nums_b = set(NUM_TOKEN_RE.findall(text_b))
    if nums_a and nums_b and nums_a != nums_b and jacc >= 0.40:
        penalty += 0.25

    props_a = {m.group(0).lower() for m in PROPER_SPAN_RE.finditer(text_a)}
    props_b = {m.group(0).lower() for m in PROPER_SPAN_RE.finditer(text_b)}
    if props_a and props_b and len(props_a ^ props_b) >= 2 and jacc >= 0.40:
        penalty += 0.20

    return min(penalty, 0.75)


# ---------------------------------------------------------------------------
# Strict-Latch & Pivot-Witnessed Concentric Closure + Zero-Copy Causal Fold
# ---------------------------------------------------------------------------

def strict_latch_cluster(
    node_ids: list[int],
    pair_scores: dict[tuple[int, int], float],
    tau_pivot: float = 0.60,
    tau_latch: float = 0.34,
) -> list[list[int]]:
    clusters: dict[int, list[int]] = {nid: [nid] for nid in node_ids}
    cand_edges = sorted(
        ((s, u, v) for (u, v), s in pair_scores.items() if s >= tau_pivot),
        key=lambda item: (-item[0], item[1], item[2]),
    )
    parent = {nid: nid for nid in node_ids}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def edge_s(u: int, v: int) -> float:
        return pair_scores.get((u, v) if u < v else (v, u), 0.0)

    refused_memo: set[tuple[int, int, int, int]] = set()
    for _s, u, v in cand_edges:
        ru, rv = find(u), find(v)
        if ru == rv:
            continue
        mu, mv = clusters[ru], clusters[rv]
        if len(mu) * len(mv) > 2500:
            continue
        memo_key = (ru, rv, len(mu), len(mv)) if ru < rv else (rv, ru, len(mv), len(mu))
        if memo_key in refused_memo:
            continue
        min_cross = 1.0
        max_cross = 0.0
        ok = True
        for a in mu:
            for b in mv:
                sc = edge_s(a, b)
                if sc < tau_latch:
                    ok = False
                    break
                if sc < min_cross:
                    min_cross = sc
                if sc > max_cross:
                    max_cross = sc
            if not ok:
                break
        if ok and max_cross >= tau_pivot and min_cross >= tau_latch:
            if len(mu) < len(mv):
                ru, rv = rv, ru
                mu, mv = mv, mu
            parent[rv] = ru
            clusters[ru].extend(mv)
            del clusters[rv]
        else:
            refused_memo.add(memo_key)

    return sorted((sorted(members) for members in clusters.values()), key=lambda c: c[0])


def pivot_witnessed_cluster(
    node_ids: list[int],
    pair_scores: dict[tuple[int, int], float],
    roles: dict[int, str] | None = None,
    texts: dict[int, str] | None = None,
    provenance_pairs: set[tuple[int, int]] | None = None,
    tau_pivot: float = 0.60,
    tau_latch: float = 0.34,
    tau_core: float = 0.56,
    max_trap_penalty: float = 0.15,
    hub_clearance_margin: float = 0.08,
    max_cluster_size: int = 24,
    max_provenance_hops: int = 2,
) -> list[list[int]]:
    """Pivot-Witnessed Concentric Closure (`A <-> X <-> A'`).

    Admits opposite-pole `(OPENING A, CLOSING A')` units even when direct
    `score(A, A') < tau_latch` provided:
      1. Zero adversarial negation/swap trap vetoes across all cross-pairs.
      2. Either strict-latch holds (`max_cross >= tau_pivot` and `min_cross >= tau_latch`), OR
         a central witness `X` in `ma U mb` witnesses both sides (`score(m, X) >= tau_core`
         directly, or within `<= max_provenance_hops` verified provenance steps when
         `provenance_pairs` is supplied), low-overlap cross-pairs exhibit opposite polarity
         (`OPENING <-> CLOSING`) or verified provenance continuity, and cross-cluster hub
         clearance holds against unrelated external hubs.
    """
    node_set = set(node_ids)
    clusters: dict[int, list[int]] = {nid: [nid] for nid in node_ids}
    parent = {nid: nid for nid in node_ids}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def pk(a: int, b: int) -> tuple[int, int]:
        return (a, b) if a < b else (b, a)

    prov_norm: set[tuple[int, int]] = set()
    if provenance_pairs:
        for a, b in provenance_pairs:
            if a != b and a in node_set and b in node_set:
                prov_norm.add(pk(a, b))

    norm_scores: dict[tuple[int, int], float] = {}
    neighbors: dict[int, list[tuple[int, float]]] = defaultdict(list)
    prov_adj: dict[int, list[int]] = defaultdict(list)
    min_cand = min(tau_pivot, tau_core)
    cand_edges: list[tuple[float, int, int]] = []

    for (u, v), s in pair_scores.items():
        if u == v or u not in node_set or v not in node_set:
            continue
        key = pk(u, v)
        if key in norm_scores and norm_scores[key] >= s:
            continue
        norm_scores[key] = float(s)

    for (u, v), s in norm_scores.items():
        neighbors[u].append((v, s))
        neighbors[v].append((u, s))
        if s >= min_cand:
            cand_edges.append((s, u, v))
        if (u, v) in prov_norm and s >= tau_core:
            prov_adj[u].append(v)
            prov_adj[v].append(u)

    cand_edges.sort(key=lambda item: (-item[0], item[1], item[2]))

    def edge_s(u: int, v: int) -> float:
        if u == v:
            return 1.0
        return norm_scores.get(pk(u, v), 0.0)

    trap_cache: dict[tuple[int, int], bool] = {}

    def is_trap_vetoed(u: int, v: int) -> bool:
        if texts is None:
            return False
        key = pk(u, v)
        cached = trap_cache.get(key)
        if cached is not None:
            return cached
        ta, tb = texts.get(u), texts.get(v)
        vetoed = (
            ta is not None
            and tb is not None
            and lexical_inversion_and_swap_penalty(ta, tb) >= max_trap_penalty
        )
        trap_cache[key] = vetoed
        return vetoed

    def is_opposite_role(u: int, v: int) -> bool:
        if roles is None:
            return False
        ru, rv = roles.get(u, "PIVOT"), roles.get(v, "PIVOT")
        return (ru == "OPENING" and rv == "CLOSING") or (ru == "CLOSING" and rv == "OPENING")

    def clears_external_hubs(node: int, witness: int, merged_set: set[int], ref_score: float) -> bool:
        for nb, nb_sc in neighbors.get(node, ()):
            if nb in merged_set:
                continue
            if is_trap_vetoed(node, nb):
                continue
            if edge_s(nb, witness) < tau_latch and nb_sc > ref_score - hub_clearance_margin:
                return False
        return True

    def prov_distances_from(src: int, allowed: set[int], max_hops: int) -> dict[int, int]:
        dist = {src: 0}
        frontier = [src]
        for step in range(1, max_hops + 1):
            nxt: list[int] = []
            for cur in frontier:
                for nb in prov_adj.get(cur, ()):
                    if nb in allowed and nb not in dist:
                        dist[nb] = step
                        nxt.append(nb)
            if not nxt:
                break
            frontier = nxt
        return dist

    for edge_sc, u, v in cand_edges:
        ru, rv = find(u), find(v)
        if ru == rv:
            continue
        mu, mv = clusters[ru], clusters[rv]
        if len(mu) + len(mv) > max_cluster_size:
            continue

        # 1. Hard adversarial trap veto across every cross-pair
        trap_hit = False
        min_cross = 1.0
        max_cross = 0.0
        for a in mu:
            for b in mv:
                if is_trap_vetoed(a, b):
                    trap_hit = True
                    break
                sc = edge_s(a, b)
                if sc < min_cross:
                    min_cross = sc
                if sc > max_cross:
                    max_cross = sc
            if trap_hit:
                break
        if trap_hit:
            continue

        # 2. Strict-latch fast path
        admit = (max_cross >= tau_pivot) and (min_cross >= tau_latch)

        # 3. Pivot-Witnessed Concentric Closure path
        if not admit and edge_sc >= tau_core:
            merged = mu + mv
            merged_set = set(merged)
            # Rank candidate central witnesses X in `merged` by summed affinity inside `merged`
            witnesses = sorted(
                merged,
                key=lambda w: (-round(sum(edge_s(w, m) for m in merged if m != w), 10), w),
            )

            for x in witnesses:
                # Direct witness check: every m != x has score(m, x) >= tau_core
                direct_ok = all(m == x or edge_s(m, x) >= tau_core for m in merged)
                prov_dists: dict[int, int] | None = None

                if direct_ok:
                    # Low-overlap cross-pairs must have complementary polarity or verified provenance closure
                    pairs_ok = True
                    for a in mu:
                        for b in mv:
                            if a == x or b == x:
                                continue
                            if edge_s(a, b) >= tau_latch:
                                continue
                            prov_ok = (pk(a, b) in prov_norm) or (
                                pk(a, x) in prov_norm and pk(x, b) in prov_norm
                            )
                            if not is_opposite_role(a, b) and not prov_ok:
                                pairs_ok = False
                                break
                        if not pairs_ok:
                            break
                    if not pairs_ok:
                        continue
                    # Cross-cluster hub clearance
                    if not all(
                        m == x or clears_external_hubs(m, x, merged_set, edge_s(m, x))
                        for m in merged
                    ):
                        continue
                    admit = True
                    break

                # Verified multi-turn provenance chain closure around witness X (e.g., IRC reply chains)
                if prov_norm and max_provenance_hops >= 2:
                    if prov_dists is None:
                        prov_dists = prov_distances_from(x, merged_set, max_provenance_hops)
                    all_prov_witnessed = all(
                        m == x or edge_s(m, x) >= tau_core or (m in prov_dists)
                        for m in merged
                    )
                    if not all_prov_witnessed:
                        continue
                    # Must have verified provenance edge actually crossing mu <-> mv
                    if not any(pk(a, b) in prov_norm and edge_s(a, b) >= tau_core for a in mu for b in mv):
                        continue
                    # Every member attaching to X clears external unrelated hubs
                    hub_ok = True
                    for m in merged:
                        if m == x:
                            continue
                        best_in = max(edge_s(m, k) for k in merged if k != m)
                        if not clears_external_hubs(m, x, merged_set, best_in):
                            hub_ok = False
                            break
                    if not hub_ok:
                        continue
                    admit = True
                    break

        if admit:
            if len(mu) < len(mv):
                ru, rv = rv, ru
                mu, mv = mv, mu
            parent[rv] = ru
            clusters[ru].extend(mv)
            del clusters[rv]

    return sorted((sorted(members) for members in clusters.values()), key=lambda c: c[0])


def compile_role_concentric_ring(
    member_ids: list[int],
    pair_scores: dict[tuple[int, int], float],
    roles: dict[int, str],
    authors: dict[int, Any],
    tok_sets: dict[int, set[str]],
    chron_order: dict[int, Any] | None = None,
    core_degree_pivot: bool = False,
) -> tuple[list[int], int]:
    n = len(member_ids)
    if n == 0:
        return [], -1
    if n == 1:
        return [member_ids[0]], member_ids[0]

    def sc(u: int, v: int) -> float:
        if u == v:
            return 1.0
        return pair_scores.get((u, v) if u < v else (v, u), 0.0)

    def ord_key(u: int) -> Any:
        return chron_order[u] if (chron_order is not None and u in chron_order) else u

    if n == 2:
        u0, u1 = sorted(member_ids, key=ord_key)
        if roles.get(u1) == "OPENING" and roles.get(u0) == "CLOSING":
            ordered = [u1, u0]
        else:
            ordered = [u0, u1]
        return ordered, ordered[0]

    open_cands = [u for u in member_ids if roles.get(u) == "OPENING"]
    close_cands = [u for u in member_ids if roles.get(u) == "CLOSING"]

    anchor_a = min(open_cands, key=ord_key) if open_cands else min(member_ids, key=ord_key)
    rem_after_a = [u for u in member_ids if u != anchor_a]
    close_valid = [u for u in close_cands if u != anchor_a]
    if close_valid:
        anchor_ap = max(
            close_valid,
            key=lambda u: (
                int(authors.get(u) is not None and authors.get(u) != authors.get(anchor_a)),
                round(sum(sc(u, w) for w in member_ids if w != u), 8),
                ord_key(u),
            ),
        )
    else:
        anchor_ap = max(rem_after_a, key=ord_key)

    interior = [u for u in member_ids if u not in (anchor_a, anchor_ap)]
    if core_degree_pivot:
        pivot = max(
            interior,
            key=lambda u: (
                sum(1 for w in member_ids if w != u and sc(u, w) >= 0.56),
                round(sum(sc(u, w) for w in member_ids if w != u and sc(u, w) >= 0.56), 10),
                round(sum(sc(u, w) for w in member_ids if w != u), 10),
                -int(u),
            ),
        )
    else:
        pivot = max(
            interior,
            key=lambda u: (round(sum(sc(u, w) for w in member_ids if w != u), 12), -int(u)),
        )
    mids = sorted(
        (u for u in interior if u != pivot),
        key=lambda u: (-round(sc(u, pivot), 12), ord_key(u)),
    )

    shells: list[tuple[int, int]] = []
    while len(mids) >= 2:
        u_k = mids.pop(0)
        best_i = 0
        best_r = None
        for i in range(min(len(mids), 6)):
            c = mids[i]
            auth_d = int(authors.get(u_k) is not None and authors.get(c) is not None and authors.get(u_k) != authors.get(c))
            ta, tb = tok_sets.get(u_k, set()), tok_sets.get(c, set())
            u_len = len(ta | tb)
            jacc = (len(ta & tb) / u_len) if u_len else 0.0
            r = (auth_d, round(1.0 - jacc, 6), -i)
            if best_r is None or r > best_r:
                best_r = r
                best_i = i
        shells.append((u_k, mids.pop(best_i)))

    odd = mids[0] if mids else None
    left = [anchor_a] + ([odd] if odd is not None else []) + [a for a, _ in reversed(shells)]
    right = [b for _, b in shells] + [anchor_ap]
    ring = left + [pivot] + right
    assert sorted(ring) == sorted(member_ids), "concentric compilation violated unitMultisetEqual"
    return ring, pivot


def fold_ring_for_causal_view(ring_order: list[Any], pivot_id: Any = None) -> list[Any]:
    """Zero-copy O(|U|) Causal Ring Fold: projects `[A, ..., B, X, B', ..., A']`
    to pivot-leading causal order `[X, B, B', ..., A, A']` without mutating input
    and preserving exact multiset equality.
    """
    n = len(ring_order)
    if n == 0:
        return []
    if n == 1:
        return [ring_order[0]]

    p_idx = n // 2
    if pivot_id is not None:
        for idx, item in enumerate(ring_order):
            item_id = item["id"] if isinstance(item, dict) and "id" in item else item
            if item_id == pivot_id:
                p_idx = idx
                break

    if n == 2:
        return [ring_order[0], ring_order[1]] if p_idx == 0 else [ring_order[1], ring_order[0]]

    if 0 < p_idx < n - 1:
        out = [ring_order[p_idx]]
        left = p_idx - 1
        right = p_idx + 1
        while left >= 1 or right <= n - 2:
            if left >= 1:
                out.append(ring_order[left])
                left -= 1
            if right <= n - 2:
                out.append(ring_order[right])
                right += 1
        out.append(ring_order[0])
        out.append(ring_order[n - 1])
        return out

    out = [ring_order[p_idx]]
    left = p_idx - 1
    right = p_idx + 1
    while left >= 0 or right < n:
        if left >= 0:
            out.append(ring_order[left])
            left -= 1
        if right < n:
            out.append(ring_order[right])
            right += 1
    return out


class RingKnowledgeIndex:
    """O(1) Mirror-Latch Concentric Ring Retrieval Index."""

    def __init__(self) -> None:
        self.rings: list[list[int]] = []
        self.unit_to_ring: dict[int, int] = {}
        self.unit_to_pos: dict[int, int] = {}
        self.ring_pivot: dict[int, int] = {}
        self.mirror_of: dict[int, int] = {}

    def add_ring(self, ordered_ids: list[int], pivot_id: int) -> None:
        if not ordered_ids:
            return
        rid = len(self.rings)
        self.rings.append(ordered_ids)
        self.ring_pivot[rid] = pivot_id
        n = len(ordered_ids)
        for pos, uid in enumerate(ordered_ids):
            self.unit_to_ring[uid] = rid
            self.unit_to_pos[uid] = pos
            mirror_pos = n - 1 - pos
            if mirror_pos != pos:
                self.mirror_of[uid] = ordered_ids[mirror_pos]

    def retrieve(self, seed_id: int, k: int, fallback_ranked: list[int]) -> tuple[list[int], list[int]]:
        rid = self.unit_to_ring.get(seed_id)
        if rid is None:
            sel = fallback_ranked[:k]
            return sel, sel

        ring = self.rings[rid]
        pivot = self.ring_pivot[rid]
        mirror = self.mirror_of.get(seed_id)

        picked: list[int] = []
        seen: set[int] = set()

        def add_uid(uid: int | None) -> None:
            if uid is not None and uid not in seen and len(picked) < k:
                seen.add(uid)
                picked.append(uid)

        add_uid(seed_id)
        add_uid(mirror)
        add_uid(pivot)

        pos_seed = self.unit_to_pos[seed_id]
        n = len(ring)
        for delta in range(1, n):
            for cand_pos in (pos_seed + delta, pos_seed - delta):
                if 0 <= cand_pos < n:
                    add_uid(ring[cand_pos])
                    add_uid(self.mirror_of.get(ring[cand_pos]))
                if len(picked) >= k:
                    break
            if len(picked) >= k:
                break

        in_ring_canonical = sorted(
            (u for u in picked if self.unit_to_ring.get(u) == rid),
            key=lambda u: self.unit_to_pos[u],
        )
        extra: list[int] = []
        for uid in fallback_ranked:
            if len(picked) >= k:
                break
            if uid not in seen:
                seen.add(uid)
                picked.append(uid)
                extra.append(uid)
        return picked, in_ring_canonical + extra


def layout_walk(order: list[int], seed: int, k: int, fallback_ranked: list[int]) -> list[int]:
    """Seed, then the rest of the same packed cluster in stored order, padded from dense."""
    picked: list[int] = []
    seen: set[int] = set()
    for uid in [seed] + [u for u in order if u != seed]:
        if uid not in seen and len(picked) < k:
            seen.add(uid)
            picked.append(uid)
        if len(picked) >= k:
            break
    for uid in fallback_ranked:
        if len(picked) >= k:
            break
        if uid not in seen:
            seen.add(uid)
            picked.append(uid)
    return picked


def chain_expanded_order(seed: int, chain_adj: dict[int, list[int]], chron: dict[int, Any]) -> list[int]:
    """Seed first, then reply-chain BFS order: chain hops outward, chronological within a hop."""
    order = [seed]
    seen = {seed}
    frontier = [seed]
    while frontier:
        nxt: list[int] = []
        for cur in frontier:
            for nb in chain_adj.get(cur, ()):
                if nb not in seen:
                    seen.add(nb)
                    nxt.append(nb)
        order.extend(sorted(nxt, key=lambda g: chron[g]))
        frontier = nxt
    return order


_ORDER_MOD: Any = None


def pred_order_module() -> Any:
    """Order builders are reused from the retrieval benchmark (alt_ring_order)."""
    global _ORDER_MOD
    if _ORDER_MOD is None:
        threads = torch.get_num_threads()
        _ORDER_MOD = load_module("weft_ring_orders", ROOT / "scripts" / "run-weft-ring-retrieval-bench.py")
        torch.set_num_threads(threads)  # that module sets 2 threads at import
    return _ORDER_MOD


def parse_pred_orders(specs: list[str]) -> list[dict[str, Any]]:
    arms: list[dict[str, Any]] = []
    for spec in specs:
        if spec in ("pivot_first", "chronological"):
            arms.append({"name": spec, "order": spec, "seed": None})
        elif spec.startswith("random_s") and spec[len("random_s"):].isdigit():
            arms.append({"name": spec, "order": "random", "seed": int(spec[len("random_s"):])})
        else:
            raise PivotClosureBenchError(f"unknown --pred-orders spec: {spec}")
    return arms


def build_pred_order_rings(
    pivot_index: RingKnowledgeIndex,
    arms: list[dict[str, Any]],
    chron_key: dict[int, Any],
) -> dict[str, list[list[int]]]:
    """Reorder every automatic cluster per arm; membership is held fixed."""
    order_mod = pred_order_module()
    rings_by_arm: dict[str, list[list[int]]] = {}
    for arm in arms:
        rings: list[list[int]] = []
        for rid, ring in enumerate(pivot_index.rings):
            pivot = pivot_index.ring_pivot[rid]
            if arm["order"] == "pivot_first":
                ordered = fold_ring_for_causal_view(ring, pivot)
            else:
                ordered = order_mod.alt_ring_order(arm["order"], sorted(ring), pivot, chron_key, {}, arm["seed"])
            # Same cluster multiset behind every arm; only the internal order moves.
            assert sorted(ordered) == sorted(ring), f"{arm['name']} changed the cluster multiset"
            rings.append(ordered)
        rings_by_arm[arm["name"]] = rings
    return rings_by_arm


def pred_layout_retrieve(
    pivot_index: RingKnowledgeIndex,
    rings_by_arm: dict[str, list[list[int]]],
    name: str,
    seed: int,
    k: int,
    fallback_ranked: list[int],
) -> list[int]:
    rid = pivot_index.unit_to_ring.get(seed)
    if rid is None:
        return fallback_ranked[:k]
    return layout_walk(rings_by_arm[name][rid], seed, k, fallback_ranked)


# ---------------------------------------------------------------------------
# Deterministic Embedding-Boundary Semantic Passage Chunker & Dense RAG Index
# ---------------------------------------------------------------------------

def semantic_passage_chunk(
    units: list[dict[str, Any]],
    vecs: np.ndarray,
    *,
    sim_threshold: float | None = None,
    drop_percentile: float = 25.0,
    valley_margin: float = 0.08,
    absolute_floor: float = 0.35,
    max_units_per_chunk: int = 6,
    max_chars_per_chunk: int = 4096,
) -> list[dict[str, Any]]:
    """Split linear streams/documents into contiguous passages at adjacent embedding
    cosine drops without ever crossing distinct `source` boundaries (zero Neo4j, zero LLM).
    """
    n = len(units)
    if n == 0:
        return []
    assert vecs.shape[0] == n, f"vecs rows ({vecs.shape[0]}) != units ({n})"

    norms = np.linalg.norm(vecs.astype(np.float64), axis=1, keepdims=True)
    norms = np.where(norms > 0.0, norms, 1.0)
    unit_v = vecs.astype(np.float64) / norms

    adj_sims: list[float | None] = [None] * max(0, n - 1)
    same_source_sims: list[float] = []
    for i in range(n - 1):
        if units[i].get("source") == units[i + 1].get("source"):
            sim = float(np.dot(unit_v[i], unit_v[i + 1]))
            adj_sims[i] = sim
            same_source_sims.append(sim)

    effective_thresh = sim_threshold
    median_cos = 0.0
    if effective_thresh is None and same_source_sims:
        arr = np.asarray(same_source_sims, dtype=np.float64)
        effective_thresh = float(np.percentile(arr, drop_percentile))
        median_cos = float(np.percentile(arr, 50.0))

    def should_split_at(i: int) -> bool:
        sim = adj_sims[i]
        if sim is None:
            return True
        if sim_threshold is not None:
            return sim < sim_threshold
        assert effective_thresh is not None
        return sim <= effective_thresh and (sim < median_cos - valley_margin or sim < absolute_floor)

    chunks: list[dict[str, Any]] = []
    cur_indices = [0]
    cur_chars = len(str(units[0].get("text", "")))
    cur_min_cos: float | None = None
    cur_boundary_cos: float | None = None

    def flush() -> None:
        uids = [units[idx]["id"] for idx in cur_indices]
        key_bytes = "\x00".join(str(x) for x in uids).encode("utf-8")
        chunks.append({
            "chunkId": "semchunk:" + hashlib.sha256(key_bytes).hexdigest()[:16],
            "source": units[cur_indices[0]].get("source"),
            "unitIds": uids,
            "indices": list(cur_indices),
            "minInternalCosine": round(1.0 if cur_min_cos is None else cur_min_cos, 6),
            "splitBoundaryCosine": None if cur_boundary_cos is None else round(cur_boundary_cos, 6),
        })

    for i in range(n - 1):
        nxt_chars = len(str(units[i + 1].get("text", "")))
        src_changed = units[i].get("source") != units[i + 1].get("source")
        over_units = max_units_per_chunk > 0 and len(cur_indices) >= max_units_per_chunk
        over_chars = max_chars_per_chunk > 0 and cur_chars + nxt_chars > max_chars_per_chunk
        valley_split = (not src_changed) and should_split_at(i)

        if src_changed or valley_split or over_units or over_chars:
            flush()
            cur_indices = [i + 1]
            cur_chars = nxt_chars
            cur_min_cos = None
            cur_boundary_cos = None if src_changed else adj_sims[i]
        else:
            sim = adj_sims[i]
            assert sim is not None
            cur_min_cos = sim if cur_min_cos is None else min(cur_min_cos, sim)
            cur_indices.append(i + 1)
            cur_chars += nxt_chars

    flush()
    return chunks


class SemanticChunkDenseIndex:
    """Dense RAG retriever over embedding-boundary semantic passage chunks."""

    def __init__(self, chunks: list[dict[str, Any]], unit_vecs: np.ndarray) -> None:
        self.chunks = chunks
        self.unit_vecs = unit_vecs.astype(np.float32)
        chunk_vecs = np.zeros((len(chunks), unit_vecs.shape[1]), dtype=np.float32)
        for ci, ch in enumerate(chunks):
            idxs = ch["indices"]
            mean_v = self.unit_vecs[idxs].mean(axis=0)
            norm = float(np.linalg.norm(mean_v))
            chunk_vecs[ci] = mean_v / norm if norm > 0.0 else mean_v
        self.chunk_vecs = chunk_vecs

    def retrieve_units(self, q_vec: np.ndarray, k: int) -> list[int]:
        if not self.chunks:
            return []
        sims = (self.chunk_vecs @ q_vec.astype(np.float32)).astype(np.float64)
        top_c = np.argsort(-sims)[: max(k, 8)]
        picked: list[int] = []
        seen: set[int] = set()
        for ci in top_c:
            for uid in self.chunks[int(ci)]["unitIds"]:
                if uid not in seen:
                    seen.add(uid)
                    picked.append(uid)
                    if len(picked) >= k:
                        return picked
        return picked


# ---------------------------------------------------------------------------
# CPU-Only Embedding Helper (Reuses Read-Only Existing Cache Where Present)
# ---------------------------------------------------------------------------

@torch.no_grad()
def embed_texts_cpu(
    model_name: str,
    texts: list[str],
    cache_path: Path,
    *,
    read_only_fallback_cache: Path | None = None,
    max_length: int = 256,
    batch_size: int = 64,
) -> np.ndarray:
    for cand in (read_only_fallback_cache, cache_path):
        if cand is not None and cand.is_file():
            arr = np.load(cand)
            if arr.shape[0] == len(texts):
                return arr.astype(np.float32)

    from transformers import AutoModel, AutoTokenizer

    cls_pool = model_name in {"BAAI/bge-large-en-v1.5", "Alibaba-NLP/gte-modernbert-base"}
    tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    mdl = AutoModel.from_pretrained(model_name, local_files_only=True, trust_remote_code=True).to(DEVICE)
    mdl.eval()

    out: list[np.ndarray] = []
    for s in range(0, len(texts), batch_size):
        enc = tok(
            texts[s : s + batch_size],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        h = mdl(**enc).last_hidden_state
        if cls_pool:
            v = h[:, 0]
        else:
            m = enc["attention_mask"].to(h.dtype).unsqueeze(-1)
            v = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        out.append(torch.nn.functional.normalize(v.float(), dim=-1).cpu().numpy())

    del mdl
    vecs = np.concatenate(out, axis=0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, vecs.astype(np.float16))
    return vecs.astype(np.float32)


# ---------------------------------------------------------------------------
# Benchmark 1: Ubuntu IRC Held-Out Interleaved Streams (296 threads / 248 low-overlap)
# ---------------------------------------------------------------------------

def run_ubuntu_irc_bench(
    irc_test_dir: Path,
    encoder_name: str,
    ro_cache_dir: Path,
    rw_cache_dir: Path,
    ks: tuple[int, ...] = (4, 6),
    pred_orders: list[dict[str, Any]] | None = None,
    tau_pivot: float = 0.60,
    tau_latch: float = 0.34,
    tau_core: float = 0.56,
    tau_edge: float = 0.56,
    thread_aware_baseline: bool = False,
) -> dict[str, Any]:
    dj_mod = load_module("weft_dj_irc", ROOT / "scripts" / "run-weft-dual-judge-bench.py")
    stager = load_module("stage_weft_irc", ROOT / "scripts" / "stage-weft-v2-corpora.py")

    ascii_files = sorted(irc_test_dir.glob("*.ascii.txt"))
    units_list: list[dict[str, Any]] = []
    threads_map: dict[str, list[int]] = defaultdict(list)
    log_streams: dict[str, list[int]] = defaultdict(list)
    reply_deg: dict[int, int] = defaultdict(int)

    for ascii_path in ascii_files:
        stem = ascii_path.name[: -len(".ascii.txt")]
        ann_path = irc_test_dir / f"{stem}.annotation.txt"
        ascii_txt = ascii_path.read_text(encoding="utf-8", errors="replace")
        ann_txt = ann_path.read_text(encoding="utf-8", errors="replace")
        u_dict, t_dict, _ = stager.parse_irc_log(stem, ascii_txt, ann_txt)

        idx_to_uid_local = {urec["idx"]: uid for uid, urec in u_dict.items()}
        local_deg: dict[str, int] = defaultdict(int)
        for raw in ann_txt.splitlines():
            parts = raw.strip().split()
            if len(parts) >= 2:
                a_i, b_i = int(parts[0]), int(parts[1])
                if a_i in idx_to_uid_local and b_i in idx_to_uid_local and a_i != b_i:
                    local_deg[idx_to_uid_local[a_i]] += 1
                    local_deg[idx_to_uid_local[b_i]] += 1

        ordered_local = sorted(u_dict.values(), key=lambda x: x["idx"])
        uid_to_gid: dict[str, int] = {}
        for urec in ordered_local:
            speaker, body = strip_irc_header(urec["text"])
            gid = len(units_list)
            uid_to_gid[urec["id"]] = gid
            units_list.append({
                "gid": gid,
                "log": stem,
                "idx": urec["idx"],
                "thread": urec["thread"],
                "speaker": (speaker or "").lower().strip() or None,
                "body": body if body else urec["text"],
            })
            log_streams[stem].append(gid)
            reply_deg[gid] = local_deg.get(urec["id"], 0)
        for tid, member_uids in t_dict.items():
            threads_map[tid] = sorted((uid_to_gid[m] for m in member_uids), key=lambda g: units_list[g]["idx"])

    texts = [u["body"] for u in units_list]
    texts_by_id = {i: t for i, t in enumerate(texts)}
    tok_sets = {i: set(tokenize(t)) for i, t in enumerate(texts)}
    authors = {i: units_list[i]["speaker"] for i in range(len(units_list))}
    chron = {i: (units_list[i]["log"], units_list[i]["idx"], i) for i in range(len(units_list))}

    eval_queries: list[dict[str, Any]] = []
    for tid in sorted(threads_map):
        members = threads_map[tid]
        if len(members) <= 2:
            continue
        opener = members[0]
        latch = members[-1]
        mids = members[1:-1]
        pivot = min(mids, key=lambda g: (-reply_deg[g], g))
        q_text = make_opener_query(units_list[opener]["body"])
        q_toks = set(tokenize(q_text))
        j_qa = jaccard_tokens(q_toks, tok_sets[latch])
        eval_queries.append({
            "opener": opener,
            "latch": latch,
            "pivot": pivot,
            "query": q_text,
            "lowOverlap": j_qa < 0.10,
        })

    slug = encoder_name.replace("/", "--")
    vecs = embed_texts_cpu(
        encoder_name,
        texts,
        rw_cache_dir / f"irc-units-{slug}.fp16.npy",
        read_only_fallback_cache=ro_cache_dir / f"irc-units-{slug}.fp16.npy",
        max_length=128,
    )
    q_vecs = embed_texts_cpu(
        encoder_name,
        [q["query"] for q in eval_queries],
        rw_cache_dir / f"irc-queries-{slug}.fp16.npy",
        read_only_fallback_cache=ro_cache_dir / f"irc-queries-{slug}.fp16.npy",
        max_length=128,
    )

    addressees: list[str | None] = []
    s2_sets: list[set[str]] = []
    roles: dict[int, str] = {}
    for gid, t in enumerate(texts):
        m_addr = IRC_ADDRESSEE_RE.match(t)
        addressees.append(m_addr.group(1).lower() if m_addr else None)
        ext = dj_mod.extract_technical_and_vault_anchors(t)
        s2_sets.append(set(ext["s2"]))
        roles[gid] = dj_mod.classify_discourse_role(t)

    df_s2 = Counter(a for s in s2_sets for a in s)
    keep_s2 = {a for a, c in df_s2.items() if 2 <= c <= max(3, int(0.02 * len(texts)))}
    idf_s2 = {a: math.log((len(texts) + 1.0) / (df_s2[a] + 0.5)) for a in keep_s2}

    strict_ring_index = RingKnowledgeIndex()
    pivot_ring_index = RingKnowledgeIndex()
    strict_sizes: list[int] = []
    pivot_sizes: list[int] = []
    causal_fold_verified = 0
    causal_fold_total = 0
    # Thread-aware baseline: the same reply-chain pairs `provenance_pairs` the ring
    # compiler sees, as an adjacency for seed-first chain expansion.
    chain_adj: dict[int, list[int]] = defaultdict(list)
    reply_chain_pair_count = 0

    for stem in sorted(log_streams):
        gids = log_streams[stem]
        n_log = len(gids)
        local_scores_strict: dict[tuple[int, int], float] = {}
        local_scores_wide: dict[tuple[int, int], float] = {}
        prov_pairs: set[tuple[int, int]] = set()
        adj_prov_strict: dict[int, list[tuple[int, float]]] = defaultdict(list)

        for i in range(n_log):
            ga = gids[i]
            spk_a = authors[ga]
            addr_a = addressees[ga]
            s2_a = s2_sets[ga] & keep_s2
            dyad_a = {x for x in (spk_a, addr_a) if x}
            for j in range(i + 1, n_log):
                gb = gids[j]
                gap = units_list[gb]["idx"] - units_list[ga]["idx"]
                if gap > 75:
                    break
                spk_b = authors[gb]
                addr_b = addressees[gb]
                s2_b = s2_sets[gb] & keep_s2
                dyad_b = {x for x in (spk_b, addr_b) if x}

                direct_reply = int(
                    (spk_a is not None and addr_b == spk_a)
                    or (spk_b is not None and addr_a == spk_b)
                    or (addr_a is not None and addr_a == addr_b)
                )
                same_spk_cont = int(spk_a is not None and spk_a == spk_b and gap <= 5 and addr_b is None)
                dyad_match = len(dyad_a) == 2 and dyad_a == dyad_b

                shared_s2 = sum(idf_s2[a] for a in (s2_a & s2_b))
                s2_bonus = min(0.35, 0.06 * shared_s2)
                cos_ab = max(0.0, float(vecs[ga] @ vecs[gb]))
                prox = math.exp(-gap / 18.0)

                score = 0.38 * cos_ab + 0.14 * prox + s2_bonus
                if direct_reply:
                    score += 0.52 * (0.55 + 0.45 * prox)
                elif same_spk_cont:
                    score += 0.28

                pair = (ga, gb) if ga < gb else (gb, ga)
                sc_clamped = min(1.0, score)

                if gap <= 35:
                    local_scores_strict[pair] = sc_clamped
                    if sc_clamped >= tau_edge:
                        adj_prov_strict[ga].append((gb, sc_clamped))
                        adj_prov_strict[gb].append((ga, sc_clamped))

                if gap <= 35 or direct_reply or dyad_match or shared_s2 >= 4.0:
                    sc_wide = sc_clamped
                    if dyad_match:
                        sc_wide = max(sc_wide, 0.74 * (0.65 + 0.35 * math.exp(-gap / 45.0)))
                    elif direct_reply and gap > 35:
                        sc_wide = max(sc_wide, 0.62 * (0.70 + 0.30 * math.exp(-gap / 55.0)))
                    local_scores_wide[pair] = min(1.0, sc_wide)
                    if direct_reply or same_spk_cont or dyad_match:
                        prov_pairs.add(pair)

        # Exact Strict-Latch baseline (matching run-weft-crosssource-ringbench.py)
        augmented_strict = dict(local_scores_strict)
        for i in range(n_log):
            ga = gids[i]
            nbs_a = adj_prov_strict.get(ga, [])
            if not nbs_a:
                continue
            for j in range(i + 1, min(n_log, i + 45)):
                gb = gids[j]
                pair = (ga, gb) if ga < gb else (gb, ga)
                base_sc = augmented_strict.get(pair, 0.0)
                nbs_b = dict(adj_prov_strict.get(gb, []))
                best_bridge = 0.0
                for gw, sw_a in nbs_a:
                    sw_b = nbs_b.get(gw, 0.0)
                    if sw_b > 0.0:
                        best_bridge = max(best_bridge, min(sw_a, sw_b) * 0.88)
                dyad_a = {x for x in (authors[ga], addressees[ga]) if x}
                dyad_b = {x for x in (authors[gb], addressees[gb]) if x}
                if len(dyad_a) == 2 and dyad_a == dyad_b:
                    best_bridge = max(best_bridge, 0.72)
                if best_bridge > base_sc:
                    augmented_strict[pair] = best_bridge

        strict_cls = strict_latch_cluster(gids, augmented_strict, tau_pivot=0.60, tau_latch=0.34)
        for cl in strict_cls:
            strict_sizes.append(len(cl))
            cl_sorted = sorted(cl, key=lambda g: chron[g])
            cl_roles = dict(roles)
            if len(cl_sorted) >= 2:
                cl_roles[cl_sorted[0]] = "OPENING"
                cl_roles[cl_sorted[-1]] = "CLOSING"
            ring, piv = compile_role_concentric_ring(
                cl, augmented_strict, cl_roles, authors, tok_sets, chron_order=chron
            )
            strict_ring_index.add_ring(ring, piv)

        # Accumulate the same reply-chain pairs the ring compiler receives
        # (`provenance_pairs`) as adjacency for the thread-aware baseline.
        if thread_aware_baseline:
            for a, b in prov_pairs:
                chain_adj[a].append(b)
                chain_adj[b].append(a)
            reply_chain_pair_count += len(prov_pairs)

        # Pivot-Witnessed Concentric Closure (no clique veto on orthogonal opposite-pole A <-> A')
        pivot_scores = dict(augmented_strict)
        for pk_k, sc_v in local_scores_wide.items():
            if sc_v > pivot_scores.get(pk_k, 0.0):
                pivot_scores[pk_k] = sc_v

        pivot_cls = pivot_witnessed_cluster(
            node_ids=gids,
            pair_scores=pivot_scores,
            roles=roles,
            texts=texts_by_id,
            provenance_pairs=prov_pairs,
            tau_pivot=tau_pivot,
            tau_latch=tau_latch,
            tau_core=tau_core,
            max_trap_penalty=0.15,
            hub_clearance_margin=0.06,
            max_cluster_size=28,
            max_provenance_hops=2,
        )
        for cl in pivot_cls:
            pivot_sizes.append(len(cl))
            cl_sorted = sorted(cl, key=lambda g: chron[g])
            cl_roles = dict(roles)
            if len(cl_sorted) >= 2:
                cl_roles[cl_sorted[0]] = "OPENING"
                cl_roles[cl_sorted[-1]] = "CLOSING"
            ring, piv = compile_role_concentric_ring(
                cl, pivot_scores, cl_roles, authors, tok_sets, chron_order=chron, core_degree_pivot=True
            )
            folded = fold_ring_for_causal_view(ring, piv)
            causal_fold_total += 1
            if sorted(folded) == sorted(ring) and (not ring or folded[0] == piv):
                causal_fold_verified += 1
            pivot_ring_index.add_ring(ring, piv)

    layout_rings = build_pred_order_rings(pivot_ring_index, pred_orders, chron) if pred_orders else {}

    # Semantic-Chunked Dense RAG baseline (1D embedding-boundary splitting per log stream)
    sem_units = [{"id": u["gid"], "source": u["log"], "text": u["body"]} for u in units_list]
    sem_chunks = semantic_passage_chunk(sem_units, vecs, max_units_per_chunk=4, drop_percentile=25.0)
    sem_index = SemanticChunkDenseIndex(sem_chunks, vecs)

    bm25 = OkapiBM25Index(texts, k1=1.5, b=0.75)
    cos_all = q_vecs @ vecs.T

    stream_pos = {}
    for stem, gids in log_streams.items():
        for pos, gid in enumerate(gids):
            stream_pos[gid] = (stem, pos)

    def pos_win(seed: int, k: int) -> list[int]:
        stem, pos = stream_pos[seed]
        st = log_streams[stem]
        half = (k - 1) // 2
        start = max(0, pos - half)
        end = min(len(st), start + k)
        start = max(0, end - k)
        return st[start:end]

    arm_names = (
        "okapi_bm25",
        "flat_frozen_cosine",
        "positional_window",
        "semantic_chunked_dense_rag",
        "strict_latch_rings",
        "pivot_witnessed_concentric_rings",
    )
    if pred_orders:
        arm_names = arm_names + tuple(arm["name"] for arm in pred_orders)
    if thread_aware_baseline:
        arm_names = arm_names + ("thread_chain_seed_expand",)
    out_by_k: dict[str, Any] = {}
    hits_by_k: dict[str, Any] = {}
    for k in ks:
        arms_acc = {
            m: {"q": 0, "latch": 0, "joint": 0, "lowQ": 0, "lowLatch": 0, "lowJoint": 0}
            for m in arm_names
        }
        closure_hits = {m: {"latch": [], "joint": []} for m in arm_names}
        for qi, qrow in enumerate(eval_queries):
            opener, latch, pivot = qrow["opener"], qrow["latch"], qrow["pivot"]
            low_ov = qrow["lowOverlap"]

            bm_top = bm25.topk(qrow["query"], k)
            dense_order = np.argsort(-cos_all[qi])[: max(k, 12)].tolist()
            dense_top = dense_order[:k]
            win_top = pos_win(dense_order[0], k)
            sem_top = sem_index.retrieve_units(q_vecs[qi], k)
            strict_sel, _ = strict_ring_index.retrieve(dense_order[0], k, dense_order)
            pivot_sel, _ = pivot_ring_index.retrieve(dense_order[0], k, dense_order)

            arm_sels = [
                ("okapi_bm25", bm_top),
                ("flat_frozen_cosine", dense_top),
                ("positional_window", win_top),
                ("semantic_chunked_dense_rag", sem_top),
                ("strict_latch_rings", strict_sel),
                ("pivot_witnessed_concentric_rings", pivot_sel),
            ]
            for arm in (pred_orders or []):
                arm_sels.append((arm["name"], pred_layout_retrieve(
                    pivot_ring_index, layout_rings, arm["name"], dense_order[0], k, dense_order
                )))
            if thread_aware_baseline:
                chain_seed = dense_order[0]
                thread_sel = layout_walk(
                    chain_expanded_order(chain_seed, chain_adj, chron), chain_seed, k, dense_order
                )
                assert len(thread_sel) == k, "thread-aware baseline must return exactly k units"
                arm_sels.append(("thread_chain_seed_expand", thread_sel))
            for m, sel in arm_sels:
                cred = set(sel) - {opener}
                hl = int(latch in cred)
                hj = int(hl and (pivot in cred))
                st = arms_acc[m]
                st["q"] += 1
                st["latch"] += hl
                st["joint"] += hj
                if low_ov:
                    st["lowQ"] += 1
                    st["lowLatch"] += hl
                    st["lowJoint"] += hj
                closure_hits[m]["latch"].append(hl)
                closure_hits[m]["joint"].append(hj)

        per_k = {
            m: {
                "closingFixRecall": round(st["latch"] / st["q"], 6),
                "completePairPivotPlusFixRecall": round(st["joint"] / st["q"], 6),
                "lowOverlapClosingFixRecall": round(st["lowLatch"] / st["lowQ"], 6),
                "lowOverlapCompletePairRecall": round(st["lowJoint"] / st["lowQ"], 6),
            }
            for m, st in arms_acc.items()
        }
        out_by_k[f"k={k}"] = per_k
        hits_by_k[f"k={k}"] = closure_hits

    return {
        "queries": len(eval_queries),
        "lowOverlapQueries": sum(1 for q in eval_queries if q["lowOverlap"]),
        "lowOverlapFlags": [bool(q["lowOverlap"]) for q in eval_queries],
        "replyChainPairs": reply_chain_pair_count,
        "perQueryHits": hits_by_k,
        "semanticChunksCount": len(sem_chunks),
        "causalFoldMultisetVerified": causal_fold_verified == causal_fold_total,
        "causalFoldRingsChecked": causal_fold_total,
        "clusters": {
            "strictLatch": {
                "count": len(strict_sizes),
                "size3Plus": sum(1 for s in strict_sizes if s >= 3),
                "sizeMax": max(strict_sizes) if strict_sizes else 0,
            },
            "pivotWitnessed": {
                "count": len(pivot_sizes),
                "size3Plus": sum(1 for s in pivot_sizes if s >= 3),
                "sizeMax": max(pivot_sizes) if pivot_sizes else 0,
            },
        },
        "results": out_by_k,
    }


# ---------------------------------------------------------------------------
# Benchmark 2: Stack Exchange SQA Held-Out Multi-Unit Threads (865 queries)
# ---------------------------------------------------------------------------

def run_se_sqa_bench(
    se_corpus_dir: Path,
    evalq_jsonl: Path,
    encoder_name: str,
    ro_cache_dir: Path,
    rw_cache_dir: Path,
    ks: tuple[int, ...] = (4, 6),
    pred_orders: list[dict[str, Any]] | None = None,
    assign_floor: float = 0.28,
    witness_attach: float = 0.52,
    rescue_floor: float = 0.50,
) -> dict[str, Any]:
    dj_mod = load_module("weft_dj_se2", ROOT / "scripts" / "run-weft-dual-judge-bench.py")

    units = json.loads((se_corpus_dir / "units.json").read_text(encoding="utf-8"))
    threads = json.loads((se_corpus_dir / "threads.json").read_text(encoding="utf-8"))
    splits = json.loads((se_corpus_dir / "splits.json").read_text(encoding="utf-8"))
    eval_threads = set(splits["evalThreadKeys"])

    eval_unit_records = sorted(
        (u for u in units.values() if u["thread"] in eval_threads),
        key=lambda u: (u["theme"], u.get("createdAt") or "", u["key"]),
    )
    eval_keys = [u["key"] for u in eval_unit_records]
    key_to_gid = {k: i for i, k in enumerate(eval_keys)}
    bodies = [u["text"] for u in eval_unit_records]
    authors = {i: u.get("userId") for i, u in enumerate(eval_unit_records)}
    tok_sets = {i: set(tokenize(b)) for i, b in enumerate(bodies)}
    utypes = [u["type"] for u in eval_unit_records]
    chron = {i: (eval_unit_records[i].get("createdAt") or "", i) for i in range(len(eval_unit_records))}

    def parse_ts(s: str | None) -> float | None:
        if not s:
            return None
        try:
            return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None

    ts_list = [parse_ts(u.get("createdAt")) for u in eval_unit_records]

    slug = encoder_name.replace("/", "--")
    vecs = embed_texts_cpu(
        encoder_name,
        bodies,
        rw_cache_dir / f"se-sqa-units-{slug}.fp16.npy",
        read_only_fallback_cache=ro_cache_dir / f"se-sqa-units-{slug}.fp16.npy",
        max_length=256,
    )

    s2_sets: list[set[str]] = []
    roles: dict[int, str] = {}
    for gid, b in enumerate(bodies):
        ext = dj_mod.extract_technical_and_vault_anchors(b)
        s2_sets.append(set(ext["s2"]) | set(ext["s1"]))
        if utypes[gid] == "question":
            roles[gid] = "OPENING"
        elif utypes[gid] == "answer":
            roles[gid] = "CLOSING"
        else:
            roles[gid] = "PIVOT"

    df = Counter(a for s in s2_sets for a in s)
    keep = {a for a, c in df.items() if 2 <= c <= max(3, int(0.03 * len(bodies)))}
    idf = {a: math.log((len(bodies) + 1.0) / (df[a] + 0.5)) for a in keep}

    by_theme: dict[str, list[int]] = defaultdict(list)
    for gid, u in enumerate(eval_unit_records):
        by_theme[u["theme"]].append(gid)

    strict_ring_index = RingKnowledgeIndex()
    pivot_ring_index = RingKnowledgeIndex()
    strict_sizes: list[int] = []
    pivot_sizes: list[int] = []
    causal_fold_verified = 0
    causal_fold_total = 0

    for _theme, tgids in sorted(by_theme.items()):
        q_nodes = [g for g in tgids if utypes[g] == "question"]
        non_q_nodes = [g for g in tgids if utypes[g] != "question"]
        if not q_nodes:
            for g in tgids:
                strict_ring_index.add_ring([g], g)
                pivot_ring_index.add_ring([g], g)
            continue

        assigned_strict: dict[int, list[tuple[int, float]]] = {q: [] for q in q_nodes}
        assigned_pivot: dict[int, list[tuple[int, float]]] = {q: [] for q in q_nodes}
        pair_scores: dict[tuple[int, int], float] = {}
        unassigned_non_q: list[int] = []

        q_mat = vecs[q_nodes]
        for u in non_q_nodes:
            tu = ts_list[u]
            su_anchors = s2_sets[u] & keep
            sims = q_mat @ vecs[u]
            best_q = None
            best_sc = -1e9
            for idx_q, qg in enumerate(q_nodes):
                tq = ts_list[qg]
                if tu is not None and tq is not None:
                    dt_hours = (tu - tq) / 3600.0
                    if dt_hours < -0.05:
                        continue
                    t_bonus = 0.34 / (1.0 + math.log1p(max(0.0, dt_hours)))
                else:
                    t_bonus = 0.0

                sq_anchors = s2_sets[qg] & keep
                shared_idf = sum(idf[a] for a in (su_anchors & sq_anchors))
                a_bonus = min(0.32, 0.045 * shared_idf)
                sc = float(sims[idx_q]) + t_bonus + a_bonus
                if sc > best_sc:
                    best_sc = sc
                    best_q = qg

            if best_q is not None and best_sc >= assign_floor:
                assigned_strict[best_q].append((u, best_sc))
                assigned_pivot[best_q].append((u, best_sc))
                pair_scores[(min(best_q, u), max(best_q, u))] = min(1.0, best_sc)
            else:
                strict_ring_index.add_ring([u], u)
                strict_sizes.append(1)
                unassigned_non_q.append(u)

        # Pivot-Witnessed Second-Hop Rescue for low-overlap unassigned CLOSING answers
        # bridged through an attached witness X (`score(Q, X) >= 0.52` and `score(X, u) >= 0.50`)
        # Strictly additive: rescued units never evict primary attachments!
        attached_witnesses: list[tuple[int, int, float]] = []
        for qg, items in assigned_pivot.items():
            for w_gid, w_sc in items:
                if w_sc >= witness_attach:
                    attached_witnesses.append((w_gid, qg, w_sc))

        rescued_pivot: dict[int, list[tuple[int, float]]] = {q: [] for q in q_nodes}
        if attached_witnesses and unassigned_non_q:
            w_gids = [w[0] for w in attached_witnesses]
            w_mat = vecs[w_gids]
            for u in unassigned_non_q:
                if roles.get(u) != "CLOSING":
                    pivot_ring_index.add_ring([u], u)
                    pivot_sizes.append(1)
                    continue
                tu = ts_list[u]
                su_anchors = s2_sets[u] & keep
                w_sims = w_mat @ vecs[u]
                best_q_w = None
                best_w_sc = -1e9
                second_w_sc = -1e9
                for idx_w, (wg, qg, _qsc) in enumerate(attached_witnesses):
                    tq = ts_list[qg]
                    tw = ts_list[wg]
                    if tu is not None and tq is not None and (tu - tq) / 3600.0 < -0.05:
                        continue
                    dt_w = abs((tu - tw) / 3600.0) if (tu is not None and tw is not None) else 24.0
                    t_b = 0.22 / (1.0 + math.log1p(dt_w))
                    shared_idf = sum(idf[a] for a in (su_anchors & (s2_sets[wg] & keep)))
                    a_b = min(0.32, 0.05 * shared_idf)
                    sc_w = float(w_sims[idx_w]) + t_b + a_b
                    if sc_w > best_w_sc:
                        if best_q_w is not None and qg != best_q_w:
                            second_w_sc = max(second_w_sc, best_w_sc)
                        best_w_sc = sc_w
                        best_q_w = qg
                    elif qg != best_q_w and sc_w > second_w_sc:
                        second_w_sc = sc_w

                if (
                    best_q_w is not None
                    and best_w_sc >= rescue_floor
                    and (best_w_sc - max(0.0, second_w_sc)) >= 0.06
                    and lexical_inversion_and_swap_penalty(bodies[best_q_w], bodies[u]) < 0.15
                ):
                    rescued_pivot[best_q_w].append((u, best_w_sc))
                    pair_scores[(min(best_q_w, u), max(best_q_w, u))] = min(1.0, best_w_sc)
                else:
                    pivot_ring_index.add_ring([u], u)
                    pivot_sizes.append(1)
        else:
            for u in unassigned_non_q:
                pivot_ring_index.add_ring([u], u)
                pivot_sizes.append(1)

        for qg in q_nodes:
            # Strict-Latch baseline ring
            att_s = sorted(assigned_strict[qg], key=lambda item: -item[1])[:12]
            cl_s = [qg] + [u for u, _ in att_s]
            ps_local = dict(pair_scores)
            for i_a in range(len(cl_s)):
                for i_b in range(i_a + 1, len(cl_s)):
                    ua, ub = cl_s[i_a], cl_s[i_b]
                    pk_k = (ua, ub) if ua < ub else (ub, ua)
                    if pk_k not in ps_local:
                        ps_local[pk_k] = max(0.30, float(vecs[ua] @ vecs[ub]))
            strict_sizes.append(len(cl_s))
            ring_s, piv_s = compile_role_concentric_ring(
                cl_s, ps_local, roles, authors, tok_sets, chron_order=chron
            )
            strict_ring_index.add_ring(ring_s, piv_s)

            # Pivot-Witnessed Concentric Ring (strictly additive over primary attachments)
            att_p = sorted(assigned_pivot[qg], key=lambda item: -item[1])[:12]
            resc_p = sorted(rescued_pivot[qg], key=lambda item: -item[1])[:2]
            cl_p = [qg] + [u for u, _ in att_p] + [u for u, _ in resc_p]
            for i_a in range(len(cl_p)):
                for i_b in range(i_a + 1, len(cl_p)):
                    ua, ub = cl_p[i_a], cl_p[i_b]
                    pk_k = (ua, ub) if ua < ub else (ub, ua)
                    if pk_k not in ps_local:
                        ps_local[pk_k] = max(0.30, float(vecs[ua] @ vecs[ub]))
            pivot_sizes.append(len(cl_p))
            ring_p, piv_p = compile_role_concentric_ring(
                cl_p, ps_local, roles, authors, tok_sets, chron_order=chron
            )
            folded = fold_ring_for_causal_view(ring_p, piv_p)
            causal_fold_total += 1
            if sorted(folded) == sorted(ring_p) and (not ring_p or folded[0] == piv_p):
                causal_fold_verified += 1
            pivot_ring_index.add_ring(ring_p, piv_p)

    layout_rings = build_pred_order_rings(pivot_ring_index, pred_orders, chron) if pred_orders else {}

    # Load 865 multi-unit SE eval questions
    eval_qs = []
    with evalq_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            tid = row["threadKey"]
            if tid not in eval_threads:
                continue
            t_keys = threads[tid]["unitKeys"]
            if len(t_keys) < 4:
                continue
            ans_gids = [
                key_to_gid[k]
                for k in t_keys
                if k in key_to_gid and eval_unit_records[key_to_gid[k]]["type"] == "answer"
            ]
            if not ans_gids:
                continue
            best_ans = max(ans_gids, key=lambda g: (eval_unit_records[g]["score"], -g))
            q_gids = [
                key_to_gid[k]
                for k in t_keys
                if k in key_to_gid and eval_unit_records[key_to_gid[k]]["type"] == "question"
            ]
            q_author = eval_unit_records[q_gids[0]]["userId"] if q_gids else None
            eval_qs.append({
                "id": row["id"],
                "theme": row["theme"],
                "question": row["question"],
                "bestAns": best_ans,
                "allAns": set(ans_gids),
                "qAuthor": q_author,
            })
    eval_qs.sort(key=lambda r: (r["theme"], r["id"]))

    q_vecs = embed_texts_cpu(
        encoder_name,
        [q["question"] for q in eval_qs],
        rw_cache_dir / f"se-sqa-queries-{slug}.fp16.npy",
        read_only_fallback_cache=ro_cache_dir / f"se-sqa-queries-{slug}.fp16.npy",
        max_length=256,
    )

    sem_units = [
        {"id": gid, "source": eval_unit_records[gid]["theme"], "text": bodies[gid]}
        for gid in range(len(eval_unit_records))
    ]
    sem_chunks = semantic_passage_chunk(sem_units, vecs, max_units_per_chunk=4, drop_percentile=25.0)
    sem_index = SemanticChunkDenseIndex(sem_chunks, vecs)

    bm25 = OkapiBM25Index(bodies, k1=1.5, b=0.75)
    cos_all = q_vecs @ vecs.T

    def pos_win(seed: int, k: int) -> list[int]:
        half = (k - 1) // 2
        start = max(0, seed - half)
        end = min(len(eval_unit_records), start + k)
        start = max(0, end - k)
        return list(range(start, end))

    arm_names = (
        "okapi_bm25",
        "flat_frozen_cosine",
        "positional_window",
        "semantic_chunked_dense_rag",
        "strict_latch_rings",
        "pivot_witnessed_concentric_rings",
    )
    if pred_orders:
        arm_names = arm_names + tuple(arm["name"] for arm in pred_orders)
    out_by_k: dict[str, Any] = {}
    hits_by_k: dict[str, Any] = {}
    for k in ks:
        arms_acc = {m: {"q": 0, "anyAns": 0, "bestAns": 0, "authDisj": 0} for m in arm_names}
        closure_hits = {m: {"anyAns": [], "bestAns": [], "authDisj": []} for m in arm_names}
        for qi, qrow in enumerate(eval_qs):
            bm_top = bm25.topk(qrow["question"], k)
            dense_order = np.argsort(-cos_all[qi])[: max(k, 12)].tolist()
            dense_top = dense_order[:k]
            win_top = pos_win(bm_top[0], k)
            sem_top = sem_index.retrieve_units(q_vecs[qi], k)
            strict_sel, _ = strict_ring_index.retrieve(dense_order[0], k, dense_order)
            pivot_sel, _ = pivot_ring_index.retrieve(dense_order[0], k, dense_order)

            arm_sels = [
                ("okapi_bm25", bm_top),
                ("flat_frozen_cosine", dense_top),
                ("positional_window", win_top),
                ("semantic_chunked_dense_rag", sem_top),
                ("strict_latch_rings", strict_sel),
                ("pivot_witnessed_concentric_rings", pivot_sel),
            ]
            for arm in (pred_orders or []):
                arm_sels.append((arm["name"], pred_layout_retrieve(
                    pivot_ring_index, layout_rings, arm["name"], dense_order[0], k, dense_order
                )))
            for m, sel in arm_sels:
                ss = set(sel)
                st = arms_acc[m]
                any_ans = int(bool(ss & qrow["allAns"]))
                best_ans = int(qrow["bestAns"] in ss)
                auth_disj = int(
                    any(authors[u] is not None and authors[u] != qrow["qAuthor"] for u in (ss & qrow["allAns"]))
                )
                st["q"] += 1
                st["anyAns"] += any_ans
                st["bestAns"] += best_ans
                st["authDisj"] += auth_disj
                closure_hits[m]["anyAns"].append(any_ans)
                closure_hits[m]["bestAns"].append(best_ans)
                closure_hits[m]["authDisj"].append(auth_disj)

        per_k = {
            m: {
                "anyAnswerRecall": round(st["anyAns"] / st["q"], 6),
                "bestAnswerRecall": round(st["bestAns"] / st["q"], 6),
                "authorDisjointCounterpartCoverage": round(st["authDisj"] / st["q"], 6),
            }
            for m, st in arms_acc.items()
        }
        out_by_k[f"k={k}"] = per_k
        hits_by_k[f"k={k}"] = closure_hits

    return {
        "evalUnits": len(eval_unit_records),
        "queries": len(eval_qs),
        "perQueryHits": hits_by_k,
        "semanticChunksCount": len(sem_chunks),
        "causalFoldMultisetVerified": causal_fold_verified == causal_fold_total,
        "causalFoldRingsChecked": causal_fold_total,
        "clusters": {
            "strictLatch": {
                "count": len(strict_sizes),
                "size4Plus": sum(1 for s in strict_sizes if s >= 4),
                "sizeMax": max(strict_sizes) if strict_sizes else 0,
            },
            "pivotWitnessed": {
                "count": len(pivot_sizes),
                "size4Plus": sum(1 for s in pivot_sizes if s >= 4),
                "sizeMax": max(pivot_sizes) if pivot_sizes else 0,
            },
        },
        "results": out_by_k,
    }


# ---------------------------------------------------------------------------
# Benchmark 3: Estates v5 Held-Out Cross-Department Counterpart Closure
# ---------------------------------------------------------------------------

def run_estates_v5_bench(
    estates_path: Path,
    encoder_name: str,
    rw_cache_dir: Path,
    ks: tuple[int, ...] = (4, 6),
) -> dict[str, Any]:
    dj_mod = load_module("weft_dj_est", ROOT / "scripts" / "run-weft-dual-judge-bench.py")
    ej_mod = load_module("weft_ej_est", ROOT / "scripts" / "run-weft-enterprise-judge-bench.py")

    rows: list[dict[str, Any]] = []
    with estates_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))

    # Extract unique unit metadata (docId, department, theme) without ever leaking theme into sort order
    unit_meta: dict[str, dict[str, Any]] = {}
    for r in rows:
        prov = r.get("provenance") or {}
        docs = prov.get("docIds") or [None, None]
        depts = prov.get("departments") or [None, None]
        themes = prov.get("themes") or [None, None]
        for side_i, field in ((0, "textA"), (1, "textB")):
            txt = str(r[field])
            if txt not in unit_meta:
                doc_id = docs[side_i] if isinstance(docs, list) and len(docs) > side_i else None
                dept = depts[side_i] if isinstance(depts, list) and len(depts) > side_i else None
                theme = themes[side_i] if isinstance(themes, list) and len(themes) > side_i else None
                unit_meta[txt] = {
                    "docId": str(doc_id or f"doc_{len(unit_meta)}"),
                    "dept": str(dept or "unknown"),
                    "theme": str(theme or "unknown"),
                }

    # Canonical sorted order matches `estates_heldout-ner-split.json` (read-only Vision Pillar 2 NER split)
    unique_texts = sorted(unit_meta.keys())
    n_u = len(unique_texts)
    ner_cache = Path("D:/weft-v2-corpora/loco-cache/enterprise-dual-cache/estates_heldout-ner-split.json")
    if ner_cache.is_file():
        ner_data = json.loads(ner_cache.read_text(encoding="utf-8"))
        if len(ner_data.get("neutral_texts", [])) == n_u:
            k1_by_text = {unique_texts[i]: ner_data["k1"][i] for i in range(n_u)}
            person_by_text = {unique_texts[i]: ner_data["person"][i] for i in range(n_u)}
            neutral_by_text = {unique_texts[i]: ner_data["neutral_texts"][i] for i in range(n_u)}
        else:
            k1_by_text = {t: [] for t in unique_texts}
            person_by_text = {t: [] for t in unique_texts}
            neutral_by_text = {t: PII_IDENTITY_RE.sub("participant", t) for t in unique_texts}
    else:
        k1_by_text = {t: [] for t in unique_texts}
        person_by_text = {t: [] for t in unique_texts}
        neutral_by_text = {t: PII_IDENTITY_RE.sub("participant", t) for t in unique_texts}

    # Natural enterprise silo stream order: (department, sha256(text)) — zero theme-ID sort leak!
    ordered_texts = sorted(
        unique_texts,
        key=lambda t: (unit_meta[t]["dept"], hashlib.sha256(t.encode("utf-8")).hexdigest()),
    )
    t2i = {t: i for i, t in enumerate(ordered_texts)}

    neutral_texts = [neutral_by_text[t] for t in ordered_texts]
    k1_docs = [k1_by_text[t] for t in ordered_texts]
    person_docs = [person_by_text[t] for t in ordered_texts]

    slug = encoder_name.replace("/", "--")
    vecs = embed_texts_cpu(
        encoder_name,
        neutral_texts,
        rw_cache_dir / f"estates-v5-dept-neutral-{slug}.fp16.npy",
        max_length=256,
    )

    tok_sets = {i: set(tokenize(t)) for i, t in enumerate(ordered_texts)}
    authors = {i: unit_meta[t]["dept"] for i, t in enumerate(ordered_texts)}
    unit_themes = [unit_meta[t]["theme"] for t in ordered_texts]
    unit_docs = [unit_meta[t]["docId"] for t in ordered_texts]
    texts_by_id = {i: ordered_texts[i] for i in range(n_u)}
    roles = {i: dj_mod.classify_discourse_role(ordered_texts[i]) for i in range(n_u)}

    # Build sparse candidate graph (top-24 dense + shared K1/S2 anchors) and score with proven Dual-Substrate Judge
    cos_mat = (vecs @ vecs.T).astype(np.float64)
    cand_pairs_set: set[tuple[int, int]] = set()
    for i in range(n_u):
        top_n = np.argsort(-cos_mat[i])[:25]
        for j in top_n:
            j = int(j)
            if j != i:
                cand_pairs_set.add((i, j) if i < j else (j, i))

    pair_idx = [(t2i[str(r["textA"])], t2i[str(r["textB"])]) for r in rows]
    for u, v in pair_idx:
        if u != v:
            cand_pairs_set.add((u, v) if u < v else (v, u))

    cand_pairs_list = sorted(cand_pairs_set)
    dual_cand_scores = ej_mod.score_enterprise_pairs_dual_graph(
        texts=ordered_texts,
        doc_vecs=vecs,
        pair_indices=cand_pairs_list,
        k1_docs=k1_docs,
        person_docs=person_docs,
        min_df=2,
        max_df_share=0.06,
    )

    # Normalize Dual-Substrate scores to [0, 1] for clustering thresholds while preserving exact rank order
    s_min = float(np.percentile(dual_cand_scores, 5))
    s_max = float(np.percentile(dual_cand_scores, 99.5))
    span = max(1e-6, s_max - s_min)
    pair_scores: dict[tuple[int, int], float] = {}
    raw_dual_map: dict[tuple[int, int], float] = {}
    for (u, v), raw_s in zip(cand_pairs_list, dual_cand_scores):
        raw_dual_map[(u, v)] = float(raw_s)
        norm_s = max(0.0, min(1.0, (float(raw_s) - s_min) / span))
        if norm_s >= 0.25:
            pair_scores[(u, v)] = norm_s

    node_ids = list(range(n_u))
    strict_cls = strict_latch_cluster(node_ids, pair_scores, tau_pivot=0.68, tau_latch=0.45)
    pivot_cls = pivot_witnessed_cluster(
        node_ids=node_ids,
        pair_scores=pair_scores,
        roles=roles,
        texts=texts_by_id,
        tau_pivot=0.68,
        tau_latch=0.45,
        tau_core=0.62,
        max_trap_penalty=0.15,
        hub_clearance_margin=0.08,
        max_cluster_size=24,
    )

    strict_ring_index = RingKnowledgeIndex()
    for cl in strict_cls:
        ring, piv = compile_role_concentric_ring(cl, pair_scores, roles, authors, tok_sets)
        strict_ring_index.add_ring(ring, piv)

    pivot_ring_index = RingKnowledgeIndex()
    causal_fold_ok = True
    for cl in pivot_cls:
        ring, piv = compile_role_concentric_ring(cl, pair_scores, roles, authors, tok_sets)
        folded = fold_ring_for_causal_view(ring, piv)
        if sorted(folded) != sorted(ring) or (ring and folded[0] != piv):
            causal_fold_ok = False
        pivot_ring_index.add_ring(ring, piv)

    # Semantic passage chunking (never crosses distinct source documents!)
    sem_units = [
        {"id": i, "source": unit_docs[i], "text": ordered_texts[i]}
        for i in range(n_u)
    ]
    sem_chunks = semantic_passage_chunk(sem_units, vecs, max_units_per_chunk=4, drop_percentile=25.0)
    sem_index = SemanticChunkDenseIndex(sem_chunks, vecs)

    bm25 = OkapiBM25Index(ordered_texts, k1=1.5, b=0.75)

    # Held-out pairwise PR-AUC (overall & low-overlap Jaccard <= 0.15)
    labels = np.array([str(r["label"]) == "positive" for r in rows], dtype=bool)
    pair_jacc = np.array(
        [jaccard_tokens(tok_sets[u], tok_sets[v]) for u, v in pair_idx], dtype=np.float64
    )
    low_mask = pair_jacc <= 0.15

    bm_pair_scores = np.array(
        [float(bm25.score_query(ordered_texts[u])[v]) for u, v in pair_idx], dtype=np.float64
    )
    cos_pair_scores = np.array([float(cos_mat[u, v]) for u, v in pair_idx], dtype=np.float64)
    dual_pair_scores = np.array(
        [raw_dual_map[(u, v) if u < v else (v, u)] if u != v else 1.0 for u, v in pair_idx],
        dtype=np.float64,
    )
    strict_pair_scores = np.array(
        [
            dual_pair_scores[idx]
            + (0.04 if strict_ring_index.unit_to_ring.get(u) == strict_ring_index.unit_to_ring.get(v) else 0.0)
            for idx, (u, v) in enumerate(pair_idx)
        ],
        dtype=np.float64,
    )
    pivot_pair_scores = np.array(
        [
            dual_pair_scores[idx]
            + (0.04 if pivot_ring_index.unit_to_ring.get(u) == pivot_ring_index.unit_to_ring.get(v) else 0.0)
            for idx, (u, v) in enumerate(pair_idx)
        ],
        dtype=np.float64,
    )

    def pos_win(seed: int, k: int) -> list[int]:
        half = (k - 1) // 2
        start = max(0, seed - half)
        end = min(n_u, start + k)
        start = max(0, end - k)
        return list(range(start, end))

    # Cross-Department, Cross-Document Same-Theme Counterpart Recall@k (zero theme-ID leakage!)
    # Every positive Estates counterpart lives in a different doc; measure hitting a cross-dept,
    # cross-doc same-theme counterpart (and low-overlap Jaccard <= 0.15 cross-dept counterpart) in top-k!
    arm_names = (
        "okapi_bm25",
        "flat_frozen_cosine",
        "positional_window",
        "semantic_chunked_dense_rag",
        "strict_latch_rings",
        "pivot_witnessed_concentric_rings",
    )
    out_by_k: dict[str, Any] = {}
    for k in ks:
        acc = {m: {"q": 0, "hit": 0, "lowHit": 0} for m in arm_names}
        for q_uid in range(n_u):
            q_theme = unit_themes[q_uid]
            q_dept = authors[q_uid]
            q_doc = unit_docs[q_uid]

            bm_cand = [u for u in bm25.topk(ordered_texts[q_uid], k + 2) if u != q_uid][:k]
            dense_full = [int(u) for u in np.argsort(-cos_mat[q_uid])[: max(k + 8, 16)] if int(u) != q_uid]
            dense_cand = dense_full[:k]
            win_cand = [u for u in pos_win(q_uid, k + 1) if u != q_uid][:k]
            sem_cand = [u for u in sem_index.retrieve_units(vecs[q_uid], k + 2) if u != q_uid][:k]
            # Stage-2 Dual-Substrate Judge candidate ranking for ring fallback
            dual_cands = sorted(
                (
                    (raw_dual_map.get((q_uid, u) if q_uid < u else (u, q_uid), float(cos_mat[q_uid, u])), u)
                    for u in dense_full
                ),
                key=lambda item: (-item[0], item[1]),
            )
            dual_fallback = [u for _, u in dual_cands]
            strict_raw, _ = strict_ring_index.retrieve(q_uid, k + 1, dual_fallback)
            strict_cand = [u for u in strict_raw if u != q_uid][:k]
            pivot_raw, _ = pivot_ring_index.retrieve(q_uid, k + 1, dual_fallback)
            pivot_cand = [u for u in pivot_raw if u != q_uid][:k]

            for m, sel in (
                ("okapi_bm25", bm_cand),
                ("flat_frozen_cosine", dense_cand),
                ("positional_window", win_cand),
                ("semantic_chunked_dense_rag", sem_cand),
                ("strict_latch_rings", strict_cand),
                ("pivot_witnessed_concentric_rings", pivot_cand),
            ):
                st = acc[m]
                st["q"] += 1
                cross_hits = [
                    u for u in sel
                    if unit_themes[u] == q_theme and authors[u] != q_dept and unit_docs[u] != q_doc
                ]
                st["hit"] += int(bool(cross_hits))
                st["lowHit"] += int(any(jaccard_tokens(tok_sets[q_uid], tok_sets[u]) <= 0.15 for u in cross_hits))

        out_by_k[f"k={k}"] = {
            m: {
                "counterpartRecall": round(st["hit"] / max(1, st["q"]), 6),
                "lowOverlapCounterpartRecall": round(st["lowHit"] / max(1, st["q"]), 6),
            }
            for m, st in acc.items()
        }

    return {
        "pairs": len(rows),
        "positives": int(labels.sum()),
        "uniqueUnits": n_u,
        "lowOverlapJaccardLe015Pairs": int(low_mask.sum()),
        "semanticChunksCount": len(sem_chunks),
        "causalFoldMultisetVerified": causal_fold_ok,
        "sha256": sha256_file(estates_path),
        "pairwisePrAuc": {
            "okapi_bm25": {
                "prAuc": round(compute_pr_auc(labels, bm_pair_scores), 6),
                "lowOverlapPrAuc": round(compute_pr_auc(labels[low_mask], bm_pair_scores[low_mask]), 6),
            },
            "flat_frozen_cosine": {
                "prAuc": round(compute_pr_auc(labels, cos_pair_scores), 6),
                "lowOverlapPrAuc": round(compute_pr_auc(labels[low_mask], cos_pair_scores[low_mask]), 6),
            },
            "strict_latch_rings": {
                "prAuc": round(compute_pr_auc(labels, strict_pair_scores), 6),
                "lowOverlapPrAuc": round(compute_pr_auc(labels[low_mask], strict_pair_scores[low_mask]), 6),
            },
            "pivot_witnessed_concentric_rings": {
                "prAuc": round(compute_pr_auc(labels, pivot_pair_scores), 6),
                "lowOverlapPrAuc": round(compute_pr_auc(labels[low_mask], pivot_pair_scores[low_mask]), 6),
            },
        },
        "results": out_by_k,
    }


# ---------------------------------------------------------------------------
# Benchmark 4: Slice S4 Adversarial Lexical-Trap Guard (PAWS-X + Estates)
# ---------------------------------------------------------------------------

def run_slice_s4_trap_guard(
    pawsx_path: Path,
    estates_path: Path,
    encoder_name: str,
    ro_cache_dir: Path,
    rw_cache_dir: Path,
) -> dict[str, Any]:
    def read_jsonl(p: Path) -> list[dict[str, Any]]:
        out = []
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    out.append(json.loads(line))
        return out

    paws_rows = read_jsonl(pawsx_path)
    est_rows = read_jsonl(estates_path)

    trap_rows: list[tuple[str, str, str]] = []
    pos_control_rows: list[tuple[str, str, str]] = []

    for src_name, rlist in (("pawsx_en", paws_rows), ("estates_heldout", est_rows)):
        for r in rlist:
            ta, tb = str(r["textA"]), str(r["textB"])
            j = jaccard_tokens(set(tokenize(ta)), set(tokenize(tb)))
            min_j = 0.40 if src_name == "pawsx_en" else 0.18
            if r["label"] == "negative" and j >= min_j:
                trap_rows.append((src_name, ta, tb))
            elif r["label"] == "positive":
                pos_control_rows.append((src_name, ta, tb))

    all_u = sorted({t for _, a, b in (trap_rows + pos_control_rows) for t in (a, b)})
    t2i = {t: i for i, t in enumerate(all_u)}
    slug = encoder_name.replace("/", "--")
    vecs = embed_texts_cpu(
        encoder_name,
        all_u,
        rw_cache_dir / f"s4-traps-{slug}.fp16.npy",
        read_only_fallback_cache=ro_cache_dir / f"s4-traps-{slug}.fp16.npy",
        max_length=256,
    )

    TAU_MERGE = 0.75
    naive_false = 0
    strict_false = 0
    pivot_direct_false = 0
    pivot_adversarial_hub_false = 0

    per_source: dict[str, dict[str, int]] = defaultdict(
        lambda: {"traps": 0, "naiveFalse": 0, "strictFalse": 0, "pivotDirectFalse": 0, "pivotAdvHubFalse": 0}
    )

    for src, ta, tb in trap_rows:
        c = float(vecs[t2i[ta]] @ vecs[t2i[tb]])
        pen = lexical_inversion_and_swap_penalty(ta, tb)

        naive_m = c >= TAU_MERGE
        strict_m = (c - pen) >= TAU_MERGE and pen < 0.15

        # Run actual pivot_witnessed_cluster on (ta, tb) directly at operating threshold TAU_MERGE
        cls_direct = pivot_witnessed_cluster(
            node_ids=[0, 1],
            pair_scores={(0, 1): max(0.0, c - pen)},
            roles={0: "OPENING", 1: "CLOSING"},
            texts={0: ta, 1: tb},
            tau_pivot=TAU_MERGE,
            tau_latch=TAU_MERGE,
            tau_core=TAU_MERGE,
            max_trap_penalty=0.15,
        )
        piv_direct_m = any(0 in cl and 1 in cl for cl in cls_direct)

        # Worst-case adversarial stress test: inject a synthetic neutral witness X (id=2)
        # strongly attached to BOTH trap units (score=0.88) to verify pivot closure still blocks
        # high-overlap traps via the hard cross-pair trap veto!
        cls_adv = pivot_witnessed_cluster(
            node_ids=[0, 1, 2],
            pair_scores={(0, 1): max(0.0, c - pen), (0, 2): 0.88 if c >= TAU_MERGE else 0.0, (1, 2): 0.88 if c >= TAU_MERGE else 0.0},
            roles={0: "OPENING", 1: "CLOSING", 2: "PIVOT"},
            texts={0: ta, 1: tb, 2: "Neutral summary bridge note."},
            tau_pivot=TAU_MERGE,
            tau_latch=TAU_MERGE,
            tau_core=TAU_MERGE,
            max_trap_penalty=0.15,
        )
        piv_adv_m = any(0 in cl and 1 in cl for cl in cls_adv)

        ps = per_source[src]
        ps["traps"] += 1
        if naive_m:
            naive_false += 1
            ps["naiveFalse"] += 1
        if strict_m:
            strict_false += 1
            ps["strictFalse"] += 1
        if piv_direct_m:
            pivot_direct_false += 1
            ps["pivotDirectFalse"] += 1
        if piv_adv_m:
            pivot_adversarial_hub_false += 1
            ps["pivotAdvHubFalse"] += 1

    n_traps = max(1, len(trap_rows))
    pooled_piv_fmr = pivot_adversarial_hub_false / n_traps
    return {
        "operatingThreshold": TAU_MERGE,
        "highOverlapTrapNegatives": len(trap_rows),
        "pawsxSha256": sha256_file(pawsx_path),
        "estatesSha256": sha256_file(estates_path),
        "naiveCosineFalseMergeRate": round(naive_false / n_traps, 6),
        "strictLatchGuardedFalseMergeRate": round(strict_false / n_traps, 6),
        "pivotWitnessedDirectFalseMergeRate": round(pivot_direct_false / n_traps, 6),
        "pivotWitnessedAdversarialHubFalseMergeRate": round(pooled_piv_fmr, 6),
        "gateLimit": 0.05,
        "gatePassed": (strict_false / n_traps) <= 0.05 and pooled_piv_fmr <= 0.05,
        "bySource": {
            s: {
                "traps": d["traps"],
                "naiveFalseMergeRate": round(d["naiveFalse"] / max(1, d["traps"]), 6),
                "strictGuardedFalseMergeRate": round(d["strictFalse"] / max(1, d["traps"]), 6),
                "pivotDirectFalseMergeRate": round(d["pivotDirectFalse"] / max(1, d["traps"]), 6),
                "pivotAdversarialHubFalseMergeRate": round(d["pivotAdvHubFalse"] / max(1, d["traps"]), 6),
            }
            for s, d in sorted(per_source.items())
        },
    }


def render_report(receipt: dict[str, Any]) -> str:
    irc4 = receipt["benchmarks"]["ubuntuIrc"]["results"]["k=4"]
    irc6 = receipt["benchmarks"]["ubuntuIrc"]["results"]["k=6"]
    se4 = receipt["benchmarks"]["stackExchangeSqa"]["results"]["k=4"]
    se6 = receipt["benchmarks"]["stackExchangeSqa"]["results"]["k=6"]
    est4 = receipt["benchmarks"]["estatesV5"]["results"]["k=4"]
    est_auc = receipt["benchmarks"]["estatesV5"]["pairwisePrAuc"]
    s4 = receipt["benchmarks"]["sliceS4AdversarialTraps"]
    gates = receipt["acceptanceGates"]

    arm_labels = [
        ("okapi_bm25", "Okapi BM25 (`k1=1.5, b=0.75`)"),
        ("flat_frozen_cosine", "Flat Frozen Cosine (`MiniLM-L6`)"),
        ("positional_window", "Positional Window"),
        ("semantic_chunked_dense_rag", "Semantic-Chunked Dense RAG"),
        ("strict_latch_rings", "Strict-Latch Rings"),
        ("pivot_witnessed_concentric_rings", "**Pivot-Witnessed Concentric Rings**"),
    ]

    lines = [
        "# Weft v2 Slice [N2]: Pivot-Witnessed Concentric Closure, Causal Fold & Semantic-Chunking Benchmark",
        "",
        f"- **Encoder:** `{receipt['encoder']}` (CPU-only, `CUDA_VISIBLE_DEVICES={receipt['cudaVisibleDevices']}`, `gpuMemoryUsedBytes={receipt['gpuMemoryUsedBytes']}`, `cpuThreads={receipt['cpuThreads']}`)",
        "- **Constraints:** Zero external graph database (0 Neo4j), zero LLM calls, zero customer training, zero raw corpus text keys.",
        f"- **Elapsed:** `{receipt['elapsedSec']}s`",
        "",
        "## Acceptance Gates Summary",
        "",
        "| Gate | Measured | Threshold | Status |",
        "| :--- | ---: | ---: | :---: |",
        f"| Ubuntu IRC Closing-Fix Recall@4 > Strict-Latch (`0.2196`) | `{gates['ubuntuIrcClosingFixRecallAt4']:.6f}` | `> 0.219595` | {'PASS' if gates['ubuntuBeatsStrictLatch'] else 'FAIL'} |",
        f"| Ubuntu IRC > Semantic-Chunked Dense RAG | `{gates['ubuntuIrcClosingFixRecallAt4']:.6f}` vs `{gates['ubuntuSemanticChunkedAt4']:.6f}` | `>` | {'PASS' if gates['ubuntuBeatsSemanticChunking'] else 'FAIL'} |",
        f"| Ubuntu IRC > Positional Window & Okapi BM25 | `{gates['ubuntuIrcClosingFixRecallAt4']:.6f}` vs `{gates['ubuntuPositionalAt4']:.6f}` / `{gates['ubuntuBm25At4']:.6f}` | `>` | {'PASS' if gates['ubuntuBeatsPositionalAndBm25'] else 'FAIL'} |",
        f"| Stack Exchange SQA Any-Answer Recall@4 | `{gates['seSqaAnyAnswerRecallAt4']:.6f}` | `>= 0.9249` | {'PASS' if gates['seSqaGatePassed'] else 'FAIL'} |",
        f"| Slice S4 Pooled Adversarial False-Merge Rate | `{gates['sliceS4PooledFalseMergeRate']:.6f}` | `<= 0.05` | {'PASS' if gates['sliceS4GatePassed'] else 'FAIL'} |",
        f"| Causal Fold Zero-Copy Multiset Conservation | `{gates['causalFoldMultisetVerified']}` | `True` | {'PASS' if gates['causalFoldMultisetVerified'] else 'FAIL'} |",
        "",
        "## 1. Ubuntu IRC Held-Out Interleaved Streams (296 threads, 248 low-overlap Jaccard < 0.10)",
        "",
        "| Arm | Fix@4 | Complete (X+A')@4 | Low-Ov Fix@4 | Fix@6 | Complete@6 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in arm_labels:
        r4, r6 = irc4[key], irc6[key]
        lines.append(
            f"| {label} | {r4['closingFixRecall']:.4f} | {r4['completePairPivotPlusFixRecall']:.4f} "
            f"| {r4['lowOverlapClosingFixRecall']:.4f} | {r6['closingFixRecall']:.4f} | {r6['completePairPivotPlusFixRecall']:.4f} |"
        )

    lines += [
        "",
        "## 2. Stack Exchange SQA Held-Out Multi-Unit Threads (865 queries, 7,447 units)",
        "",
        "| Arm | Any-Ans@4 | Best-Ans@4 | Author-Disjoint@4 | Any-Ans@6 | Best-Ans@6 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in arm_labels:
        r4, r6 = se4[key], se6[key]
        lines.append(
            f"| {label} | {r4['anyAnswerRecall']:.4f} | {r4['bestAnswerRecall']:.4f} "
            f"| {r4['authorDisjointCounterpartCoverage']:.4f} | {r6['anyAnswerRecall']:.4f} | {r6['bestAnswerRecall']:.4f} |"
        )

    lines += [
        "",
        "## 3. Estates v5 Held-Out Cross-Department Counterpart Closure (2,200 pairs)",
        "",
        "| Arm | Counterpart Recall@4 | Low-Overlap Recall@4 | Pairwise PR-AUC | Low-Overlap PR-AUC |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for key, label in arm_labels:
        r4 = est4[key]
        auc_d = est_auc.get(key)
        auc_s = f"{auc_d['prAuc']:.4f}" if auc_d else "n/a"
        lauc_s = f"{auc_d['lowOverlapPrAuc']:.4f}" if auc_d else "n/a"
        lines.append(
            f"| {label} | {r4['counterpartRecall']:.4f} | {r4['lowOverlapCounterpartRecall']:.4f} | {auc_s} | {lauc_s} |"
        )

    lines += [
        "",
        "## 4. Slice S4 Adversarial Lexical-Trap Guard (`PAWS-X` + `Estates`, 1,169 High-Overlap Traps)",
        "",
        f"- Operating threshold `tau = {s4['operatingThreshold']}` (`gateLimit <= {s4['gateLimit']}`)",
        f"- Naive Cosine False-Merge Rate: `{s4['naiveCosineFalseMergeRate']:.6f}`",
        f"- Strict-Latch Guarded False-Merge Rate: `{s4['strictLatchGuardedFalseMergeRate']:.6f}`",
        f"- Pivot-Witnessed Direct False-Merge Rate: `{s4['pivotWitnessedDirectFalseMergeRate']:.6f}`",
        f"- Pivot-Witnessed Adversarial Shared-Hub Stress False-Merge Rate: `{s4['pivotWitnessedAdversarialHubFalseMergeRate']:.6f}`",
        "",
    ]
    return "\n".join(lines)


BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 20261203


def paired_layout_bootstrap(
    center_hits: list[int],
    arm_hits: dict[str, list[int]],
    seed: int = BOOTSTRAP_SEED,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """95% percentile interval of the paired recall difference, centre minus one arm."""
    c = np.asarray(center_hits, dtype=np.float64)
    n = c.shape[0]
    differences: dict[str, Any] = {}
    if n == 0:
        return {"n": 0, "centerRecall": 0.0, "differences": differences}
    arrs = {m: np.asarray(h, dtype=np.float64) for m, h in arm_hits.items()}
    means = {m: np.empty(resamples, dtype=np.float64) for m in arrs}
    rng = np.random.default_rng(seed)
    batch = 1000
    for s in range(0, resamples, batch):
        b = min(batch, resamples - s)
        idx = rng.integers(0, n, size=(b, n))
        c_mean = c[idx].mean(axis=1)
        for m, a in arrs.items():
            means[m][s : s + b] = c_mean - a[idx].mean(axis=1)
    for m, a in arrs.items():
        lo, hi = np.percentile(means[m], [2.5, 97.5])
        differences[m] = {
            "recall": round(float(a.mean()), 6),
            "meanDelta": round(float((c - a).mean()), 6),
            "ci95Low": round(float(lo), 6),
            "ci95High": round(float(hi), 6),
        }
    return {"n": n, "centerRecall": round(float(c.mean()), 6), "differences": differences}


def subset_hits(hits: list[int], idx: list[int]) -> list[int]:
    return [hits[i] for i in idx]


def layout_bootstraps(irc: dict[str, Any], se: dict[str, Any], pred_names: list[str]) -> dict[str, Any]:
    """Per-k paired bootstrap of centre minus every pred arm on the layout-table metric."""
    irc_flags = [bool(f) for f in irc["lowOverlapFlags"]]
    low_idx = [i for i, f in enumerate(irc_flags) if f]
    block_irc: dict[str, Any] = {}
    for k in ("k=4", "k=6"):
        per = irc["perQueryHits"][k]
        center_hits = per["pivot_witnessed_concentric_rings"]["latch"]
        arms = {m: per[m]["latch"] for m in pred_names}
        block_irc[k] = {
            "metric": "closingFixRecall",
            "allQueries": paired_layout_bootstrap(center_hits, arms),
            "lowOverlap": paired_layout_bootstrap(
                subset_hits(center_hits, low_idx), {m: subset_hits(h, low_idx) for m, h in arms.items()}
            ),
        }
    block_se: dict[str, Any] = {}
    for k in ("k=4", "k=6"):
        per = se["perQueryHits"][k]
        center_hits = per["pivot_witnessed_concentric_rings"]["anyAns"]
        arms = {m: per[m]["anyAns"] for m in pred_names}
        # The SE SQA query loop has no low-overlap indicator, so that subset stays empty here.
        block_se[k] = {
            "metric": "anyAnswerRecall",
            "lowOverlap": None,
            "allQueries": paired_layout_bootstrap(center_hits, arms),
        }
    return {
        "ubuntuIrc": {"lowOverlap": {"queries": len(low_idx), "flags": irc_flags}, "byK": block_irc},
        "stackExchangeSqa": {"lowOverlap": None, "byK": block_se},
    }


def render_ci_report(receipt: dict[str, Any]) -> str:
    bs = receipt["bootstrap"]
    pb = receipt["pairedBootstrap"]
    irc = receipt["benchmarks"]["ubuntuIrc"]
    se = receipt["benchmarks"]["stackExchangeSqa"]
    lines = [
        "# Weft v2: Ring Order against Plain Packing on Automatic Clusters, Paired Bootstrap",
        "",
        f"- **Encoder:** `{receipt['encoder']}` (CPU-only)",
        f"- **Elapsed:** `{receipt['elapsedSec']}s`",
        f"- **Bootstrap:** `{bs['resamples']}` paired resamples of queries, seed `{bs['seed']}`, "
        "95% percentile interval of centre minus arm",
        "- **Same run as** `results/weft-pivot-closure-layout-bench/REPORT.md`; the point estimates below are identical.",
        f"- **Ubuntu IRC:** {irc['queries']} queries, `lowOverlap` subset {irc['queriesLowOverlap']} (from the layout bench).",
        f"- **Stack Exchange SQA:** {se['queries']} queries; this bench composes no `lowOverlap` indicator, so only all-queries differences exist; "
        "the SE layout-table metric is any-answer recall (the closing-fix metric exists only on Ubuntu IRC).",
        "",
        "| Corpus | k | Subset | Arm | Recall | Paired diff vs centre | 95% CI |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | :--- |",
    ]

    def rows(label: str, by_k: dict[str, Any]) -> None:
        for k in ("k=4", "k=6"):
            for subset in ("allQueries", "lowOverlap"):
                blk = by_k[k][subset]
                if blk is None:
                    continue
                tag = "all queries" if subset == "allQueries" else "low overlap"
                lines.append(f"| {label} | {k} | {tag} | centre | {blk['centerRecall']:.6f} | baseline (centre) | - |")
                for name, d in blk["differences"].items():
                    lines.append(
                        f"| {label} | {k} | {tag} | {name} | {d['recall']:.6f} | {d['meanDelta']:.6f} "
                        f"| [{d['ci95Low']:.6f}, {d['ci95High']:.6f}] |"
                    )
            lines.append("")

    rows("Ubuntu IRC (closing fix)", pb["ubuntuIrc"]["byK"])
    rows("Stack Exchange SQA (any answer)", pb["stackExchangeSqa"]["byK"])
    return "\n".join(lines) + "\n"


def select_layout_results(raw: dict[str, Any], names: list[str]) -> dict[str, Any]:
    """Keep only the centre arm and the extra layouts from a benchmark's per-k results."""
    out: dict[str, Any] = {}
    for k, arms in raw["results"].items():
        out[k] = {"center": arms["pivot_witnessed_concentric_rings"]}
        for name in names:
            out[k][name] = arms[name]
    return out


def render_layout_report(receipt: dict[str, Any]) -> str:
    names = ["center"] + receipt["predOrders"]
    irc = receipt["benchmarks"]["ubuntuIrc"]["results"]
    se = receipt["benchmarks"]["stackExchangeSqa"]["results"]
    lines = [
        "# Weft v2: Ring Order against Plain Packing on Automatic Clusters",
        "",
        f"- **Encoder:** `{receipt['encoder']}` (CPU-only)",
        f"- **Elapsed:** `{receipt['elapsedSec']}s`",
        "- **Arms:** " + ", ".join(f"`{n}`" for n in names),
        "- **Clusters:** identical automatic clusters and unit multiset in every arm; only the internal order changes.",
        "",
        "## Ubuntu IRC Closing Fix (296 automatic-cluster queries)",
        "",
        "| Arm | Fix@4 | Complete (X+A')@4 | Low-Ov Fix@4 | Fix@6 |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for name in names:
        r4, r6 = irc["k=4"][name], irc["k=6"][name]
        lines.append(
            f"| {name} | {r4['closingFixRecall']:.4f} | {r4['completePairPivotPlusFixRecall']:.4f} "
            f"| {r4['lowOverlapClosingFixRecall']:.4f} | {r6['closingFixRecall']:.4f} |"
        )
    lines += [
        "",
        "## Stack Exchange SQA Any Answer (865 automatic-cluster queries)",
        "",
        "| Arm | Any-Ans@4 | Best-Ans@4 | Author-Disjoint@4 | Any-Ans@6 |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for name in names:
        r4, r6 = se["k=4"][name], se["k=6"][name]
        lines.append(
            f"| {name} | {r4['anyAnswerRecall']:.4f} | {r4['bestAnswerRecall']:.4f} "
            f"| {r4['authorDisjointCounterpartCoverage']:.4f} | {r6['anyAnswerRecall']:.4f} |"
        )
    return "\n".join(lines) + "\n"


THREAD_AWARE_ARM = "thread_chain_seed_expand"


def render_thread_baseline_report(receipt: dict[str, Any]) -> str:
    irc = receipt["benchmarks"]["ubuntuIrc"]["results"]
    bs = receipt["pairedBootstrap"]
    arm = THREAD_AWARE_ARM
    centre = "pivot_witnessed_concentric_rings"
    lines = [
        "# Weft v2: Thread-Aware Baseline against the Automatic Ring on Ubuntu IRC",
        "",
        f"- **Encoder:** `{receipt['encoder']}` (CPU-only)",
        f"- **Elapsed:** `{receipt['elapsedSec']}s`",
        f"- **Reply-chain pairs given to both arms:** `{receipt['replyChainPairs']}`",
        f"- **Baseline arm:** `{arm}` — flat frozen cosine ranks the units, the walk starts from the "
        "top hit, remaining places filled by reply-chain expansion from that hit, then dense rank order.",
        "- **Reproduction check against** `results/weft-pivot-closure-bench/receipt.json`: "
        + ", ".join(f"{k}={receipt['reproductionCheck'][k]['allMatched']}" for k in ("k=4", "k=6")),
        f"- **Bootstrap:** `{receipt['bootstrap']['resamples']}` paired resamples of queries, seed "
        f"`{receipt['bootstrap']['seed']}`, 95% percentile interval of ring minus baseline.",
        "",
        "## Recall (296 queries; low-overlap subset in parentheses)",
        "",
        "| Arm | Fix@4 | Complete (X+A')@4 | Low-Ov Fix@4 | Low-Ov Complete@4 | Fix@6 | Complete@6 | Low-Ov Fix@6 | Low-Ov Complete@6 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in (arm, centre):
        r4, r6 = irc["k=4"][name], irc["k=6"][name]
        lines.append(
            f"| {name} | {r4['closingFixRecall']:.4f} ({r4['lowOverlapClosingFixRecall']:.4f}) "
            f"| {r4['completePairPivotPlusFixRecall']:.4f} ({r4['lowOverlapCompletePairRecall']:.4f}) "
            f"| {r4['lowOverlapClosingFixRecall']:.4f} | {r4['lowOverlapCompletePairRecall']:.4f} "
            f"| {r6['closingFixRecall']:.4f} ({r6['lowOverlapClosingFixRecall']:.4f}) "
            f"| {r6['completePairPivotPlusFixRecall']:.4f} ({r6['lowOverlapCompletePairRecall']:.4f}) "
            f"| {r6['lowOverlapClosingFixRecall']:.4f} | {r6['lowOverlapCompletePairRecall']:.4f} |"
        )
    lines += ["", "## Paired bootstrap, ring minus baseline (95% interval)", "",
        "| Metric | k | Subset | Baseline recall | Mean delta | 95% CI | Excludes zero |",
        "| :--- | :--- | :--- | ---: | ---: | :--- | :---: |"]
    for k in ("k=4", "k=6"):
        for metric, blk in sorted(bs[k].items()):
            for subset in ("allQueries", "lowOverlap"):
                sub = blk[subset]
                if sub is None:
                    continue
                d = sub["differences"][arm]
                tag = "all queries" if subset == "allQueries" else "low overlap"
                lines.append(
                    f"| {metric} | {k} | {tag} | {d['recall']:.6f} | {d['meanDelta']:.6f} "
                    f"| [{d['ci95Low']:.6f}, {d['ci95High']:.6f}] | {d['excludesZero']} |"
                )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Weft v2 Slice [N2] Pivot-Witnessed Closure CPU Benchmark")
    ap.add_argument("--encoder", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "weft-pivot-closure-bench" / "receipt.json",
    )
    ap.add_argument(
        "--report",
        type=Path,
        default=ROOT / "results" / "weft-pivot-closure-bench" / "REPORT.md",
    )
    ap.add_argument(
        "--pred-orders",
        default="",
        help="comma list of extra packed-cluster layouts on the automatic clusters: "
        "pivot_first, chronological, random_s1, random_s2, random_s3",
    )
    ap.add_argument(
        "--ci",
        action="store_true",
        help="record a paired-bootstrap confidence-interval receipt "
        "in results/weft-pivot-closure-layout-bench-ci/ (point estimates unchanged)",
    )
    ap.add_argument(
        "--layout-dir",
        type=Path,
        default=None,
        help="alternative output folder for the --pred-orders receipt/report (default: "
        "results/weft-pivot-closure-layout-bench, or results/weft-pivot-closure-layout-bench-ci with --ci)",
    )
    ap.add_argument(
        "--thread-aware-baseline",
        action="store_true",
        help="run the fixed thread-aware seed-and-expand baseline on Ubuntu IRC and record "
        "the paired ring-vs-baseline receipt in results/weft-thread-aware-irc-baseline/",
    )
    # Closure constants (defaults are the hard-coded headline values, so a run
    # without options is byte-for-byte the previous behaviour).
    ap.add_argument("--tau-pivot", type=float, default=0.60)
    ap.add_argument("--tau-latch", type=float, default=0.34)
    ap.add_argument("--tau-core", type=float, default=0.56)
    ap.add_argument("--tau-edge", type=float, default=0.56)
    # Stack Exchange SQA attachment-path constants (run_se_sqa_bench).
    ap.add_argument("--se-assign-floor", type=float, default=0.28)
    ap.add_argument("--se-witness-attach", type=float, default=0.52)
    ap.add_argument("--se-rescue-floor", type=float, default=0.50)
    ap.add_argument(
        "--bench",
        choices=("all", "irc", "se"),
        default="all",
        help="run only one benchmark for the constant sweep (default: all three + slice S4)",
    )
    args = ap.parse_args()

    ro_cache = Path("D:/weft-v2-corpora/loco-cache/crosssource-ringbench-cache")
    rw_cache = Path("D:/weft-v2-corpora/loco-cache/pivot-closure-cache")
    rw_cache.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if args.thread_aware_baseline:
        assert not args.pred_orders, "--thread-aware-baseline runs on its own (no --pred-orders)"
        spec = "gegearsyah/versieve#103"
        ref_path = ROOT / "results" / "weft-pivot-closure-bench" / "receipt.json"
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        irc = run_ubuntu_irc_bench(
            Path("D:/weft-v2-corpora/raw/irc-disentanglement/data/test"),
            args.encoder,
            ro_cache,
            rw_cache,
            tau_pivot=args.tau_pivot,
            tau_latch=args.tau_latch,
            tau_core=args.tau_core,
            tau_edge=args.tau_edge,
            thread_aware_baseline=True,
        )
        print(json.dumps({"bench": "ubuntu_irc", "k4": irc["results"]["k=4"]}), flush=True)
        reproduction: dict[str, Any] = {}
        for k in ("k=4", "k=6"):
            new = irc["results"][k]["pivot_witnessed_concentric_rings"]
            old = ref["benchmarks"]["ubuntuIrc"]["results"][k]["pivot_witnessed_concentric_rings"]
            per_metric = {m: new[m] == old[m] for m in old}
            per_metric["allMatched"] = all(per_metric.values())
            reproduction[k] = per_metric

        flags = [bool(f) for f in irc["lowOverlapFlags"]]
        low_idx = [i for i, f in enumerate(flags) if f]
        boot: dict[str, Any] = {}

        def boot_block(metric_key: str, centre_hits: list[int], arm_hits: list[int]) -> dict[str, Any]:
            def run(c_hits: list[int], a_hits: list[int]) -> dict[str, Any]:
                blk = paired_layout_bootstrap(c_hits, {THREAD_AWARE_ARM: a_hits})
                for d in blk["differences"].values():
                    d["excludesZero"] = bool(d["ci95Low"] > 0 or d["ci95High"] < 0)
                return blk

            if metric_key.startswith("lowOverlap"):
                # Low-overlap metrics are population-defined, so only the
                # low-overlap subset exists.
                return {
                    "allQueries": None,
                    "lowOverlap": run(
                        subset_hits(centre_hits, low_idx), subset_hits(arm_hits, low_idx)
                    ),
                }
            return {
                "allQueries": run(centre_hits, arm_hits),
                "lowOverlap": run(subset_hits(centre_hits, low_idx), subset_hits(arm_hits, low_idx)),
            }

        for k in ("k=4", "k=6"):
            centre = irc["perQueryHits"][k]["pivot_witnessed_concentric_rings"]
            arm = irc["perQueryHits"][k][THREAD_AWARE_ARM]
            boot[k] = {}
            for metric_key, hits_key in (
                ("closingFixRecall", "latch"),
                ("completePairPivotPlusFixRecall", "joint"),
                ("lowOverlapClosingFixRecall", "latch"),
                ("lowOverlapCompletePairRecall", "joint"),
            ):
                boot[k][metric_key] = boot_block(metric_key, centre[hits_key], arm[hits_key])
        receipt = {
            "kind": "weft-thread-aware-irc-baseline-v1",
            "ticket": "gegearsyah/versieve#103",
            "spec": spec,
            "encoder": args.encoder,
            "device": "cpu",
            "cudaVisibleDevices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "cpuThreads": 3,
            "zeroCustomerTraining": True,
            "elapsedSec": round(time.time() - t0, 2),
            "scriptSha256": sha256_file(Path(__file__).resolve()),
            "arm": THREAD_AWARE_ARM,
            "baselineDefinition": "flat frozen MiniLM-L6 cosine ranks the units; the walk starts "
            "from the top hit; remaining places are filled by expansion along the reply-chain "
            "pairs the ring compiler receives, chain distance first (chronological within a hop), "
            "then dense rank order as fallback",
            "replyChainPairs": irc["replyChainPairs"],
            "reproductionCheck": reproduction,
            "referenceReceipt": "results/weft-pivot-closure-bench/receipt.json",
            "referenceReceiptSha256": sha256_file(ref_path),
            "bootstrap": {"seed": BOOTSTRAP_SEED, "resamples": BOOTSTRAP_RESAMPLES},
            "pairedBootstrap": boot,
            "benchmarks": {
                "ubuntuIrc": {
                    "queries": irc["queries"],
                    "lowOverlapQueries": irc["lowOverlapQueries"],
                    "lowOverlapFlags": flags,
                    "replyChainPairs": irc["replyChainPairs"],
                    "clusters": irc["clusters"],
                    "results": irc["results"],
                    "perQueryHits": irc["perQueryHits"],
                },
            },
        }
        assert_no_text_leak(receipt)
        out = ROOT / "results" / "weft-thread-aware-irc-baseline" / "receipt.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (out.parent / "REPORT.md").write_text(render_thread_baseline_report(receipt), encoding="utf-8")
        reproduction_passed = (
            reproduction["k=4"]["allMatched"] and reproduction["k=6"]["allMatched"]
        )
        print(json.dumps({
            "out": str(out),
            "receiptSha256": sha256_file(out),
            "reproductionCheckPassed": reproduction_passed,
            "replyChainPairs": irc["replyChainPairs"],
            "elapsedSec": round(time.time() - t0, 2),
        }), flush=True)
        return 0

    pred_specs = [s.strip() for s in args.pred_orders.split(",") if s.strip()]
    if pred_specs:
        arms = parse_pred_orders(pred_specs)
        names = [arm["name"] for arm in arms]
        irc = run_ubuntu_irc_bench(
            Path("D:/weft-v2-corpora/raw/irc-disentanglement/data/test"),
            args.encoder,
            ro_cache,
            rw_cache,
            pred_orders=arms,
            tau_pivot=args.tau_pivot,
            tau_latch=args.tau_latch,
            tau_core=args.tau_core,
            tau_edge=args.tau_edge,
        )
        se = run_se_sqa_bench(
            ROOT / "results" / "weft-se-corpus-sqa",
            ROOT / "results" / "weft-se-evalq-sqa" / "eval-questions.jsonl",
            args.encoder,
            ro_cache,
            rw_cache,
            pred_orders=arms,
            assign_floor=args.se_assign_floor,
            witness_attach=args.se_witness_attach,
            rescue_floor=args.se_rescue_floor,
        )
        receipt = {
            "kind": "weft-pivot-closure-layout-bench-ci-v1" if args.ci else "weft-pivot-closure-layout-bench-v1",
            "ticket": "gegearsyah/versieve#101",
            "spec": "gegearsyah/versieve#101",
            "encoder": args.encoder,
            "device": "cpu",
            "cudaVisibleDevices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "cpuThreads": 3,
            "predOrders": pred_specs,
            "zeroCustomerTraining": True,
            "elapsedSec": round(time.time() - t0, 2),
            "benchmarks": {
                "ubuntuIrc": {"queries": irc["queries"], "results": select_layout_results(irc, names)},
                "stackExchangeSqa": {"queries": se["queries"], "results": select_layout_results(se, names)},
            },
        }
        if args.ci:
            receipt["scriptSha256"] = sha256_file(Path(__file__).resolve())
            receipt["bootstrap"] = {"seed": BOOTSTRAP_SEED, "resamples": BOOTSTRAP_RESAMPLES}
            receipt["pairedBootstrap"] = layout_bootstraps(irc, se, names)
            receipt["benchmarks"]["ubuntuIrc"]["queriesLowOverlap"] = irc["lowOverlapQueries"]
            receipt["benchmarks"]["ubuntuIrc"]["perQueryClosureFix"] = {
                k: {m: h["latch"] for m, h in irc["perQueryHits"][k].items()} for k in ("k=4", "k=6")
            }
            receipt["benchmarks"]["stackExchangeSqa"]["perQueryAnyAnswer"] = {
                k: {m: h["anyAns"] for m, h in se["perQueryHits"][k].items()} for k in ("k=4", "k=6")
            }
        out = (
            args.layout_dir
            or ROOT / "results" / ("weft-pivot-closure-layout-bench-ci" if args.ci else "weft-pivot-closure-layout-bench")
        ) / "receipt.json"
        assert_no_text_leak(receipt)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (out.parent / "REPORT.md").write_text(
            render_ci_report(receipt) if args.ci else render_layout_report(receipt), encoding="utf-8"
        )
        print(json.dumps({
            "out": str(out),
            "receiptSha256": sha256_file(out),
            "elapsedSec": receipt["elapsedSec"],
        }), flush=True)
        return 0

    irc = run_ubuntu_irc_bench(
        Path("D:/weft-v2-corpora/raw/irc-disentanglement/data/test"),
        args.encoder,
        ro_cache,
        rw_cache,
        tau_pivot=args.tau_pivot,
        tau_latch=args.tau_latch,
        tau_core=args.tau_core,
        tau_edge=args.tau_edge,
    )
    print(json.dumps({"bench": "ubuntu_irc", "k4": irc["results"]["k=4"]}), flush=True)

    se = run_se_sqa_bench(
        ROOT / "results" / "weft-se-corpus-sqa",
        ROOT / "results" / "weft-se-evalq-sqa" / "eval-questions.jsonl",
        args.encoder,
        ro_cache,
        rw_cache,
        assign_floor=args.se_assign_floor,
        witness_attach=args.se_witness_attach,
        rescue_floor=args.se_rescue_floor,
    )
    print(json.dumps({"bench": "se_sqa", "k4": se["results"]["k=4"]}), flush=True)

    if args.bench != "all":
        # Single-benchmark constant-sweep receipt (issue #102): metrics plus the
        # per-query hit arrays the sweep driver pairs bootstrap against.
        if args.bench == "irc":
            receipt = {
                "kind": "weft-pivot-closure-constant-sweep-v1",
                "spec": "gegearsyah/versieve#102",
                "encoder": args.encoder,
                "device": "cpu",
                "cudaVisibleDevices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                "cpuThreads": 3,
                "constants": {
                    "tauPivot": args.tau_pivot,
                    "tauLatch": args.tau_latch,
                    "tauCore": args.tau_core,
                    "tauEdge": args.tau_edge,
                    "seAssignFloor": args.se_assign_floor,
                    "seWitnessAttach": args.se_witness_attach,
                    "seRescueFloor": args.se_rescue_floor,
                },
                "benchmark": "ubuntuIrc",
                "benchmarks": {"ubuntuIrc": irc},
            }
        else:
            receipt = {
                "kind": "weft-pivot-closure-constant-sweep-v1",
                "spec": "gegearsyah/versieve#102",
                "encoder": args.encoder,
                "device": "cpu",
                "cudaVisibleDevices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                "cpuThreads": 3,
                "constants": {
                    "tauPivot": args.tau_pivot,
                    "tauLatch": args.tau_latch,
                    "tauCore": args.tau_core,
                    "tauEdge": args.tau_edge,
                    "seAssignFloor": args.se_assign_floor,
                    "seWitnessAttach": args.se_witness_attach,
                    "seRescueFloor": args.se_rescue_floor,
                },
                "benchmark": "stackExchangeSqa",
                "benchmarks": {"stackExchangeSqa": se},
            }
        assert_no_text_leak(receipt)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({
            "out": str(args.out),
            "receiptSha256": sha256_file(args.out),
        }), flush=True)
        return 0

    est = run_estates_v5_bench(
        ROOT / "results" / "weft-training-pairs-fullscale-live-v5" / "heldout-eval.jsonl",
        args.encoder,
        rw_cache,
    )
    print(json.dumps({"bench": "estates_v5", "k4": est["results"]["k=4"], "prAuc": est["pairwisePrAuc"]}), flush=True)

    s4 = run_slice_s4_trap_guard(
        Path("D:/weft-v2-corpora/canaries/pawsx-en-test.jsonl"),
        ROOT / "results" / "weft-training-pairs-fullscale-live-v5" / "heldout-eval.jsonl",
        args.encoder,
        ro_cache,
        rw_cache,
    )
    print(json.dumps({"bench": "slice_s4", "pivotAdvFmr": s4["pivotWitnessedAdversarialHubFalseMergeRate"]}), flush=True)

    irc_k4 = irc["results"]["k=4"]
    se_k4 = se["results"]["k=4"]
    piv_irc = irc_k4["pivot_witnessed_concentric_rings"]["closingFixRecall"]
    strict_irc = irc_k4["strict_latch_rings"]["closingFixRecall"]
    sem_irc = irc_k4["semantic_chunked_dense_rag"]["closingFixRecall"]
    pos_irc = irc_k4["positional_window"]["closingFixRecall"]
    bm25_irc = irc_k4["okapi_bm25"]["closingFixRecall"]
    se_any4 = se_k4["pivot_witnessed_concentric_rings"]["anyAnswerRecall"]
    s4_fmr = s4["pivotWitnessedAdversarialHubFalseMergeRate"]
    fold_ok = (
        irc["causalFoldMultisetVerified"]
        and se["causalFoldMultisetVerified"]
        and est["causalFoldMultisetVerified"]
    )

    gates = {
        "ubuntuIrcClosingFixRecallAt4": piv_irc,
        "ubuntuStrictLatchAt4": strict_irc,
        "ubuntuSemanticChunkedAt4": sem_irc,
        "ubuntuPositionalAt4": pos_irc,
        "ubuntuBm25At4": bm25_irc,
        "ubuntuBeatsStrictLatch": piv_irc > max(strict_irc, 0.219595),
        "ubuntuBeatsSemanticChunking": piv_irc > sem_irc,
        "ubuntuBeatsPositionalAndBm25": piv_irc > pos_irc and piv_irc > bm25_irc,
        "seSqaAnyAnswerRecallAt4": se_any4,
        "seSqaGatePassed": se_any4 >= 0.924855,
        "sliceS4PooledFalseMergeRate": s4_fmr,
        "sliceS4GatePassed": s4_fmr <= 0.05 and s4["gatePassed"],
        "causalFoldMultisetVerified": fold_ok,
    }
    gates["allGatesPassed"] = all([
        gates["ubuntuBeatsStrictLatch"],
        gates["ubuntuBeatsSemanticChunking"],
        gates["ubuntuBeatsPositionalAndBm25"],
        gates["seSqaGatePassed"],
        gates["sliceS4GatePassed"],
        gates["causalFoldMultisetVerified"],
    ])

    receipt = {
        "kind": "weft-pivot-closure-bench-v1",
        "ticket": "gegearsyah/versieve#93",
        "spec": "gegearsyah/versieve#92",
        "encoder": args.encoder,
        "device": "cpu",
        "cudaVisibleDevices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "gpuMemoryUsedBytes": 0,
        "cpuThreads": 3,
        "bm25Params": {"k1": 1.5, "b": 0.75},
        "zeroExternalGraphDb": True,
        "zeroCustomerTraining": True,
        "zeroLlmCalls": True,
        "elapsedSec": round(time.time() - t0, 2),
        "acceptanceGates": gates,
        "benchmarks": {
            "ubuntuIrc": irc,
            "stackExchangeSqa": se,
            "estatesV5": est,
            "sliceS4AdversarialTraps": s4,
        },
    }

    assert_no_text_leak(receipt)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render_report(receipt), encoding="utf-8")
    print(json.dumps({
        "out": str(args.out),
        "receiptSha256": sha256_file(args.out),
        "allGatesPassed": gates["allGatesPassed"],
        "elapsedSec": receipt["elapsedSec"],
    }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
