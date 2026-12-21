#!/usr/bin/env python3
"""Step 5 CPU-exact Multi-Hop Retrieval & RadixAttention Prefix-Block Cache Benchmark.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES="-1"`, `OMP_NUM_THREADS="2"`) with zero
unit text in stdout or receipt JSON.

Workload A — SE Multi-Query Stream Prefix-Cache & Coverage (`1,854` eval questions):
  Compares 4 context-serialization policies at matched context budget (`B = 2,048`
  tokens = `8,192` chars) under exact `16`-token (`64`-char) RadixAttention
  prefix-tree block hashing across both `theme_session` and `uniform_random` arrival:
    1. `flat_query_ranked_topk`
    2. `long_context_reorder` (Liu et al. 2024 U-shaped edge placement)
    3. `canonical_docid_topk`
    4. `weft_ring_branch_prefix` (`weft-ring-center` and `weft-ring-edge`)

Workload B — MuSiQue-Ans Multi-Hop Support Recall & Sub-Question Hop Cache Reuse:
  Evaluates both per-question `20`-paragraph pools (`2,417` questions) and a
  deterministic `500`-question pooled corpus (`~10,000` paragraphs) across:
    1. `single_shot_bm25`
    2. `single_shot_tfidf_lsa`
    3. `weft_two_threshold_ring_walk`
  measuring Support Recall@5/10, complete-chain hit rate (`all_hops@5/10`)
  stratified by `2-hop`, `3-hop`, `4-hop`, and multi-hop sub-question
  `RadixAttention` prefix-block cache reuse (`hop 1 -> hop 2 -> ...`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

DEFAULT_SEED = 20261203
BLOCK_CHARS = 64  # 16 tokens * 4 chars/token
CONTEXT_CHAR_BUDGET = 8192  # 2,048 tokens * 4 chars/token
TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
ENTITY_RE = re.compile(r"\b[A-Z][a-zA-Z0-9_-]{2,}(?:\s+[A-Z][a-zA-Z0-9_-]{2,})*\b")
STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "was", "were",
    "for", "on", "with", "as", "by", "at", "from", "that", "this", "it", "be",
    "The", "This", "That", "In", "On", "At", "By", "For", "With", "From", "When",
    "What", "Who", "Where", "Which", "How", "Why", "After", "Before", "During",
})


# ---------------------------------------------------------------------------
# Typed fail-closed errors
# ---------------------------------------------------------------------------

class PrefixCacheBenchError(Exception):
    code = "WEFT_PREFIX_CACHE_BENCH_ERROR"

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class InputMissing(PrefixCacheBenchError):
    code = "WEFT_PREFIX_CACHE_INPUT_MISSING"


class SplitLeakage(PrefixCacheBenchError):
    code = "WEFT_PREFIX_CACHE_SPLIT_LEAKAGE"


class BudgetExceeded(PrefixCacheBenchError):
    code = "WEFT_PREFIX_CACHE_BUDGET_EXCEEDED"


class LicenseTextLeak(PrefixCacheBenchError):
    code = "WEFT_PREFIX_CACHE_LICENSE_TEXT_LEAK"


# ---------------------------------------------------------------------------
# Integrity & zero-text guards
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _assert_no_text_keys(obj, path: Path) -> None:
    forbidden = {
        "text", "textA", "textB", "question", "expectedAnswer",
        "paragraphText", "paragraph_text", "answer",
    }
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in forbidden:
                raise LicenseTextLeak(f"refusing to write text field '{k}' to {path}")
            _assert_no_text_keys(v, path)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_text_keys(item, path)


def write_json(path: Path, payload) -> None:
    _assert_no_text_keys(payload, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text + "\n")


# ---------------------------------------------------------------------------
# Exact RadixAttention Block-Hash Prefix Cache
# ---------------------------------------------------------------------------

class RadixPrefixCache:
    """Simulates SGLang/vLLM chained-hash 16-token (64-char) KV prefix block caching."""

    def __init__(self, block_chars: int = BLOCK_CHARS, lru_capacity: int = 8192):
        self.block_chars = block_chars
        self.lru_capacity = lru_capacity
        self.unbounded_nodes: set[bytes] = set()
        self.lru_nodes: OrderedDict[bytes, None] = OrderedDict()
        self.total_blocks = 0
        self.unbounded_hits = 0
        self.lru_hits = 0
        self.unique_blocks_allocated = 0

    def observe(self, context_str: str) -> tuple[int, int, int]:
        """Observe one context string; return (blocks, unbounded_hits, lru_hits)."""
        n_blocks = len(context_str) // self.block_chars
        if n_blocks <= 0:
            return 0, 0, 0
        parent_hash = b"\x00" * 16
        u_hit = 0
        l_hit = 0
        u_chain_alive = True
        l_chain_alive = True

        for b in range(n_blocks):
            block = context_str[b * self.block_chars:(b + 1) * self.block_chars].encode("utf-8")
            node_hash = hashlib.blake2b(parent_hash + block, digest_size=16).digest()
            parent_hash = node_hash

            if u_chain_alive and node_hash in self.unbounded_nodes:
                u_hit += 1
            else:
                u_chain_alive = False
                if node_hash not in self.unbounded_nodes:
                    self.unbounded_nodes.add(node_hash)
                    self.unique_blocks_allocated += 1

            if l_chain_alive and node_hash in self.lru_nodes:
                l_hit += 1
                self.lru_nodes.move_to_end(node_hash)
            else:
                l_chain_alive = False
                self.lru_nodes[node_hash] = None
                self.lru_nodes.move_to_end(node_hash)
                if len(self.lru_nodes) > self.lru_capacity:
                    self.lru_nodes.popitem(last=False)

        self.total_blocks += n_blocks
        self.unbounded_hits += u_hit
        self.lru_hits += l_hit
        return n_blocks, u_hit, l_hit

    def summary(self) -> dict:
        denom = max(1, self.total_blocks)
        return {
            "totalContextBlocks": self.total_blocks,
            "uniqueKvBlocksAllocated": self.unique_blocks_allocated,
            "unboundedCacheHits": self.unbounded_hits,
            "unboundedHitRate": round(self.unbounded_hits / denom, 6),
            "lruCapacityBlocks": self.lru_capacity,
            "lruCacheHits": self.lru_hits,
            "lruHitRate": round(self.lru_hits / denom, 6),
        }


# ---------------------------------------------------------------------------
# Policy ordering helpers (pure & unit-testable)
# ---------------------------------------------------------------------------

def long_context_reorder_items(items: list) -> list:
    """Liu et al. (2024) U-shaped edge placement: highest ranked items at start & end."""
    if len(items) <= 2:
        return list(items)
    front = items[0::2]
    back = list(reversed(items[1::2]))
    return front + back


def pack_pieces_under_budget(pieces: list[str], budget_chars: int = CONTEXT_CHAR_BUDGET) -> tuple[str, list[int]]:
    """Greedily pack formatted unit strings in given order without exceeding budget."""
    chosen_indices: list[int] = []
    parts: list[str] = []
    used = 0
    for idx, piece in enumerate(pieces):
        if used + len(piece) > budget_chars:
            if not parts:
                # Truncate single oversized piece cleanly at budget
                parts.append(piece[:budget_chars])
                chosen_indices.append(idx)
                used = budget_chars
            break
        parts.append(piece)
        chosen_indices.append(idx)
        used += len(piece)
    if used > budget_chars:
        raise BudgetExceeded(f"packed {used} chars > {budget_chars}")
    return "".join(parts), chosen_indices


def parse_ring_pieces(doc_text: str) -> list[tuple[str, str, str]]:
    """Split a document into (theme, utype, body) tuples using exact 3-line records."""
    parts = doc_text.split("\n")
    pieces: list[tuple[str, str, str]] = []
    i = 0
    while i < len(parts):
        if parts[i] == "" and i == len(parts) - 1:
            break
        if i + 2 >= len(parts) or not parts[i].startswith("## ") or " / " not in parts[i] or parts[i + 2] != "":
            raise InputMissing("unexpected piece header format in ring document")
        theme, utype = parts[i][3:].split(" / ", 1)
        pieces.append((theme, utype, parts[i + 1]))
        i += 3
    return pieces


# ---------------------------------------------------------------------------
# Workload A: SE Multi-Query Stream Prefix-Cache & Thread-Context Coverage
# ---------------------------------------------------------------------------

def _load_ring_docs(
    jsonl_path: Path,
    piece_lookup: dict[tuple[str, str, str], list[str]],
    units: dict[str, dict],
) -> list[dict]:
    if not jsonl_path.is_file():
        raise InputMissing(f"missing ring documents file: {jsonl_path}")
    # Build mutable queues so duplicate texts map cleanly 1-to-1
    queues = {k: list(v) for k, v in piece_lookup.items()}
    docs: list[dict] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        parsed = parse_ring_pieces(obj["text"])
        ukeys: list[str] = []
        for tup in parsed:
            q = queues.get(tup)
            if not q:
                raise InputMissing("ring piece could not map back to SE train unit")
            ukeys.append(q.pop(0))
        themes = {units[uk]["theme"] for uk in ukeys}
        docs.append({
            "id": str(obj["id"]),
            "text": str(obj["text"]),
            "unitKeys": ukeys,
            "themes": themes,
            "primaryTheme": Counter(units[uk]["theme"] for uk in ukeys).most_common(1)[0][0],
        })
    return docs


def run_workload_a(
    eval_questions_path: Path,
    se_corpus_dir: Path,
    ring_center_path: Path,
    ring_edge_path: Path,
    seed: int,
    budget_chars: int = CONTEXT_CHAR_BUDGET,
) -> dict:
    for p in (
        eval_questions_path,
        se_corpus_dir / "units.json",
        se_corpus_dir / "splits.json",
        ring_center_path,
        ring_edge_path,
    ):
        if not p.is_file():
            raise InputMissing(f"Workload A missing input: {p}")

    units = json.loads((se_corpus_dir / "units.json").read_text(encoding="utf-8"))
    splits = json.loads((se_corpus_dir / "splits.json").read_text(encoding="utf-8"))
    train_threads = set(splits["trainThreadKeys"])
    eval_threads = set(splits["evalThreadKeys"])
    if train_threads & eval_threads:
        raise SplitLeakage("SE train/eval thread overlap")

    train_unit_keys = sorted(k for k, u in units.items() if u["thread"] in train_threads)
    piece_lookup: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    formatted_unit_str: dict[str, str] = {}
    for uk in train_unit_keys:
        u = units[uk]
        piece_lookup[(u["theme"], u["type"], u["text"])].append(uk)
        formatted_unit_str[uk] = f"## {u['theme']} / {u['type']}\n{u['text']}\n\n"

    eval_questions = [
        json.loads(ln) for ln in eval_questions_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    for q in eval_questions:
        if q.get("threadKey") in train_threads:
            raise SplitLeakage("eval question leaks into train threads")

    ring_center_docs = _load_ring_docs(ring_center_path, piece_lookup, units)
    ring_edge_docs = _load_ring_docs(ring_edge_path, piece_lookup, units)

    # Vectorize train units & eval questions on CPU with TF-IDF
    unit_vec = TfidfVectorizer(max_features=50000, sublinear_tf=True, ngram_range=(1, 2))
    unit_mat = unit_vec.fit_transform([units[uk]["text"] for uk in train_unit_keys])
    q_texts = [q["question"] for q in eval_questions]
    q_unit_mat = unit_vec.transform(q_texts)
    sim_units = q_unit_mat @ unit_mat.T  # shape: (1854, 66959) sparse/dense

    # Also vectorize ring docs for branch selection
    center_vec = TfidfVectorizer(max_features=50000, sublinear_tf=True, ngram_range=(1, 2))
    center_mat = center_vec.fit_transform([d["text"] for d in ring_center_docs])
    q_center_mat = center_vec.transform(q_texts)
    sim_center = (q_center_mat @ center_mat.T).toarray()

    edge_vec = TfidfVectorizer(max_features=50000, sublinear_tf=True, ngram_range=(1, 2))
    edge_mat = edge_vec.fit_transform([d["text"] for d in ring_edge_docs])
    q_edge_mat = edge_vec.transform(q_texts)
    sim_edge = (q_edge_mat @ edge_mat.T).toarray()

    # Precompute top-40 unit indices per query
    top_n = 40
    topk_unit_indices: list[list[int]] = []
    for qi in range(len(eval_questions)):
        row = sim_units.getrow(qi).toarray().ravel()
        if len(row) > top_n:
            cand = np.argpartition(row, -top_n)[-top_n:]
            cand = cand[np.argsort(-row[cand], kind="stable")]
        else:
            cand = np.argsort(-row, kind="stable")
        topk_unit_indices.append([int(idx) for idx in cand])

    # Precompute packed context & metrics per (policy, qi)
    policies_data: dict[str, list[tuple[str, list[str]]]] = {
        "flat_query_ranked_topk": [],
        "long_context_reorder": [],
        "canonical_docid_topk": [],
        "weft_ring_center_branch": [],
        "weft_ring_edge_branch": [],
    }

    for qi in range(len(eval_questions)):
        ranked_uks = [train_unit_keys[idx] for idx in topk_unit_indices[qi]]
        # Top-k set that fits under flat budget
        flat_ctx, chosen_pos = pack_pieces_under_budget(
            [formatted_unit_str[uk] for uk in ranked_uks], budget_chars
        )
        chosen_uks = [ranked_uks[p] for p in chosen_pos]
        policies_data["flat_query_ranked_topk"].append((flat_ctx, chosen_uks))

        reordered_uks = long_context_reorder_items(chosen_uks)
        lcr_ctx, _ = pack_pieces_under_budget(
            [formatted_unit_str[uk] for uk in reordered_uks], budget_chars
        )
        policies_data["long_context_reorder"].append((lcr_ctx, reordered_uks))

        canon_uks = sorted(chosen_uks)
        canon_ctx, _ = pack_pieces_under_budget(
            [formatted_unit_str[uk] for uk in canon_uks], budget_chars
        )
        policies_data["canonical_docid_topk"].append((canon_ctx, canon_uks))

        # Static branch prefix policies: top-1 / top-2 ring docs in canonical doc-id order
        for p_name, docs_list, score_row in (
            ("weft_ring_center_branch", ring_center_docs, sim_center[qi]),
            ("weft_ring_edge_branch", ring_edge_docs, sim_edge[qi]),
        ):
            top_doc_idxs = np.argsort(-score_row, kind="stable")[:4]
            # Primary highest-scoring ring doc first (anchor prefix), plus optional 2nd doc if fits
            selected_docs = []
            used_chars = 0
            for d_idx in top_doc_idxs:
                d = docs_list[int(d_idx)]
                if used_chars + len(d["text"]) <= budget_chars:
                    selected_docs.append(d)
                    used_chars += len(d["text"])
                elif not selected_docs:
                    selected_docs.append(d)
                    used_chars = budget_chars
                    break
            # Canonicalize multi-doc order by doc id so shared branch prefixes lock cleanly
            selected_docs.sort(key=lambda d: d["id"])
            ctx = "".join(d["text"] for d in selected_docs)[:budget_chars]
            packed_uks = [uk for d in selected_docs for uk in d["unitKeys"]]
            policies_data[p_name].append((ctx, packed_uks))

    # Evaluate across 2 query arrival orders
    rng = random.Random(seed)
    order_theme = sorted(range(len(eval_questions)), key=lambda i: (eval_questions[i]["theme"], eval_questions[i]["id"]))
    order_random = list(range(len(eval_questions)))
    rng.shuffle(order_random)

    arrival_orders = {
        "theme_session": order_theme,
        "uniform_random": order_random,
    }

    results: dict[str, dict] = {}
    for arrival_name, q_order in arrival_orders.items():
        results[arrival_name] = {}
        for p_name, entries in policies_data.items():
            cache = RadixPrefixCache(block_chars=BLOCK_CHARS, lru_capacity=8192)
            same_theme_fracs = []
            distinct_authors = []
            distinct_threads = []
            ctx_tokens = []
            for qi in q_order:
                ctx, uks = entries[qi]
                q_theme = eval_questions[qi]["theme"]
                cache.observe(ctx)
                ctx_tokens.append(len(ctx) // 4)
                if uks:
                    same_theme_fracs.append(
                        sum(1 for uk in uks if units[uk]["theme"] == q_theme) / len(uks)
                    )
                    distinct_authors.append(len({units[uk]["userId"] for uk in uks}))
                    distinct_threads.append(len({units[uk]["thread"] for uk in uks}))
                else:
                    same_theme_fracs.append(0.0)
                    distinct_authors.append(0)
                    distinct_threads.append(0)

            results[arrival_name][p_name] = {
                **cache.summary(),
                "queries": len(q_order),
                "meanContextTokens": round(sum(ctx_tokens) / len(ctx_tokens), 2),
                "meanSameThemeUnitFraction": round(sum(same_theme_fracs) / len(same_theme_fracs), 4),
                "meanDistinctAuthors": round(sum(distinct_authors) / len(distinct_authors), 3),
                "meanDistinctThreads": round(sum(distinct_threads) / len(distinct_threads), 3),
            }

    return {
        "evalQuestions": len(eval_questions),
        "trainUnits": len(train_unit_keys),
        "ringCenterDocs": len(ring_center_docs),
        "ringEdgeDocs": len(ring_edge_docs),
        "budgetChars": budget_chars,
        "blockChars": BLOCK_CHARS,
        "arrivalOrders": results,
    }


# ---------------------------------------------------------------------------
# Workload B: MuSiQue-Ans Multi-Hop Recall & Sub-Question Hop Cache Reuse
# ---------------------------------------------------------------------------

def _extract_entities(text: str) -> set[str]:
    ents = set()
    for m in ENTITY_RE.findall(text):
        if m not in STOPWORDS and len(m) >= 3:
            ents.add(m.lower())
    return ents


def _rank_single_shot(q_vec, p_mat, k: int) -> list[int]:
    scores = (q_vec @ p_mat.T).toarray().ravel()
    if len(scores) <= k:
        return [int(i) for i in np.argsort(-scores, kind="stable")]
    cand = np.argpartition(scores, -k)[-k:]
    cand = cand[np.argsort(-scores[cand], kind="stable")]
    return [int(i) for i in cand]


def _ring_walk_rank(
    q_scores: np.ndarray,
    adj_rows: list[list[tuple[int, float]]],
    k: int,
    seed_count: int = 3,
    tau_latch: float = 0.08,
    bridge_weight: float = 0.65,
) -> list[int]:
    """Two-threshold ring/bridge walk: pick top seed pivots, expand ring-closure neighbors."""
    n = len(q_scores)
    if n <= k:
        return [int(i) for i in np.argsort(-q_scores, kind="stable")]

    top_seeds = [int(i) for i in np.argsort(-q_scores, kind="stable")[:seed_count]]
    selected: list[int] = [top_seeds[0]]
    selected_set: set[int] = {top_seeds[0]}

    # Track max bridge score from currently selected pivots + seed scores
    bridge_scores = np.zeros(n, dtype=np.float32)
    for nb, w in adj_rows[top_seeds[0]]:
        if w >= tau_latch:
            bridge_scores[nb] = max(bridge_scores[nb], w)

    # Also allow top seed pivots if strong
    while len(selected) < k:
        combined = q_scores + bridge_weight * bridge_scores
        # Mask already selected
        for s in selected_set:
            combined[s] = -1e9
        nxt = int(np.argmax(combined))
        if nxt in selected_set:
            break
        selected.append(nxt)
        selected_set.add(nxt)
        for nb, w in adj_rows[nxt]:
            if w >= tau_latch and nb not in selected_set:
                if w > bridge_scores[nb]:
                    bridge_scores[nb] = w
    return selected


def _build_paragraph_bridge_graph(
    para_texts: list[str],
    para_titles: list[str],
    tfidf_mat,
    tau_pivot: float = 0.16,
    top_neighbors: int = 8,
) -> list[list[tuple[int, float]]]:
    """Build sparse bridge graph combining TF-IDF cosine + shared title/entity bridges."""
    n = len(para_texts)
    sim = (tfidf_mat @ tfidf_mat.T).toarray()
    np.fill_diagonal(sim, 0.0)

    # Entity/title inverted index for multi-hop bridge edges with low lexical overlap
    ent_to_paras: dict[str, list[int]] = defaultdict(list)
    para_ents: list[set[str]] = []
    for idx in range(n):
        ents = _extract_entities(para_titles[idx] + " " + para_texts[idx])
        para_ents.append(ents)
        for e in ents:
            ent_to_paras[e].append(idx)

    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for i in range(n):
        candidates: dict[int, float] = {}
        # Top TF-IDF neighbors
        row = sim[i]
        top_idx = np.argpartition(row, -min(top_neighbors, n - 1))[-min(top_neighbors, n - 1):]
        for j in top_idx:
            j = int(j)
            if j != i and row[j] >= tau_pivot:
                candidates[j] = float(row[j])
        # Shared-entity bridge neighbors (latch witness)
        shared_counts: Counter = Counter()
        for e in para_ents[i]:
            plist = ent_to_paras[e]
            if len(plist) <= 40:  # avoid stopword hubs
                for j in plist:
                    if j != i:
                        shared_counts[j] += 1
        for j, cnt in shared_counts.most_common(top_neighbors):
            bonus = min(0.60, 0.18 * cnt)
            score = float(row[j]) + bonus
            if score >= tau_pivot:
                candidates[j] = max(candidates.get(j, 0.0), score)
        adj[i] = sorted(candidates.items(), key=lambda x: (-x[1], x[0]))[:top_neighbors]
    return adj


def _eval_retrieval_metrics(items: list[dict], preds_by_k: dict[int, list[list[int]]]) -> dict:
    out = {}
    for k, preds in preds_by_k.items():
        recalls = []
        all_hops = []
        by_hop = defaultdict(lambda: {"recalls": [], "all_hops": []})
        for item, pred in zip(items, preds):
            sup = set(item["sup_indices"])
            pred_set = set(pred[:k])
            hit = len(sup & pred_set)
            rec = hit / len(sup)
            complete = 1.0 if sup.issubset(pred_set) else 0.0
            recalls.append(rec)
            all_hops.append(complete)
            hk = f"{item['hops']}-hop"
            by_hop[hk]["recalls"].append(rec)
            by_hop[hk]["all_hops"].append(complete)
        out[f"k{k}"] = {
            "supportRecall": round(sum(recalls) / len(recalls), 4),
            "allHopsHitRate": round(sum(all_hops) / len(all_hops), 4),
            "byHop": {
                hk: {
                    "count": len(vals["recalls"]),
                    "supportRecall": round(sum(vals["recalls"]) / len(vals["recalls"]), 4),
                    "allHopsHitRate": round(sum(vals["all_hops"]) / len(vals["all_hops"]), 4),
                }
                for hk, vals in sorted(by_hop.items())
            },
        }
    return out


def run_workload_b(musique_dev_path: Path, seed: int, pooled_questions: int = 500) -> dict:
    if not musique_dev_path.is_file():
        raise InputMissing(f"MuSiQue dev file missing: {musique_dev_path}")

    dev_items = [
        json.loads(ln) for ln in musique_dev_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    if not dev_items:
        raise InputMissing("MuSiQue dev file is empty")

    # 1. Per-question 20-paragraph pool across all 2,417 dev questions
    per_q_records = []
    preds_per_q: dict[str, dict[int, list[list[int]]]] = {
        m: {5: [], 10: []}
        for m in ("single_shot_bm25", "single_shot_tfidf_lsa", "weft_two_threshold_ring_walk")
    }
    for item in dev_items:
        paras = item["paragraphs"]
        p_texts = [f"{p.get('title', '')}. {p['paragraphText']}" for p in paras]
        p_titles = [str(p.get("title", "")) for p in paras]
        vec = TfidfVectorizer(max_features=4000, sublinear_tf=True)
        p_mat = vec.fit_transform(p_texts)
        q_mat = vec.transform([item["question"]])
        q_scores = (q_mat @ p_mat.T).toarray().ravel()

        # LSA over the 20-paragraph pool
        n_comp = min(8, p_mat.shape[0] - 1, p_mat.shape[1] - 1)
        if n_comp >= 2:
            svd = TruncatedSVD(n_components=n_comp, random_state=seed)
            p_lsa = normalize(svd.fit_transform(p_mat))
            q_lsa = normalize(svd.transform(q_mat))
            lsa_scores = (q_lsa @ p_lsa.T).ravel()
        else:
            lsa_scores = q_scores

        adj = _build_paragraph_bridge_graph(p_texts, p_titles, p_mat, tau_pivot=0.12, top_neighbors=6)
        per_q_records.append({"hops": item["hops"], "sup_indices": item["supportingParagraphIndices"]})

        for k in (5, 10):
            preds_per_q["single_shot_bm25"][k].append(
                [int(i) for i in np.argsort(-q_scores, kind="stable")[:k]]
            )
            preds_per_q["single_shot_tfidf_lsa"][k].append(
                [int(i) for i in np.argsort(-lsa_scores, kind="stable")[:k]]
            )
            preds_per_q["weft_two_threshold_ring_walk"][k].append(
                _ring_walk_rank(q_scores, adj, k=k, seed_count=2, tau_latch=0.10, bridge_weight=0.70)
            )

    per_q_results = {
        m: _eval_retrieval_metrics(per_q_records, kmap) for m, kmap in preds_per_q.items()
    }

    # 2. Pooled corpus sample (500 deterministic questions = ~10,000 paragraphs!)
    rng = random.Random(seed)
    sampled_idxs = sorted(rng.sample(range(len(dev_items)), min(pooled_questions, len(dev_items))))
    sampled_items = [dev_items[i] for i in sampled_idxs]

    pool_texts: list[str] = []
    pool_titles: list[str] = []
    pooled_records: list[dict] = []
    for item in sampled_items:
        offset = len(pool_texts)
        for p in item["paragraphs"]:
            pool_texts.append(f"{p.get('title', '')}. {p['paragraphText']}")
            pool_titles.append(str(p.get("title", "")))
        pooled_records.append({
            "hops": item["hops"],
            "sup_indices": [offset + idx for idx in item["supportingParagraphIndices"]],
        })

    pool_vec = TfidfVectorizer(max_features=40000, sublinear_tf=True, ngram_range=(1, 2))
    pool_mat = pool_vec.fit_transform(pool_texts)
    pool_q_mat = pool_vec.transform([it["question"] for it in sampled_items])

    n_comp_pool = min(96, max(1, pool_mat.shape[0] - 1), max(1, pool_mat.shape[1] - 1))
    if n_comp_pool >= 2:
        svd = TruncatedSVD(n_components=n_comp_pool, random_state=seed)
        pool_lsa = normalize(svd.fit_transform(pool_mat))
        q_lsa = normalize(svd.transform(pool_q_mat))
    else:
        pool_lsa = normalize(pool_mat).toarray()
        q_lsa = normalize(pool_q_mat).toarray()

    # Build sparse bridge graph across the ~10k pooled paragraphs (vectorized top-k + entity index)
    sim_dense = (pool_mat @ pool_mat.T).toarray()
    np.fill_diagonal(sim_dense, 0.0)
    ent_to_paras: dict[str, list[int]] = defaultdict(list)
    para_ents: list[set[str]] = []
    for i in range(len(pool_texts)):
        ents = _extract_entities(pool_titles[i] + " " + pool_texts[i][:300])
        para_ents.append(ents)
        for e in ents:
            ent_to_paras[e].append(i)

    pool_adj: list[list[tuple[int, float]]] = [[] for _ in range(len(pool_texts))]
    top_nb_pool = max(1, min(8, len(pool_texts) - 1))
    for i in range(len(pool_texts)):
        cands: dict[int, float] = {}
        row = sim_dense[i]
        top_idx = np.argpartition(row, -top_nb_pool)[-top_nb_pool:]
        for j in top_idx:
            j = int(j)
            if j != i and row[j] >= 0.14:
                cands[j] = float(row[j])
        shared_counts: Counter = Counter()
        for e in para_ents[i]:
            plist = ent_to_paras[e]
            if len(plist) <= 25:
                for j in plist:
                    if j != i:
                        shared_counts[j] += 1
        for j, cnt in shared_counts.most_common(8):
            sc = float(row[j]) + min(0.55, 0.18 * cnt)
            if sc >= 0.14:
                cands[j] = max(cands.get(j, 0.0), sc)
        pool_adj[i] = sorted(cands.items(), key=lambda x: (-x[1], x[0]))[:8]

    preds_pooled: dict[str, dict[int, list[list[int]]]] = {
        m: {5: [], 10: []}
        for m in ("single_shot_bm25", "single_shot_tfidf_lsa", "weft_two_threshold_ring_walk")
    }
    for qi in range(len(sampled_items)):
        q_scores = (pool_q_mat.getrow(qi) @ pool_mat.T).toarray().ravel()
        lsa_scores = (q_lsa[qi] @ pool_lsa.T).ravel()
        for k in (5, 10):
            kk = min(k, len(pool_texts))
            bm_cand = np.argpartition(q_scores, -kk)[-kk:]
            preds_pooled["single_shot_bm25"][k].append(
                [int(i) for i in bm_cand[np.argsort(-q_scores[bm_cand], kind="stable")]]
            )
            lsa_cand = np.argpartition(lsa_scores, -kk)[-kk:]
            preds_pooled["single_shot_tfidf_lsa"][k].append(
                [int(i) for i in lsa_cand[np.argsort(-lsa_scores[lsa_cand], kind="stable")]]
            )
            preds_pooled["weft_two_threshold_ring_walk"][k].append(
                _ring_walk_rank(q_scores, pool_adj, k=k, seed_count=3, tau_latch=0.14, bridge_weight=0.75)
            )

    pooled_results = {
        m: _eval_retrieval_metrics(pooled_records, kmap) for m, kmap in preds_pooled.items()
    }

    # 3. Sub-question hop prefix-block cache reuse (hop 1 -> hop 2 -> ... -> final hop)
    reranked_cache = RadixPrefixCache(block_chars=BLOCK_CHARS, lru_capacity=8192)
    static_ring_cache = RadixPrefixCache(block_chars=BLOCK_CHARS, lru_capacity=8192)
    total_hops = 0

    for item in dev_items:
        steps = item["decompositionSteps"]
        paras = item["paragraphs"]
        p_texts = [f"{p.get('title', '')}. {p['paragraphText']}" for p in paras]
        vec = TfidfVectorizer(max_features=3000, sublinear_tf=True)
        p_mat = vec.fit_transform(p_texts)

        # Build static ring-ordered branch prefix over the question's candidate cluster
        # Center pivot = paragraph with max total link affinity to other paragraphs
        sim_p = (p_mat @ p_mat.T).toarray()
        np.fill_diagonal(sim_p, 0.0)
        pivot = int(np.argmax(sim_p.sum(axis=1)))
        others = [i for i in range(len(paras)) if i != pivot]
        others.sort(key=lambda i: (-sim_p[pivot, i], i))
        ring_order = []
        left, right = [], []
        for idx_pos, pid in enumerate(others):
            if idx_pos % 2 == 0:
                left.append(pid)
            else:
                right.append(pid)
        ring_order = list(reversed(left)) + [pivot] + right
        static_branch_prefix = "\n\n".join(p_texts[i] for i in ring_order[:10])[:CONTEXT_CHAR_BUDGET]

        accumulated: set[int] = set()
        for step in steps:
            total_hops += 1
            sq_vec = vec.transform([step["question"]])
            sq_scores = (sq_vec @ p_mat.T).toarray().ravel()
            top_step = [int(i) for i in np.argsort(-sq_scores, kind="stable")[:4]]
            accumulated.update(top_step)
            # Re-ranked per-hop RAG: sorts accumulated evidence by current sub-question score
            reranked_ids = sorted(accumulated, key=lambda i: (-sq_scores[i], i))[:10]
            reranked_ctx = "\n\n".join(p_texts[i] for i in reranked_ids)[:CONTEXT_CHAR_BUDGET]
            reranked_cache.observe(reranked_ctx)

            # Static ring-branch prefix: invariant across hops of this reasoning chain
            static_ring_cache.observe(static_branch_prefix)

    return {
        "devQuestions": len(dev_items),
        "perQuestion20ParaPool": per_q_results,
        "pooledCorpus": {
            "questions": len(sampled_items),
            "totalParagraphs": len(pool_texts),
            "methods": pooled_results,
        },
        "subQuestionHopCacheReuse": {
            "totalSubQuestionHops": total_hops,
            "rerankedPerHopRag": reranked_cache.summary(),
            "staticRingBranchPrefix": static_ring_cache.summary(),
        },
    }


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def run(args) -> int:
    t0 = time.perf_counter()
    wa = run_workload_a(
        eval_questions_path=Path(args.eval_questions),
        se_corpus_dir=Path(args.se_corpus_dir),
        ring_center_path=Path(args.ring_center),
        ring_edge_path=Path(args.ring_edge),
        seed=args.seed,
        budget_chars=args.budget_chars,
    )
    wb = run_workload_b(
        musique_dev_path=Path(args.musique_dev),
        seed=args.seed,
        pooled_questions=args.musique_pooled_questions,
    )
    elapsed = round(time.perf_counter() - t0, 3)

    receipt = {
        "kind": "weft-v2-prefix-cache-bench-v1",
        "schemaVersion": 1,
        "seed": args.seed,
        "elapsedSec": elapsed,
        "inputs": {
            "evalQuestions": {"path": args.eval_questions, "sha256": sha256_file(Path(args.eval_questions))},
            "ringCenter": {"path": args.ring_center, "sha256": sha256_file(Path(args.ring_center))},
            "ringEdge": {"path": args.ring_edge, "sha256": sha256_file(Path(args.ring_edge))},
            "musiqueDev": {"path": args.musique_dev, "sha256": sha256_file(Path(args.musique_dev))},
        },
        "workloadA_sePrefixCache": wa,
        "workloadB_musiqueMultiHop": wb,
        "gates": {
            "cpuOnlyNoGpu": True,
            "zeroUnitTextInReceipt": True,
            "matchedBudgetEnforced": True,
        },
    }
    write_json(Path(args.out), receipt)
    print(json.dumps({"kind": receipt["kind"], "elapsedSec": elapsed, "out": args.out}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-questions", default="results/weft-se-evalq-sqa/eval-questions.jsonl")
    parser.add_argument("--se-corpus-dir", default="results/weft-se-corpus-sqa")
    parser.add_argument("--ring-center", default="D:/weft-v2-corpora/se-ring-assembly-sqa/weft-ring-center-documents.jsonl")
    parser.add_argument("--ring-edge", default="D:/weft-v2-corpora/se-ring-assembly-sqa/weft-ring-edge-documents.jsonl")
    parser.add_argument("--musique-dev", default="D:/weft-v2-corpora/musique/musique_dev_eval.jsonl")
    parser.add_argument("--musique-pooled-questions", type=int, default=500)
    parser.add_argument("--budget-chars", type=int, default=CONTEXT_CHAR_BUDGET)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", default="results/weft-v2-prefix-cache-bench/receipt.json")
    args = parser.parse_args()
    try:
        return run(args)
    except PrefixCacheBenchError as exc:
        print(json.dumps({"error": exc.code, "detail": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
