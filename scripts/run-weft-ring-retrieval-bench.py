#!/usr/bin/env python3
"""CPU-only Benchmark: Concentric Mirror-Latch Retrieval (A -> A' + X) vs.
Flat BM25, Flat Dense (TF-IDF SVD), and Positional-Window (Parent/Stream) Retrieval.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES="-1"`, `OMP_NUM_THREADS="2"`,
`torch.set_num_threads(2)`) with zero GPU/VRAM usage and zero unit text in stdout
or receipt JSON.

Benchmarks:
  1. Ubuntu IRC Held-Out Test (10 interleaved test logs, 583 threads, 296 with n>=3):
     - Evaluates BOTH Gold/Oracle Ring Index and Predicted Weft Ring Index
       (SE2 SHA-verified zero-shot scores + Strict-Latch clustering, zero gold
       thread IDs revealed).
     - Query = symptom opener body (first 70% tokens if >=8 tokens, else full body);
       opener A excluded from scoring credit.
     - Measures Closing-Latch A' Recall@4/6, Pivot+Latch Joint Recall@4/6, and
       Low-Lexical-Overlap Hard Stratum Recall (Jaccard(q, A') < 0.10).
  2. Stack Exchange SQA Held-Out Multi-Unit Threads (865 eval-questions with n>=4):
     - Evaluates Gold Thread Ring Index and Predicted Weft Ring Index (SE2 pairs.npz
       + Strict-Latch clustering over 7,447 held-out eval units).
     - Measures Best-Answer & Any-Answer Recall@4/6, Author-Disjoint Counterpart
       Coverage, and RadixAttention 64-char Prefix-Block Cache Hit Rate (LRU-8192
       & unbounded).

Usage:
  CUDA_VISIBLE_DEVICES="-1" OMP_NUM_THREADS="2" python scripts/run-weft-ring-retrieval-bench.py
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import hashlib
import importlib.util
import json
import math
import random
import re
import sys
import time
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from transformers import AutoModel, AutoTokenizer

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[1]
STAGER_PATH = ROOT / "scripts" / "stage-weft-v2-corpora.py"
TRAINER_PATH = ROOT / "scripts" / "train-weft-specialist.py"
EXPECTED_SE2_SHA256 = "c7347c76c70066ccc64c86a53678592f41fd03393fb7b15998885683229c3885"
DEFAULT_BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

SEED = 20261203
BLOCK_CHARS = 64
TOKEN_RE = re.compile(r"[a-z0-9_]+")
IRC_SPEAKER_RE = re.compile(r"^(?:\[\d{2}:\d{2}\]\s+)?<([^>]+)>\s*(.*)$")


# ---------------------------------------------------------------------------
# Typed fail-closed errors
# ---------------------------------------------------------------------------

class RingRetrievalBenchError(Exception):
    code = "WEFT_RING_RETRIEVAL_ERROR"

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class InputMissing(RingRetrievalBenchError):
    code = "WEFT_RING_RETRIEVAL_INPUT_MISSING"


class ModelHashMismatch(RingRetrievalBenchError):
    code = "WEFT_RING_RETRIEVAL_MODEL_HASH_MISMATCH"


class SchemaValidationError(RingRetrievalBenchError):
    code = "WEFT_RING_RETRIEVAL_SCHEMA_ERROR"


class LicenseTextLeak(RingRetrievalBenchError):
    code = "WEFT_RING_RETRIEVAL_TEXT_LEAK"


# ---------------------------------------------------------------------------
# Integrity, text-leak guard, and module helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    if not path.is_file():
        raise InputMissing(f"required file missing: {path}")
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _assert_no_text_keys(obj: Any, path: Path) -> None:
    forbidden = {
        "text", "body", "textA", "textB", "question", "expectedAnswer",
        "answer", "query", "textPreview",
    }
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in forbidden:
                raise LicenseTextLeak(f"refusing to write text field '{k}' into {path}")
            _assert_no_text_keys(v, path)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_text_keys(item, path)


def write_json(path: Path, payload: Any) -> None:
    _assert_no_text_keys(payload, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text + "\n")


def load_module(name: str, path: Path) -> Any:
    if not path.is_file():
        raise InputMissing(f"required script missing: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise SchemaValidationError(f"cannot load module spec from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def jaccard_tokens(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    return (len(a & b) / union) if union else 0.0


def strip_irc_header(line: str) -> tuple[str | None, str]:
    m = IRC_SPEAKER_RE.match(line.strip())
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return None, line.strip()


def make_opener_query(body_text: str) -> str:
    """Create symptom query from the opening message (first 70% of tokens if >=8
    tokens, else full body) so exact string copying is avoided on long openers.
    """
    words = body_text.split()
    if len(words) >= 8:
        keep = max(4, int(math.ceil(0.70 * len(words))))
        return " ".join(words[:keep])
    return body_text


# ---------------------------------------------------------------------------
# Fast BM25, Dense TF-IDF+SVD, and RadixAttention Cache
# ---------------------------------------------------------------------------

class FastBM25Index:
    """Exact sparse-matrix BM25 (k1=1.2, b=0.75) over a unit list."""

    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75) -> None:
        self.n = len(texts)
        self.k1 = k1
        self.b = b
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
        # O(n) partial selection preserving exact smaller-index tie-break
        tie_broken = scores - np.arange(self.n, dtype=np.float64) * 1e-12
        top_idx = np.argpartition(-tie_broken, k - 1)[:k]
        top_idx = top_idx[np.argsort(-tie_broken[top_idx])]
        return top_idx.tolist()


class DenseTfidfSvdIndex:
    """Fast CPU TF-IDF + TruncatedSVD L2-normalized semantic vector retriever."""

    def __init__(self, texts: list[str], n_components: int = 128, seed: int = SEED) -> None:
        self.n = len(texts)
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            token_pattern=r"[a-z0-9_]+",
            max_features=20000,
            sublinear_tf=True,
        )
        tfidf = self.vectorizer.fit_transform(texts)
        dim = min(n_components, max(2, min(tfidf.shape) - 1))
        self.svd = TruncatedSVD(n_components=dim, random_state=seed)
        emb = self.svd.fit_transform(tfidf)
        self.doc_emb = normalize(emb, norm="l2").astype(np.float32)

    def topk(self, query_text: str, k: int) -> list[int]:
        q_tfidf = self.vectorizer.transform([query_text])
        q_emb = normalize(self.svd.transform(q_tfidf), norm="l2").astype(np.float32)[0]
        sims = (self.doc_emb @ q_emb).astype(np.float64)
        if k >= self.n:
            return np.lexsort((np.arange(self.n), -sims)).tolist()
        tie_broken = sims - np.arange(self.n, dtype=np.float64) * 1e-12
        top_idx = np.argpartition(-tie_broken, k - 1)[:k]
        top_idx = top_idx[np.argsort(-tie_broken[top_idx])]
        return top_idx.tolist()


class RadixPrefixCache:
    """Exact SGLang-style chained-hash 64-char KV prefix block cache."""

    def __init__(self, block_chars: int = BLOCK_CHARS, lru_capacity: int = 8192) -> None:
        self.block_chars = block_chars
        self.lru_capacity = lru_capacity
        self.unbounded_nodes: set[bytes] = set()
        self.lru_nodes: OrderedDict[bytes, None] = OrderedDict()
        self.total_blocks = 0
        self.unbounded_hits = 0
        self.lru_hits = 0
        self.unique_blocks_allocated = 0

    def observe(self, context_str: str) -> None:
        n_blocks = len(context_str) // self.block_chars
        if n_blocks <= 0:
            return
        parent_hash = b"\x00" * 16
        u_alive = True
        l_alive = True
        for b in range(n_blocks):
            blk = context_str[b * self.block_chars:(b + 1) * self.block_chars].encode("utf-8")
            node = hashlib.blake2b(parent_hash + blk, digest_size=16).digest()
            parent_hash = node
            if u_alive and node in self.unbounded_nodes:
                self.unbounded_hits += 1
            else:
                u_alive = False
                if node not in self.unbounded_nodes:
                    self.unbounded_nodes.add(node)
                    self.unique_blocks_allocated += 1
            if l_alive and node in self.lru_nodes:
                self.lru_hits += 1
                self.lru_nodes.move_to_end(node)
            else:
                l_alive = False
                self.lru_nodes[node] = None
                self.lru_nodes.move_to_end(node)
                if len(self.lru_nodes) > self.lru_capacity:
                    self.lru_nodes.popitem(last=False)
            self.total_blocks += 1

    def stats(self) -> dict[str, Any]:
        return {
            "totalBlocks": self.total_blocks,
            "unboundedHitRate": round(self.unbounded_hits / self.total_blocks, 6) if self.total_blocks else 0.0,
            "lruHitRate": round(self.lru_hits / self.total_blocks, 6) if self.total_blocks else 0.0,
            "uniqueKvBlocks": self.unique_blocks_allocated,
        }


# ---------------------------------------------------------------------------
# Strict-Latch Clustering + Concentric Ring Index & Mirror-Latch Retrieval
# ---------------------------------------------------------------------------

def strict_latch_cluster(
    node_ids: list[int],
    pair_scores: dict[tuple[int, int], float],
    tau_pivot: float,
    tau_latch: float,
) -> list[list[int]]:
    """Agglomerative Strict-Latch Ring-Closure clustering:
    Two clusters (Ci, Cj) merge iff:
      (1) max cross-pair >= tau_pivot (pivot/bridge support), AND
      (2) min cross-pair >= tau_latch (100% cross-pairs clear latch floor).
    """
    clusters: dict[int, list[int]] = {nid: [nid] for nid in node_ids}
    # Build sorted candidate edges >= tau_pivot
    cand_edges = sorted(
        (
            (s, u, v)
            for (u, v), s in pair_scores.items()
            if s >= tau_pivot
        ),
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

    return [sorted(members) for members in clusters.values()]


class RingKnowledgeIndex:
    """Stores Concentric Rings [A, ..., X, ..., A'] and maps every unit ID in
    O(1) to its ring, central pivot X, and exact Zawjayn mirror counterpart.
    """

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

    def retrieve(
        self,
        seed_id: int,
        k: int,
        fallback_ranked: list[int],
    ) -> tuple[list[int], list[int]]:
        """O(1) Mirror-Latch lookup from seed_id.

        Returns (selected_ids_budget_k, canonical_ring_ordered_ids) so
        scoring checks retrieved unit IDs while prefix-cache evaluation uses
        the canonical ring serialization [A, ..., X, ..., A'].
        """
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

        # 1. Matched shell u*, its exact Zawjayn mirror Latch, and Central Pivot X
        add_uid(seed_id)
        add_uid(mirror)
        add_uid(pivot)

        # 2. Expand concentrically around seed's shell and pivot until budget k
        pos_seed = self.unit_to_pos[seed_id]
        n = len(ring)
        # Alternate outer/inner mirrors then pivot neighbors
        for delta in range(1, n):
            for cand_pos in (pos_seed + delta, pos_seed - delta):
                if 0 <= cand_pos < n:
                    add_uid(ring[cand_pos])
                    add_uid(self.mirror_of.get(ring[cand_pos]))
                if len(picked) >= k:
                    break
            if len(picked) >= k:
                break

        # Canonical ring order for static RadixAttention prefix serialization
        pos_map = self.unit_to_pos
        ring_canonical = sorted((u for u in picked if u in seen and u in pos_map), key=lambda u: pos_map[u])

        # If ring size < k, pad remaining slots from fallback_ranked
        extra: list[int] = []
        for uid in fallback_ranked:
            if len(picked) >= k:
                break
            if uid not in seen:
                seen.add(uid)
                picked.append(uid)
                extra.append(uid)

        return picked, ring_canonical + extra


def build_concentric_ring_from_cluster(
    member_ids: list[int],
    pair_scores: dict[tuple[int, int], float],
    authors: list[str | int | None],
    tok_sets: list[set[str]],
    anchor_first: int | None = None,
    anchor_last: int | None = None,
    anchor_pivot: int | None = None,
) -> tuple[list[int], int]:
    """Build [A, ..., X, ..., A'] ring order and return (ordered_ids, pivot_id)."""
    n = len(member_ids)
    if n == 1:
        return list(member_ids), member_ids[0]
    if n == 2:
        return list(member_ids), member_ids[0]

    def sc(u: int, v: int) -> float:
        if u == v:
            return 1.0
        return pair_scores.get((u, v) if u < v else (v, u), 0.0)

    # Gold IRC ring mode pins opener A at pos 0, closing Latch A' at pos n-1, pivot X at center
    if anchor_first is not None and anchor_last is not None and anchor_pivot is not None:
        mids = [u for u in member_ids if u not in (anchor_first, anchor_last, anchor_pivot)]
        mids.sort(key=lambda u: (-round(sc(u, anchor_pivot), 12), u))
        shells: list[tuple[int, int]] = []
        while len(mids) >= 2:
            u_k = mids.pop(0)
            best_i = 0
            best_r = None
            for i in range(min(len(mids), 6)):
                c = mids[i]
                auth_d = int(authors[u_k] is not None and authors[c] is not None and authors[u_k] != authors[c])
                lex_d = round(1.0 - jaccard_tokens(tok_sets[u_k], tok_sets[c]), 6)
                r = (auth_d, lex_d, -i)
                if best_r is None or r > best_r:
                    best_r = r
                    best_i = i
            shells.append((u_k, mids.pop(best_i)))
        odd = mids[0] if mids else None
        left = [anchor_first] + ([odd] if odd is not None else []) + [a for a, _ in reversed(shells)]
        right = [b for _, b in shells] + [anchor_last]
        return left + [anchor_pivot] + right, anchor_pivot

    # General predicted/SE ring mode: 'Amud pivot X = argmax sum_{v != u} s(u, v)
    sum_s = {u: sum(sc(u, v) for v in member_ids if v != u) for u in member_ids}
    pivot = min(member_ids, key=lambda u: (-round(sum_s[u], 12), u))
    rem = sorted((u for u in member_ids if u != pivot), key=lambda u: (-round(sc(u, pivot), 12), u))
    shells = []
    while len(rem) >= 2:
        u_k = rem.pop(0)
        u_aff = sc(u_k, pivot)
        best_i = 0
        best_r = None
        for i in range(min(len(rem), 6)):
            c = rem[i]
            aff_gap = round(abs(u_aff - sc(c, pivot)), 6)
            band = int(aff_gap <= 0.03)
            auth_d = int(authors[u_k] is not None and authors[c] is not None and authors[u_k] != authors[c])
            lex_d = round(1.0 - jaccard_tokens(tok_sets[u_k], tok_sets[c]), 6)
            r = (band, auth_d, lex_d, -aff_gap, -i)
            if best_r is None or r > best_r:
                best_r = r
                best_i = i
        shells.append((u_k, rem.pop(best_i)))
    odd = rem[0] if rem else None
    left = ([odd] if odd is not None else []) + [a for a, _ in reversed(shells)]
    right = [b for _, b in shells]
    return left + [pivot] + right, pivot


# ---------------------------------------------------------------------------
# SE2 CPU Scorer for Ubuntu IRC Predicted Ring Index
# ---------------------------------------------------------------------------

def score_irc_pairs_with_se2(
    texts: list[str],
    candidate_pairs: list[tuple[int, int]],
    model_pt: Path,
    base_model_name: str,
) -> dict[tuple[int, int], float]:
    """Score within-log IRC candidate pairs on CPU using SHA-verified SE2."""
    actual_sha = sha256_file(model_pt)
    if actual_sha != EXPECTED_SE2_SHA256:
        raise ModelHashMismatch(
            f"SE2 model hash mismatch: expected {EXPECTED_SE2_SHA256}, got {actual_sha}"
        )
    trainer = load_module("train_weft_specialist", TRAINER_PATH)
    ckpt = torch.load(model_pt, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        state_dict = ckpt.get("model_state_dict") or ckpt.get("state") or ckpt
    else:
        state_dict = ckpt

    tokenizer = AutoTokenizer.from_pretrained(base_model_name, local_files_only=True)
    encoder = AutoModel.from_pretrained(base_model_name, local_files_only=True)
    model = trainer.build_model(encoder)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    # Length-sorted CPU encoding cuts padding overhead on short IRC lines.
    order_by_len = sorted(range(len(texts)), key=lambda idx: len(texts[idx]))
    all_pooled = torch.empty((len(texts), encoder.config.hidden_size), dtype=torch.float32)
    with torch.no_grad():
        for start in range(0, len(order_by_len), 128):
            batch_idx = order_by_len[start:start + 128]
            batch = [texts[i] for i in batch_idx]
            enc = model.encode(tokenizer, batch, 128, "cpu")
            all_pooled[torch.tensor(batch_idx, dtype=torch.long)] = enc["pooled"].cpu()

    scores_out: dict[tuple[int, int], float] = {}
    with torch.no_grad():
        for start in range(0, len(candidate_pairs), 4096):
            batch_pairs = candidate_pairs[start:start + 4096]
            ia = torch.tensor([p[0] for p in batch_pairs], dtype=torch.long)
            ib = torch.tensor([p[1] for p in batch_pairs], dtype=torch.long)
            ea = all_pooled[ia]
            eb = all_pooled[ib]
            s_ab = torch.sigmoid(model.link_logits(ea, eb))
            s_ba = torch.sigmoid(model.link_logits(eb, ea))
            sym = (0.5 * (s_ab + s_ba)).cpu().numpy()
            for idx, (u, v) in enumerate(batch_pairs):
                pair = (u, v) if u < v else (v, u)
                scores_out[pair] = float(sym[idx])
    return scores_out


# ---------------------------------------------------------------------------
# Benchmark 1: Ubuntu IRC Held-Out Interleaved Logs
# ---------------------------------------------------------------------------

def run_ubuntu_irc_benchmark(
    irc_test_dir: Path,
    se2_model_pt: Path,
    ks: tuple[int, ...] = (4, 6),
    window_radius: int = 35,
) -> dict[str, Any]:
    if not irc_test_dir.is_dir():
        raise InputMissing(f"Ubuntu IRC test directory missing: {irc_test_dir}")
    stager = load_module("stage_weft_v2_corpora", STAGER_PATH)

    ascii_files = sorted(irc_test_dir.glob("*.ascii.txt"))
    if not ascii_files:
        raise InputMissing(f"no *.ascii.txt files in {irc_test_dir}")

    units_list: list[dict[str, Any]] = []
    threads_map: dict[str, list[int]] = defaultdict(list)
    log_streams: dict[str, list[int]] = defaultdict(list)
    reply_deg: dict[int, int] = defaultdict(int)

    for ascii_path in ascii_files:
        stem = ascii_path.name[:-len(".ascii.txt")]
        ann_path = irc_test_dir / f"{stem}.annotation.txt"
        if not ann_path.is_file():
            raise InputMissing(f"missing IRC annotation file: {ann_path}")
        ascii_txt = ascii_path.read_text(encoding="utf-8", errors="replace")
        ann_txt = ann_path.read_text(encoding="utf-8", errors="replace")
        u_dict, t_dict, _ = stager.parse_irc_log(stem, ascii_txt, ann_txt)

        # Compute reply-degree inside log for Gold pivot X
        idx_to_uid_local: dict[int, str] = {}
        for uid, urec in u_dict.items():
            idx_to_uid_local[urec["idx"]] = uid

        local_deg: dict[str, int] = defaultdict(int)
        for raw in ann_txt.splitlines():
            parts = raw.strip().split()
            if len(parts) >= 2:
                a_i, b_i = int(parts[0]), int(parts[1])
                if a_i in idx_to_uid_local and b_i in idx_to_uid_local and a_i != b_i:
                    local_deg[idx_to_uid_local[a_i]] += 1
                    local_deg[idx_to_uid_local[b_i]] += 1

        # Add in strict chronological order within log
        ordered_local = sorted(u_dict.values(), key=lambda x: x["idx"])
        uid_to_gid: dict[str, int] = {}
        for urec in ordered_local:
            speaker, body = strip_irc_header(urec["text"])
            gid = len(units_list)
            uid_to_gid[urec["id"]] = gid
            units_list.append({
                "gid": gid,
                "uid": urec["id"],
                "log": stem,
                "idx": urec["idx"],
                "thread": urec["thread"],
                "speaker": speaker,
                "body": body if body else urec["text"],
            })
            log_streams[stem].append(gid)
            reply_deg[gid] = local_deg.get(urec["id"], 0)
        for tid, member_uids in t_dict.items():
            threads_map[tid] = sorted((uid_to_gid[m] for m in member_uids), key=lambda g: units_list[g]["idx"])

    texts = [u["body"] for u in units_list]
    speakers = [u["speaker"] for u in units_list]
    tok_sets = [set(tokenize(t)) for t in texts]
    unit_char_lens = [len(t) for t in texts]
    stream_pos = {}
    for stem, gids in log_streams.items():
        for pos, gid in enumerate(gids):
            stream_pos[gid] = (stem, pos)

    bm25 = FastBM25Index(texts)
    dense = DenseTfidfSvdIndex(texts, n_components=128, seed=SEED)

    # Build Gold Ring Index over multi-turn threads (n >= 3)
    gold_ring_index = RingKnowledgeIndex()
    eval_queries: list[dict[str, Any]] = []
    for tid in sorted(threads_map):
        members = threads_map[tid]
        if len(members) == 1:
            gold_ring_index.add_ring(members, members[0])
            continue
        if len(members) == 2:
            gold_ring_index.add_ring(members, members[0])
            continue
        opener = members[0]
        latch = members[-1]
        mids = members[1:-1]
        pivot = min(mids, key=lambda g: (-reply_deg[g], g))
        # Gold ring places A at 0, A' at n-1, X at center
        gold_scores = {}
        for i, a_id in enumerate(members):
            for b_id in members[i + 1:]:
                pair = (a_id, b_id) if a_id < b_id else (b_id, a_id)
                gold_scores[pair] = 0.95
        ordered_ring, _ = build_concentric_ring_from_cluster(
            members,
            gold_scores,
            speakers,
            tok_sets,
            anchor_first=opener,
            anchor_last=latch,
            anchor_pivot=pivot,
        )
        gold_ring_index.add_ring(ordered_ring, pivot)

        q_text = make_opener_query(units_list[opener]["body"])
        q_toks = set(tokenize(q_text))
        j_qa = jaccard_tokens(q_toks, tok_sets[latch])
        eval_queries.append({
            "tid": tid,
            "opener": opener,
            "latch": latch,
            "pivot": pivot,
            "query": q_text,
            "lowOverlap": j_qa < 0.10,
            "jaccardQLatch": j_qa,
        })

    # Build Predicted Weft Ring Index (SE2 zero-shot + Strict-Latch, zero gold thread IDs)
    cand_pairs: list[tuple[int, int]] = []
    for stem, gids in log_streams.items():
        n_log = len(gids)
        for i in range(n_log):
            ga = gids[i]
            for j in range(i + 1, n_log):
                gb = gids[j]
                if units_list[gb]["idx"] - units_list[ga]["idx"] > window_radius:
                    break
                cand_pairs.append((ga, gb) if ga < gb else (gb, ga))

    se2_scores = score_irc_pairs_with_se2(texts, cand_pairs, se2_model_pt, DEFAULT_BASE_MODEL)
    pred_ring_index = RingKnowledgeIndex()
    pred_cluster_sizes: list[int] = []
    for stem in sorted(log_streams):
        gids = log_streams[stem]
        gid_set = set(gids)
        local_scores = {
            pair: sc
            for pair, sc in se2_scores.items()
            if pair[0] in gid_set and pair[1] in gid_set
        }
        clusters = strict_latch_cluster(gids, local_scores, tau_pivot=0.65, tau_latch=0.35)
        for cl in clusters:
            pred_cluster_sizes.append(len(cl))
            ordered_cl, piv = build_concentric_ring_from_cluster(
                cl, local_scores, speakers, tok_sets
            )
            pred_ring_index.add_ring(ordered_cl, piv)

    # Evaluate all retrievers at matched budget k in {4, 6}
    def positional_window(seed: int, k: int) -> list[int]:
        stem, pos = stream_pos[seed]
        stream = log_streams[stem]
        # Symmetric chronological window around seed in the interleaved log
        half = (k - 1) // 2
        start = max(0, pos - half)
        end = min(len(stream), start + k)
        start = max(0, end - k)
        return stream[start:end]

    results_by_k: dict[str, Any] = {}
    for k in ks:
        methods = (
            "flat_bm25_topk",
            "flat_tfidf_svd_topk",
            "positional_window_parent",
            "concentric_mirror_latch_gold",
            "concentric_mirror_latch_pred",
        )
        metrics: dict[str, dict[str, float | int]] = {
            m: {
                "queries": 0,
                "latchHits": 0,
                "pivotHits": 0,
                "jointHits": 0,
                "lowOverlapQueries": 0,
                "lowOverlapLatchHits": 0,
                "lowOverlapJointHits": 0,
                "tokensSum": 0,
                "unitsSum": 0,
            }
            for m in methods
        }
        caches = {m: RadixPrefixCache() for m in methods}

        for qrow in eval_queries:
            q = qrow["query"]
            opener = qrow["opener"]
            latch = qrow["latch"]
            pivot = qrow["pivot"]
            low_ov = qrow["lowOverlap"]

            bm_topk = bm25.topk(q, k)
            svd_topk = dense.topk(q, k)
            seed_bm = bm_topk[0]
            win_ids = positional_window(seed_bm, k)
            gold_ids, gold_canon = gold_ring_index.retrieve(seed_bm, k, bm_topk)
            pred_ids, pred_canon = pred_ring_index.retrieve(seed_bm, k, bm_topk)

            arms_sel = {
                "flat_bm25_topk": (bm_topk, bm_topk),
                "flat_tfidf_svd_topk": (svd_topk, svd_topk),
                "positional_window_parent": (win_ids, win_ids),
                "concentric_mirror_latch_gold": (gold_ids, gold_canon),
                "concentric_mirror_latch_pred": (pred_ids, pred_canon),
            }
            for m, (sel, ctx_order) in arms_sel.items():
                # Exclude opener A itself from scoring credit!
                credited = set(sel) - {opener}
                hit_l = int(latch in credited)
                hit_p = int(pivot in credited)
                hit_j = int(hit_l and hit_p)
                st = metrics[m]
                st["queries"] += 1
                st["latchHits"] += hit_l
                st["pivotHits"] += hit_p
                st["jointHits"] += hit_j
                if low_ov:
                    st["lowOverlapQueries"] += 1
                    st["lowOverlapLatchHits"] += hit_l
                    st["lowOverlapJointHits"] += hit_j
                st["unitsSum"] += len(sel)
                ctx_str = "\n".join(texts[u] for u in ctx_order)
                st["tokensSum"] += len(ctx_str) // 4
                caches[m].observe(ctx_str)

        summary_k = {}
        for m in methods:
            st = metrics[m]
            qn = st["queries"]
            lqn = st["lowOverlapQueries"]
            summary_k[m] = {
                "queries": qn,
                "latchRecall": round(st["latchHits"] / qn, 6) if qn else 0.0,
                "pivotRecall": round(st["pivotHits"] / qn, 6) if qn else 0.0,
                "pivotPlusLatchJointRecall": round(st["jointHits"] / qn, 6) if qn else 0.0,
                "lowOverlapQueries": lqn,
                "lowOverlapLatchRecall": round(st["lowOverlapLatchHits"] / lqn, 6) if lqn else 0.0,
                "lowOverlapJointRecall": round(st["lowOverlapJointHits"] / lqn, 6) if lqn else 0.0,
                "meanRetrievedUnits": round(st["unitsSum"] / qn, 3) if qn else 0.0,
                "meanRetrievedTokens": round(st["tokensSum"] / qn, 2) if qn else 0.0,
                "radixCache": caches[m].stats(),
            }
        results_by_k[f"k={k}"] = summary_k

    return {
        "corpus": "ubuntu_irc_heldout_test",
        "logsCount": len(ascii_files),
        "totalUnits": len(units_list),
        "totalThreads": len(threads_map),
        "multiTurnQueriesN3Plus": len(eval_queries),
        "lowOverlapStratumQueries": sum(1 for q in eval_queries if q["lowOverlap"]),
        "predictedStrictLatchClusters": {
            "count": len(pred_cluster_sizes),
            "sizeMax": max(pred_cluster_sizes) if pred_cluster_sizes else 0,
            "size3Plus": sum(1 for s in pred_cluster_sizes if s >= 3),
            "tauPivot": 0.65,
            "tauLatch": 0.35,
            "windowRadius": window_radius,
        },
        "results": results_by_k,
    }


# ---------------------------------------------------------------------------
# Benchmark 2: Stack Exchange SQA Held-Out Multi-Unit Threads (n >= 4)
# ---------------------------------------------------------------------------

def run_se_sqa_benchmark(
    corpus_dir: Path,
    pairs_npz: Path,
    evalq_jsonl: Path,
    ks: tuple[int, ...] = (4, 6),
) -> dict[str, Any]:
    for req in (
        corpus_dir / "units.json",
        corpus_dir / "threads.json",
        corpus_dir / "splits.json",
        pairs_npz,
        evalq_jsonl,
    ):
        if not req.is_file():
            raise InputMissing(f"required SE input missing: {req}")

    units = json.loads((corpus_dir / "units.json").read_text(encoding="utf-8"))
    threads = json.loads((corpus_dir / "threads.json").read_text(encoding="utf-8"))
    splits = json.loads((corpus_dir / "splits.json").read_text(encoding="utf-8"))
    eval_threads = set(splits["evalThreadKeys"])

    # Held-out eval units sorted deterministically by (theme, createdAt, key)
    eval_unit_records = sorted(
        (u for u in units.values() if u["thread"] in eval_threads),
        key=lambda u: (u["theme"], u.get("createdAt") or "", u["key"]),
    )
    eval_keys = [u["key"] for u in eval_unit_records]
    key_to_gid = {k: i for i, k in enumerate(eval_keys)}
    texts = [f"## {u['theme']} / {u['type']}\n{u['text']}\n\n" for u in eval_unit_records]
    bodies = [u["text"] for u in eval_unit_records]
    authors = [u.get("userId") for u in eval_unit_records]
    tok_sets = [set(tokenize(b)) for b in bodies]

    # Load eval-to-eval SE2 pair scores from pairs.npz in one vectorized pass
    with np.load(pairs_npz, allow_pickle=False) as data:
        npz_keys = [str(k) for k in data["unitKeys"]]
        npz_a = np.asarray(data["a"], dtype=np.int64)
        npz_b = np.asarray(data["b"], dtype=np.int64)
        npz_s = np.asarray(data["linkScore"], dtype=np.float64)

    npz_to_gid = np.full(len(npz_keys), -1, dtype=np.int32)
    for idx, uk in enumerate(npz_keys):
        if uk in key_to_gid:
            npz_to_gid[idx] = key_to_gid[uk]

    ga = npz_to_gid[npz_a]
    gb = npz_to_gid[npz_b]
    mask = (ga >= 0) & (gb >= 0)
    theme_by_gid = [u["theme"] for u in eval_unit_records]
    eval_pair_scores: dict[tuple[int, int], float] = {}
    scores_by_theme: dict[str, dict[tuple[int, int], float]] = defaultdict(dict)
    for pos in np.nonzero(mask)[0].tolist():
        u, v = int(ga[pos]), int(gb[pos])
        if u != v:
            pair = (u, v) if u < v else (v, u)
            sc = float(npz_s[pos])
            eval_pair_scores[pair] = sc
            tu = theme_by_gid[u]
            if tu == theme_by_gid[v]:
                scores_by_theme[tu][pair] = sc
    print(f"[stage] se_sqa loaded {len(eval_pair_scores)} eval pairs", file=sys.stderr, flush=True)

    # Build Gold Thread Ring Index & Predicted Strict-Latch Ring Index (within theme, zero thread IDs)
    gold_ring_index = RingKnowledgeIndex()
    for tid in sorted(eval_threads):
        m_gids = sorted(
            (key_to_gid[k] for k in threads[tid]["unitKeys"] if k in key_to_gid),
            key=lambda g: (eval_unit_records[g].get("createdAt") or "", g),
        )
        if m_gids:
            ordered_g, piv_g = build_concentric_ring_from_cluster(
                m_gids, eval_pair_scores, authors, tok_sets
            )
            gold_ring_index.add_ring(ordered_g, piv_g)

    by_theme: dict[str, list[int]] = defaultdict(list)
    for gid, u in enumerate(eval_unit_records):
        by_theme[u["theme"]].append(gid)

    pred_ring_index = RingKnowledgeIndex()
    pred_cluster_sizes: list[int] = []
    for theme in sorted(by_theme):
        tgids = by_theme[theme]
        t_scores = scores_by_theme.get(theme, {})
        # Tuned Strict-Latch parameters from Step 3 (tau_pivot=0.55, tau_latch=0.25)
        for cl in strict_latch_cluster(tgids, t_scores, tau_pivot=0.55, tau_latch=0.25):
            pred_cluster_sizes.append(len(cl))
            ordered_c, piv_c = build_concentric_ring_from_cluster(
                cl, t_scores, authors, tok_sets
            )
            pred_ring_index.add_ring(ordered_c, piv_c)
    print(
        f"[stage] se_sqa built rings: gold={len(gold_ring_index.rings)} pred={len(pred_ring_index.rings)}",
        file=sys.stderr,
        flush=True,
    )

    # Load multi-unit SE eval questions (n >= 4 and >= 1 answer unit), ordered by theme-session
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
                "threadKey": tid,
                "question": row["question"],
                "bestAns": best_ans,
                "allAns": set(ans_gids),
                "allThread": {key_to_gid[k] for k in t_keys if k in key_to_gid},
                "qAuthor": q_author,
            })

    eval_qs.sort(key=lambda r: (r["theme"], r["id"]))

    bm25 = FastBM25Index(bodies)
    dense = DenseTfidfSvdIndex(bodies, n_components=128, seed=SEED)
    max_k = max(ks)
    pre_bm = [bm25.topk(qrow["question"], max_k) for qrow in eval_qs]
    pre_svd = [dense.topk(qrow["question"], max_k) for qrow in eval_qs]
    print(f"[stage] se_sqa indexed {len(eval_qs)} queries", file=sys.stderr, flush=True)

    def positional_window(seed: int, k: int) -> list[int]:
        half = (k - 1) // 2
        start = max(0, seed - half)
        end = min(len(eval_unit_records), start + k)
        start = max(0, end - k)
        return list(range(start, end))

    results_by_k: dict[str, Any] = {}
    for k in ks:
        methods = (
            "flat_bm25_topk",
            "flat_tfidf_svd_topk",
            "positional_window_parent",
            "concentric_mirror_latch_gold",
            "concentric_mirror_latch_pred",
        )
        metrics = {
            m: {
                "queries": 0,
                "bestAnswerHits": 0,
                "anyAnswerHits": 0,
                "authorDisjointCounterpartHits": 0,
                "distinctThreadAuthorsSum": 0,
                "tokensSum": 0,
                "unitsSum": 0,
            }
            for m in methods
        }
        caches = {m: RadixPrefixCache() for m in methods}

        for q_idx, qrow in enumerate(eval_qs):
            best_ans = qrow["bestAns"]
            all_ans = qrow["allAns"]
            all_th = qrow["allThread"]
            q_author = qrow["qAuthor"]

            bm_topk = pre_bm[q_idx][:k]
            svd_topk = pre_svd[q_idx][:k]
            seed_bm = bm_topk[0]
            win_ids = positional_window(seed_bm, k)
            gold_ids, gold_canon = gold_ring_index.retrieve(seed_bm, k, bm_topk)
            pred_ids, pred_canon = pred_ring_index.retrieve(seed_bm, k, bm_topk)

            arms_sel = {
                "flat_bm25_topk": (bm_topk, bm_topk),
                "flat_tfidf_svd_topk": (svd_topk, svd_topk),
                "positional_window_parent": (win_ids, win_ids),
                "concentric_mirror_latch_gold": (gold_ids, gold_canon),
                "concentric_mirror_latch_pred": (pred_ids, pred_canon),
            }
            for m, (sel, ctx_order) in arms_sel.items():
                sel_set = set(sel)
                st = metrics[m]
                st["queries"] += 1
                st["bestAnswerHits"] += int(best_ans in sel_set)
                st["anyAnswerHits"] += int(bool(sel_set & all_ans))
                th_authors = {
                    authors[u]
                    for u in (sel_set & all_th)
                    if authors[u] is not None
                }
                st["distinctThreadAuthorsSum"] += len(th_authors)
                has_disjoint_ans = any(
                    authors[u] is not None and authors[u] != q_author
                    for u in (sel_set & all_ans)
                )
                st["authorDisjointCounterpartHits"] += int(has_disjoint_ans)
                st["unitsSum"] += len(sel)
                ctx_str = "".join(texts[u] for u in ctx_order)
                st["tokensSum"] += len(ctx_str) // 4
                caches[m].observe(ctx_str)

        summary_k = {}
        for m in methods:
            st = metrics[m]
            qn = st["queries"]
            summary_k[m] = {
                "queries": qn,
                "bestAnswerRecall": round(st["bestAnswerHits"] / qn, 6) if qn else 0.0,
                "anyAnswerRecall": round(st["anyAnswerHits"] / qn, 6) if qn else 0.0,
                "authorDisjointCounterpartCoverage": round(st["authorDisjointCounterpartHits"] / qn, 6) if qn else 0.0,
                "meanDistinctThreadAuthors": round(st["distinctThreadAuthorsSum"] / qn, 3) if qn else 0.0,
                "meanRetrievedUnits": round(st["unitsSum"] / qn, 3) if qn else 0.0,
                "meanRetrievedTokens": round(st["tokensSum"] / qn, 2) if qn else 0.0,
                "radixCache": caches[m].stats(),
            }
        results_by_k[f"k={k}"] = summary_k

    return {
        "corpus": "stack_exchange_sqa_heldout_eval",
        "evalUnits": len(eval_unit_records),
        "evalThreadsTotal": len(eval_threads),
        "multiUnitQueriesN4Plus": len(eval_qs),
        "predictedStrictLatchClusters": {
            "count": len(pred_cluster_sizes),
            "sizeMax": max(pred_cluster_sizes) if pred_cluster_sizes else 0,
            "size4Plus": sum(1 for s in pred_cluster_sizes if s >= 4),
            "tauPivot": 0.55,
            "tauLatch": 0.25,
        },
        "results": results_by_k,
    }


def run(args) -> int:
    t0 = time.perf_counter()
    print("[stage] starting ubuntu_irc benchmark", file=sys.stderr, flush=True)
    irc_bench = run_ubuntu_irc_benchmark(
        Path(args.irc_test_dir),
        Path(args.se2_model_pt),
        ks=tuple(args.ks),
        window_radius=args.irc_window_radius,
    )
    print(f"[stage] finished ubuntu_irc in {time.perf_counter() - t0:.2f}s", file=sys.stderr, flush=True)
    t1 = time.perf_counter()
    se_bench = run_se_sqa_benchmark(
        Path(args.se_corpus_dir),
        Path(args.se_pairs_npz),
        Path(args.se_evalq_jsonl),
        ks=tuple(args.ks),
    )
    print(f"[stage] finished stack_exchange_sqa in {time.perf_counter() - t1:.2f}s", file=sys.stderr, flush=True)
    elapsed = round(time.perf_counter() - t0, 3)

    receipt = {
        "kind": "weft-v2-ring-retrieval-bench-v1",
        "seed": args.seed,
        "cudaVisibleDevices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torchCudaInitialized": bool(torch.cuda.is_initialized()),
        "elapsedSec": elapsed,
        "inputs": {
            "se2ModelSha256": sha256_file(Path(args.se2_model_pt)),
            "seCorpusReceiptSha256": sha256_file(Path(args.se_corpus_dir) / "receipt.json"),
            "sePairsNpzSha256": sha256_file(Path(args.se_pairs_npz)),
            "seEvalqSha256": sha256_file(Path(args.se_evalq_jsonl)),
        },
        "benchmarks": {
            "ubuntu_irc": irc_bench,
            "stack_exchange_sqa": se_bench,
        },
    }
    write_json(Path(args.out_receipt), receipt)
    print(
        json.dumps(
            {
                "kind": receipt["kind"],
                "elapsedSec": elapsed,
                "ircQueries": irc_bench["multiTurnQueriesN3Plus"],
                "seQueries": se_bench["multiUnitQueriesN4Plus"],
                "outReceipt": args.out_receipt,
            }
        )
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--irc-test-dir",
        default="D:/weft-v2-corpora/raw/irc-disentanglement/data/test",
    )
    parser.add_argument("--se2-model-pt", default="models/weft-specialist-se/model.pt")
    parser.add_argument("--se-corpus-dir", default="results/weft-se-corpus-sqa")
    parser.add_argument("--se-pairs-npz", default="results/weft-se-scores-sqa/pairs.npz")
    parser.add_argument("--se-evalq-jsonl", default="results/weft-se-evalq-sqa/eval-questions.jsonl")
    parser.add_argument(
        "--out-receipt",
        default="results/weft-v2-ring-retrieval-bench/receipt.json",
    )
    parser.add_argument("--ks", type=int, nargs="+", default=[4, 6])
    parser.add_argument("--irc-window-radius", type=int, default=35)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    try:
        return run(args)
    except RingRetrievalBenchError as exc:
        print(json.dumps({"error": exc.code, "detail": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
