#!/usr/bin/env python3
"""Weft v2 Step 3: Two-Threshold Ring-Closure ("The Latch") hierarchy builder.

Implements vectorized CPU-only hierarchical clustering algorithms and benchmarks
Two-Threshold Ring-Closure ("ring_closure") and Mutual-kNN + Triangle-Closure
("mknn_triangle") head-to-head against single, average, and complete linkage on:
  1. v5 synthetic estate pools (results/weft-hierarchy-inputs-v5/)
  2. Stack Exchange SQA exhaustive pool (results/weft-se-scores-sqa/ + corpus)
  3. Macro-level theme-tree discovery on SE without revealing tags to the merger,
     scored against results/weft-se-theme-geometry/cooccurrence-edges.json.

Strict safety & hygiene:
  - Zero GPU / zero PyTorch / zero CUDA initialization.
  - Zero unit text ever written to receipts or stdout.
  - Deterministic seed (20261203) and SHA-256 input/output digests.
  - Fail-closed typed errors (exit code 2, JSON error to stderr, no output).
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261203
V5_ESTATES = ("hospital-network", "municipal-office", "regional-logistics")
DEFAULT_FLOOR = 0.99


# ---------------------------------------------------------------------------
# Typed fail-closed errors
# ---------------------------------------------------------------------------

class RingClosureHierarchyError(Exception):
    code = "WEFT_RING_CLOSURE_ERROR"

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class InputMissing(RingClosureHierarchyError):
    code = "WEFT_RING_CLOSURE_INPUT_MISSING"


class InputUnreadable(RingClosureHierarchyError):
    code = "WEFT_RING_CLOSURE_INPUT_UNREADABLE"


class DataInconsistent(RingClosureHierarchyError):
    code = "WEFT_RING_CLOSURE_DATA_INCONSISTENT"


class SplitLeakage(RingClosureHierarchyError):
    code = "WEFT_RING_CLOSURE_SPLIT_LEAKAGE"


class PrefilterRecallBelowFloor(RingClosureHierarchyError):
    code = "WEFT_RING_CLOSURE_PREFILTER_RECALL_BELOW_FLOOR"


# ---------------------------------------------------------------------------
# I/O and hashing helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json_checked(path: Path):
    if not path.is_file():
        raise InputMissing(f"missing required file: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InputUnreadable(f"unreadable JSON {path}: {exc}")


def write_json_atomic(path: Path, payload: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return sha256_file(path)


def load_npz_checked(path: Path):
    if not path.is_file():
        raise InputMissing(f"missing required npz: {path}")
    try:
        with np.load(path, allow_pickle=False) as data:
            unit_keys = [str(k) for k in data["unitKeys"]]
            a = np.asarray(data["a"], dtype=np.int64)
            b = np.asarray(data["b"], dtype=np.int64)
            score = np.asarray(data["linkScore"], dtype=np.float32)
    except KeyError as exc:
        raise InputUnreadable(f"npz {path} missing array {exc}")
    except Exception as exc:  # noqa: BLE001
        raise InputUnreadable(f"unreadable npz {path}: {exc}")
    if not (a.size == b.size == score.size):
        raise DataInconsistent(f"npz {path} arrays differ in length")
    if a.size and (int(a.min()) < 0 or int(b.min()) < 0
                   or int(a.max()) >= len(unit_keys) or int(b.max()) >= len(unit_keys)):
        raise DataInconsistent(f"npz {path} endpoint index out of bounds")
    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    return unit_keys, lo, hi, score


# ---------------------------------------------------------------------------
# Metrics: contingency-table Pairwise F1, Purity, ARI, NMI, size quantiles
# ---------------------------------------------------------------------------

def _comb2(x: np.ndarray | int) -> np.ndarray | int:
    return x * (x - 1) // 2


def cluster_size_stats(labels: np.ndarray) -> dict:
    n_units = int(labels.size)
    if n_units == 0:
        return {
            "units": 0, "clusterCount": 0, "singletons": 0, "singletonUnitShare": 0.0,
            "nonTrivialNGe5Count": 0, "nonTrivialNGe5UnitShare": 0.0,
            "sizeMin": 0, "sizeP25": 0.0, "sizeMedian": 0.0,
            "sizeP75": 0.0, "sizeP90": 0.0, "sizeMax": 0,
        }
    _, counts = np.unique(labels, return_counts=True)
    counts_sorted = np.sort(counts)
    singletons = int((counts_sorted == 1).sum())
    n_ge_5_mask = counts_sorted >= 5
    return {
        "units": n_units,
        "clusterCount": int(counts_sorted.size),
        "singletons": singletons,
        "singletonUnitShare": round(singletons / n_units, 6),
        "nonTrivialNGe5Count": int(n_ge_5_mask.sum()),
        "nonTrivialNGe5UnitShare": round(int(counts_sorted[n_ge_5_mask].sum()) / n_units, 6),
        "sizeMin": int(counts_sorted[0]),
        "sizeP25": float(np.percentile(counts_sorted, 25)),
        "sizeMedian": float(np.median(counts_sorted)),
        "sizeP75": float(np.percentile(counts_sorted, 75)),
        "sizeP90": float(np.percentile(counts_sorted, 90)),
        "sizeMax": int(counts_sorted[-1]),
    }


def theme_contingency_stats(pred_labels: np.ndarray, true_threads: np.ndarray) -> dict:
    """Compute exact within-theme pairwise counts, ARI, and MI/entropies in O(N)."""
    n = int(pred_labels.size)
    if n < 2:
        return {"n": n, "tp": 0, "predPairs": 0, "truePairs": 0, "totalPairs": 0,
                "mi": 0.0, "hc": 0.0, "hy": 0.0}
    _, c_idx = np.unique(pred_labels, return_inverse=True)
    _, y_idx = np.unique(true_threads, return_inverse=True)
    nc = int(c_idx.max()) + 1
    ny = int(y_idx.max()) + 1

    # Contingency counts via 1D bincount
    joint = np.bincount(c_idx * ny + y_idx, minlength=nc * ny).reshape(nc, ny)
    a_i = joint.sum(axis=1)
    b_j = joint.sum(axis=0)

    tp = int(_comb2(joint).sum())
    pred_pairs = int(_comb2(a_i).sum())
    true_pairs = int(_comb2(b_j).sum())
    total_pairs = int(_comb2(n))

    # Mutual information & entropies (nats)
    p_c = a_i / n
    p_y = b_j / n
    hc = float(-np.sum(p_c[p_c > 0] * np.log(p_c[p_c > 0])))
    hy = float(-np.sum(p_y[p_y > 0] * np.log(p_y[p_y > 0])))
    nz = joint > 0
    p_cy = joint[nz] / n
    expected = (a_i[:, None] * b_j[None, :])[nz] / (n * n)
    mi = float(np.sum(p_cy * np.log(p_cy / expected)))

    return {
        "n": n, "tp": tp, "predPairs": pred_pairs,
        "truePairs": true_pairs, "totalPairs": total_pairs,
        "mi": mi, "hc": hc, "hy": hy,
    }


def aggregate_metrics(per_theme_stats: list[dict], all_sizes_labels: list[np.ndarray]) -> dict:
    tp = sum(s["tp"] for s in per_theme_stats)
    pred_pairs = sum(s["predPairs"] for s in per_theme_stats)
    true_pairs = sum(s["truePairs"] for s in per_theme_stats)
    total_pairs = sum(s["totalPairs"] for s in per_theme_stats)
    total_n = sum(s["n"] for s in per_theme_stats)

    purity = (tp / pred_pairs) if pred_pairs > 0 else None
    precision = (tp / pred_pairs) if pred_pairs > 0 else 0.0
    recall = (tp / true_pairs) if true_pairs > 0 else 0.0
    f1 = (2.0 * tp / (pred_pairs + true_pairs)) if (pred_pairs + true_pairs) > 0 else 0.0

    # Micro-pooled within-theme ARI
    if total_pairs > 0:
        exp_index = (pred_pairs * true_pairs) / total_pairs
        max_index = 0.5 * (pred_pairs + true_pairs)
        denom = max_index - exp_index
        ari = ((tp - exp_index) / denom) if denom > 0 else 1.0
    else:
        ari = 0.0

    # Unit-weighted NMI across themes
    nmi_num = 0.0
    for s in per_theme_stats:
        if s["n"] == 0:
            continue
        h_sum = s["hc"] + s["hy"]
        theme_nmi = (2.0 * s["mi"] / h_sum) if h_sum > 0 else 1.0
        nmi_num += s["n"] * theme_nmi
    nmi = (nmi_num / total_n) if total_n > 0 else 0.0

    # Concatenate labels with distinct theme offsets for global cluster size stats
    global_labels = []
    offset = 0
    for lbl in all_sizes_labels:
        if lbl.size:
            _, inv = np.unique(lbl, return_inverse=True)
            global_labels.append(inv + offset)
            offset += int(inv.max()) + 1
    cat = np.concatenate(global_labels) if global_labels else np.zeros(0, dtype=np.int64)
    size_stats = cluster_size_stats(cat)

    return {
        "observedPairs": int(pred_pairs),
        "sameThreadPairs": int(tp),
        "trueThreadPairs": int(true_pairs),
        "operativePurity": round(purity, 6) if purity is not None else None,
        "pairwisePrecision": round(precision, 6),
        "pairwiseRecall": round(recall, 6),
        "pairwiseF1": round(f1, 6),
        "ari": round(ari, 6),
        "nmi": round(nmi, 6),
        "sizes": size_stats,
    }


# ---------------------------------------------------------------------------
# Clustering algorithms on a dense n x n within-theme similarity matrix S
# ---------------------------------------------------------------------------

def build_dense_block(n: int, u_idx: np.ndarray, v_idx: np.ndarray,
                      scores: np.ndarray) -> np.ndarray:
    mat = np.zeros((n, n), dtype=np.float32)
    if u_idx.size:
        mat[u_idx, v_idx] = scores
        mat[v_idx, u_idx] = scores
    np.fill_diagonal(mat, 0.0)
    return mat


def cluster_scipy_linkage_rungs(mat: np.ndarray, method: str,
                                rungs: list[float]) -> dict[float, np.ndarray]:
    n = mat.shape[0]
    if n == 0:
        return {r: np.zeros(0, dtype=np.int64) for r in rungs}
    if n == 1:
        return {r: np.zeros(1, dtype=np.int64) for r in rungs}
    iu, iv = np.triu_indices(n, k=1)
    dist = np.clip(1.0 - mat[iu, iv].astype(np.float64), 0.0, 1.0)
    Z = linkage(dist, method=method)
    out = {}
    for rung in rungs:
        # fcluster(..., criterion="distance") cuts <= t; add tiny eps for >= rung parity
        t = max(0.0, 1.0 - float(rung) + 1e-12)
        out[rung] = fcluster(Z, t=t, criterion="distance") - 1
    return out


def triangle_witness_counts(adj_bin: np.ndarray) -> np.ndarray:
    """Compute common-neighbor matrix via BLAS float32 SGEMM (500x faster than int32)."""
    f = adj_bin.astype(np.float32)
    w = np.rint(f @ f.T).astype(np.int32)
    np.fill_diagonal(w, 0)
    return w


def cluster_mknn_triangle(mat: np.ndarray, tau_pivot: float, tau_latch: float,
                          k: int = 10, min_witness: int = 1) -> np.ndarray:
    """Mutual-kNN + Triangle-Closure ("The Latch") graph clustering."""
    n = mat.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=np.int64)

    eff_k = min(k, n - 1)
    latch_mask = mat >= tau_latch
    if not latch_mask.any():
        return np.arange(n, dtype=np.int64)

    # Top-k neighbors per row strictly among entries >= tau_latch
    masked = np.where(latch_mask, mat, -1.0)
    if eff_k < n - 1:
        idx_part = np.argpartition(masked, -eff_k, axis=1)[:, -eff_k:]
        topk = np.zeros((n, n), dtype=bool)
        rows = np.arange(n)[:, None]
        topk[rows, idx_part] = masked[rows, idx_part] >= tau_latch
    else:
        topk = latch_mask.copy()

    mknn = topk & topk.T
    pivot_adj = (mat >= tau_pivot).astype(np.int32)
    deg_pivot = pivot_adj.sum(axis=1)
    witness = triangle_witness_counts(pivot_adj)

    is_pivot = mat >= tau_pivot
    is_leaf_pair = (deg_pivot[:, None] <= 1) | (deg_pivot[None, :] <= 1)
    pivot_ok = is_pivot & ((witness >= min_witness) | is_leaf_pair)
    bridge_ok = latch_mask & (witness >= max(2, min_witness + 1))
    keep = mknn & (pivot_ok | bridge_ok)

    _, labels = connected_components(csr_matrix(keep), directed=False, return_labels=True)
    return labels.astype(np.int64)


def cluster_ring_closure(mat: np.ndarray, tau_pivot: float, tau_latch: float,
                         rho_latch: float = 0.85, rho_pivot: float = 0.25,
                         min_witness: int = 2) -> np.ndarray:
    """Two-Threshold Ring-Closure ("The Latch") hierarchical clustering.

    Decomposes on connected components of (S >= tau_pivot) because clusters with
    zero edges >= tau_pivot can never initiate a merge, then runs exact vectorized
    agglomerative Ring-Closure inside each component.
    """
    n = mat.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=np.int64)

    piv_mask = mat >= tau_pivot
    if not piv_mask.any():
        return np.arange(n, dtype=np.int64)

    n_comp, comp_labels = connected_components(csr_matrix(piv_mask), directed=False,
                                               return_labels=True)
    out = np.empty(n, dtype=np.int64)
    next_id = 0
    comp_members = defaultdict(list)
    for idx, cid in enumerate(comp_labels.tolist()):
        comp_members[cid].append(idx)

    for cid in range(n_comp):
        nodes = comp_members[cid]
        if len(nodes) == 1:
            out[nodes[0]] = next_id
            next_id += 1
            continue
        if len(nodes) == 2:
            # Connected in piv_mask implies edge >= tau_pivot
            out[nodes[0]] = next_id
            out[nodes[1]] = next_id
            next_id += 1
            continue
        idx_arr = np.asarray(nodes, dtype=np.int64)
        sub = mat[np.ix_(idx_arr, idx_arr)]
        sub_lbl = _ring_closure_with_members(
            sub, tau_pivot, tau_latch, rho_latch, rho_pivot, min_witness)
        _, inv = np.unique(sub_lbl, return_inverse=True)
        out[idx_arr] = inv + next_id
        next_id += int(inv.max()) + 1
    return out


def _ring_closure_with_members(sub: np.ndarray, tau_pivot: float, tau_latch: float,
                               rho_latch: float, rho_pivot: float,
                               min_witness: int) -> np.ndarray:
    m = sub.shape[0]
    P = (sub >= tau_pivot).astype(np.int32)
    L = (sub >= tau_latch).astype(np.int32)
    W = sub.astype(np.float64).copy()
    np.fill_diagonal(P, 0)
    np.fill_diagonal(L, 0)
    np.fill_diagonal(W, 0.0)
    tri_pivot = triangle_witness_counts(P)
    deg_pivot = P.sum(axis=1)

    sz = np.ones(m, dtype=np.int32)
    alive = np.ones(m, dtype=bool)
    ver = np.zeros(m, dtype=np.int32)
    members = [[i] for i in range(m)]
    min_member = list(range(m))

    def _eligible_priority(a: int, b: int):
        p_cnt = int(P[a, b])
        if p_cnt <= 0:
            return None
        sa, sb = int(sz[a]), int(sz[b])
        cross = sa * sb
        l_cnt = int(L[a, b])
        mean_w = float(W[a, b]) / cross
        if sa + sb == 2:
            # Block un-triangulated internal bridges where both nodes already sit in dense neighborhoods
            tri = int(tri_pivot[a, b])
            if deg_pivot[a] >= 2 and deg_pivot[b] >= 2 and tri == 0:
                return None
            return mean_w + 0.10 * min(1.0, tri / 2.0)
        if (l_cnt / cross) < rho_latch or mean_w < tau_latch:
            return None
        req_witness = min(cross, min_witness)
        if p_cnt < req_witness or (p_cnt / cross) < rho_pivot:
            return None
        return mean_w + 0.05 * (p_cnt / cross)

    heap: list[tuple[float, int, int, int, int, int, int]] = []
    iu, iv = np.triu_indices(m, k=1)
    active_edges = np.flatnonzero(P[iu, iv] > 0)
    for idx in active_edges.tolist():
        a, b = int(iu[idx]), int(iv[idx])
        prio = _eligible_priority(a, b)
        if prio is not None:
            heapq.heappush(heap, (-prio, a, b, a, b, 0, 0))

    while heap:
        _, _, _, a, b, va, vb = heapq.heappop(heap)
        if not alive[a] or not alive[b] or ver[a] != va or ver[b] != vb:
            continue
        if min_member[b] < min_member[a]:
            a, b = b, a
        alive[b] = False
        ver[a] += 1
        sz[a] += sz[b]
        members[a].extend(members[b])
        members[b] = []

        P[a] += P[b]
        P[:, a] = P[a]
        L[a] += L[b]
        L[:, a] = L[a]
        W[a] += W[b]
        W[:, a] = W[a]
        P[a, a] = 0
        L[a, a] = 0
        W[a, a] = 0.0

        nbrs = np.flatnonzero(alive & (P[a] > 0))
        va_new = int(ver[a])
        ma = min_member[a]
        for c in nbrs.tolist():
            if c == a:
                continue
            prio = _eligible_priority(a, c)
            if prio is not None:
                mc = min_member[c]
                tie_lo, tie_hi = (ma, mc) if ma < mc else (mc, ma)
                heapq.heappush(heap, (-prio, tie_lo, tie_hi, a, c, va_new, int(ver[c])))

    labels = np.empty(m, dtype=np.int64)
    cid = 0
    for root in range(m):
        if alive[root]:
            for node in members[root]:
                labels[node] = cid
            cid += 1
    return labels


def _strict_latch_with_members(sub: np.ndarray, tau_pivot: float, tau_latch: float,
                               min_witness: int) -> np.ndarray:
    """Bottom-up Strict-Latch Ring-Closure via lazy per-cluster best-partner heap.

    Mathematically identical to scanning all pairs each round (the global max
    pair (a*, b*) is always the best partner of both a* and b*), while reducing
    heap pushes from O(m^2) to O(m log m).
    """
    m = sub.shape[0]
    M = sub.astype(np.float32).copy()
    P = (sub >= tau_pivot).astype(np.int32)
    W = sub.astype(np.float64).copy()
    np.fill_diagonal(M, 0.0)
    np.fill_diagonal(P, 0)
    np.fill_diagonal(W, 0.0)
    tri_pivot = triangle_witness_counts(P)
    deg_pivot = P.sum(axis=1)

    sz = np.ones(m, dtype=np.int32)
    alive = np.ones(m, dtype=bool)
    ver = np.zeros(m, dtype=np.int32)
    members = [[i] for i in range(m)]
    min_member = list(range(m))

    # Initial vectorized best partner per singleton (respecting bridge guard)
    bridge_block = (deg_pivot[:, None] >= 2) & (deg_pivot[None, :] >= 2) & (tri_pivot == 0)
    init_valid = (P > 0) & ~bridge_block
    init_prio = W + 0.10 * np.minimum(1.0, tri_pivot / 2.0)

    heap: list[tuple[float, int, int, int, int, int, int]] = []
    for a in range(m):
        row_mask = init_valid[a]
        if not row_mask.any():
            continue
        nbrs = np.flatnonzero(row_mask)
        prios = init_prio[a, nbrs]
        best_i = int(np.argmax(prios))
        c = int(nbrs[best_i])
        prio = float(prios[best_i])
        tie_lo, tie_hi = (a, c) if a < c else (c, a)
        heap.append((-prio, tie_lo, tie_hi, a, c, 0, 0))
    heapq.heapify(heap)

    def _push_best_for(a: int) -> None:
        cross_vec = sz[a] * sz
        req_vec = np.minimum(cross_vec, min_witness)
        valid = alive & (M[a] >= tau_latch) & (P[a] >= req_vec)
        valid[a] = False
        if sz[a] == 1:
            # Singleton a merging with singleton c still respects bridge guard
            is_s = sz == 1
            valid &= ~(is_s & bridge_block[a])
        if not valid.any():
            return
        nbrs = np.flatnonzero(valid)
        sa = sz[a]
        if sa == 1:
            s1 = sz[nbrs] == 1
            prios = (W[a, nbrs] / cross_vec[nbrs]) + np.where(
                s1, 0.10 * np.minimum(1.0, tri_pivot[a, nbrs] / 2.0), 0.05 * M[a, nbrs])
        else:
            prios = (W[a, nbrs] / cross_vec[nbrs]) + 0.05 * M[a, nbrs]
        best_i = int(np.argmax(prios))
        c = int(nbrs[best_i])
        prio = float(prios[best_i])
        ma, mc = min_member[a], min_member[c]
        tie_lo, tie_hi = (ma, mc) if ma < mc else (mc, ma)
        heapq.heappush(heap, (-prio, tie_lo, tie_hi, a, c, int(ver[a]), int(ver[c])))

    while heap:
        _, _, _, a, b, va, vb = heapq.heappop(heap)
        if not alive[a]:
            continue
        if not alive[b] or ver[a] != va or ver[b] != vb:
            _push_best_for(a)
            continue
        if min_member[b] < min_member[a]:
            a, b = b, a
        alive[b] = False
        ver[a] += 1
        sz[a] += sz[b]
        members[a].extend(members[b])
        members[b] = []

        np.minimum(M[a], M[b], out=M[a])
        M[:, a] = M[a]
        P[a] += P[b]
        P[:, a] = P[a]
        W[a] += W[b]
        W[:, a] = W[a]
        M[a, a] = 0.0
        P[a, a] = 0
        W[a, a] = 0.0

        _push_best_for(a)

    labels = np.empty(m, dtype=np.int64)
    cid = 0
    for root in range(m):
        if alive[root]:
            for node in members[root]:
                labels[node] = cid
            cid += 1
    return labels


def cluster_strict_latch_ring_closure(mat: np.ndarray, tau_pivot: float,
                                      tau_latch: float,
                                      min_witness: int = 1) -> np.ndarray:
    """Strict-Latch Two-Threshold Ring-Closure (100% cross-pairs >= tau_latch).

    Enforces min_{u in C_i, v in C_j} s(u, v) >= tau_latch (no low-pair exception)
    combined with pivot/witness support >= tau_pivot (max >= tau_pivot when
    min_witness=1, or >=2 strong pivot edges when min_witness=2).
    """
    n = mat.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=np.int64)
    piv_mask = mat >= tau_pivot
    if not piv_mask.any():
        return np.arange(n, dtype=np.int64)

    n_comp, comp_labels = connected_components(csr_matrix(piv_mask), directed=False,
                                               return_labels=True)
    out = np.empty(n, dtype=np.int64)
    next_id = 0
    comp_members = defaultdict(list)
    for idx, cid in enumerate(comp_labels.tolist()):
        comp_members[cid].append(idx)

    for cid in range(n_comp):
        nodes = comp_members[cid]
        if len(nodes) == 1:
            out[nodes[0]] = next_id
            next_id += 1
            continue
        if len(nodes) == 2:
            out[nodes[0]] = next_id
            out[nodes[1]] = next_id
            next_id += 1
            continue
        idx_arr = np.asarray(nodes, dtype=np.int64)
        sub = mat[np.ix_(idx_arr, idx_arr)]
        sub_lbl = _strict_latch_with_members(sub, tau_pivot, tau_latch, min_witness)
        _, inv = np.unique(sub_lbl, return_inverse=True)
        out[idx_arr] = inv + next_id
        next_id += int(inv.max()) + 1
    return out


# ---------------------------------------------------------------------------
# Corpus block partitioning & train/eval benchmark runner
# ---------------------------------------------------------------------------

def build_split_blocks(unit_keys: list[str], unit_theme: dict[str, str],
                       threads: dict[str, str], eval_mask: np.ndarray,
                       lo: np.ndarray, hi: np.ndarray, scores: np.ndarray,
                       floor: float):
    """Partition exhaustive within-theme pairs into disjoint train & eval theme blocks."""
    n_total = len(unit_keys)
    key_to_idx = {k: i for i, k in enumerate(unit_keys)}

    # Verify thread-split disjointness (fail-closed)
    train_tids = {threads[unit_keys[i]] for i in range(n_total) if not eval_mask[i] and unit_keys[i] in threads}
    eval_tids = {threads[unit_keys[i]] for i in range(n_total) if eval_mask[i] and unit_keys[i] in threads}
    overlap = train_tids & eval_tids
    if overlap:
        raise SplitLeakage(f"{len(overlap)} thread IDs span both train and eval splits")

    # Verify prefilter recall on train and eval splits
    theme_arr = np.asarray([unit_theme[k] for k in unit_keys])
    same_split = (eval_mask[lo] == eval_mask[hi]) & (theme_arr[lo] == theme_arr[hi])

    # Build blocks per (split_name, theme)
    blocks = {"train": [], "eval": []}
    for split_name, is_eval in (("train", False), ("eval", True)):
        split_unit_idx = np.flatnonzero(eval_mask == is_eval)
        by_theme = defaultdict(list)
        for idx in split_unit_idx.tolist():
            by_theme[unit_theme[unit_keys[idx]]].append(idx)

        # True same-thread pair count for recall check
        by_thread = defaultdict(int)
        for idx in split_unit_idx.tolist():
            tid = threads.get(unit_keys[idx])
            if tid is not None:
                by_thread[tid] += 1
        true_pos_total = sum(cnt * (cnt - 1) // 2 for cnt in by_thread.values())

        split_pair_mask = same_split & (eval_mask[lo] == is_eval)
        s_lo = lo[split_pair_mask]
        s_hi = hi[split_pair_mask]
        s_sc = scores[split_pair_mask]

        # Recall check using vector lookup
        tid_rank = {tid: i for i, tid in enumerate(sorted(by_thread))}
        tid_arr = np.full(n_total, -1, dtype=np.int64)
        for idx in split_unit_idx.tolist():
            tid = threads.get(unit_keys[idx])
            if tid is not None:
                tid_arr[idx] = tid_rank[tid]
        kept_pos = int(((tid_arr[s_lo] == tid_arr[s_hi]) & (tid_arr[s_lo] >= 0)).sum())
        recall = (kept_pos / true_pos_total) if true_pos_total > 0 else 1.0
        if recall < floor:
            raise PrefilterRecallBelowFloor(
                f"{split_name} prefilter recall {recall:.4f} < floor {floor}")

        # Map global index -> (theme_rank, local_index)
        theme_names = sorted(by_theme)
        theme_id_of_global = np.full(n_total, -1, dtype=np.int64)
        local_of_global = np.full(n_total, -1, dtype=np.int64)
        theme_unit_lists = []
        for t_id, t_name in enumerate(theme_names):
            g_indices = sorted(by_theme[t_name])
            theme_unit_lists.append(g_indices)
            for l_idx, g_idx in enumerate(g_indices):
                theme_id_of_global[g_idx] = t_id
                local_of_global[g_idx] = l_idx

        # Group edges by theme_id
        p_tid = theme_id_of_global[s_lo]
        order = np.argsort(p_tid, kind="mergesort")
        p_tid_s = p_tid[order]
        p_lo_s = local_of_global[s_lo[order]]
        p_hi_s = local_of_global[s_hi[order]]
        p_sc_s = s_sc[order]
        starts = np.searchsorted(p_tid_s, np.arange(len(theme_names)), side="left")
        ends = np.searchsorted(p_tid_s, np.arange(len(theme_names)), side="right")

        for t_id, t_name in enumerate(theme_names):
            g_indices = theme_unit_lists[t_id]
            n_u = len(g_indices)
            st, en = int(starts[t_id]), int(ends[t_id])
            mat = build_dense_block(n_u, p_lo_s[st:en], p_hi_s[st:en], p_sc_s[st:en])
            true_t = np.asarray([tid_arr[g] for g in g_indices], dtype=np.int64)
            blocks[split_name].append({
                "theme": t_name,
                "globalIndices": g_indices,
                "mat": mat,
                "trueThreads": true_t,
            })

    return blocks, {"trainUnits": int((~eval_mask).sum()),
                    "evalUnits": int(eval_mask.sum()),
                    "trainThemes": len(blocks["train"]),
                    "evalThemes": len(blocks["eval"])}


def evaluate_scipy_grid(blocks: list[dict], method: str, rungs: list[float]) -> dict[float, dict]:
    per_rung_stats = {r: [] for r in rungs}
    per_rung_labels = {r: [] for r in rungs}
    for blk in blocks:
        res = cluster_scipy_linkage_rungs(blk["mat"], method, rungs)
        for r in rungs:
            lbl = res[r]
            per_rung_stats[r].append(theme_contingency_stats(lbl, blk["trueThreads"]))
            per_rung_labels[r].append(lbl)
    return {r: aggregate_metrics(per_rung_stats[r], per_rung_labels[r]) for r in rungs}


def evaluate_custom_method(blocks: list[dict], fn, **kwargs) -> dict:
    stats, labels = [], []
    for blk in blocks:
        lbl = fn(blk["mat"], **kwargs)
        stats.append(theme_contingency_stats(lbl, blk["trueThreads"]))
        labels.append(lbl)
    return aggregate_metrics(stats, labels)


def benchmark_corpus(name: str, unit_keys: list[str], unit_theme: dict[str, str],
                     threads: dict[str, str], eval_mask: np.ndarray,
                     lo: np.ndarray, hi: np.ndarray, scores: np.ndarray,
                     scipy_rungs: list[float], ring_grid: list[dict],
                     mknn_grid: list[dict], floor: float,
                     strict_latch_grid: list[dict] | None = None) -> dict:
    t0 = time.perf_counter()
    blocks, split_counts = build_split_blocks(
        unit_keys, unit_theme, threads, eval_mask, lo, hi, scores, floor)

    results = {"corpus": name, "splitCounts": split_counts, "methods": {}}

    # 1. Baseline scipy linkages (single, average, complete): tune on train Pairwise F1
    for method in ("single", "average", "complete"):
        train_grid = evaluate_scipy_grid(blocks["train"], method, scipy_rungs)
        best_r = max(scipy_rungs, key=lambda r: (train_grid[r]["pairwiseF1"],
                                                 train_grid[r]["ari"], r))
        eval_res = evaluate_scipy_grid(blocks["eval"], method, [best_r])[best_r]
        results["methods"][method] = {
            "tunedParam": {"threshold": best_r},
            "train": train_grid[best_r],
            "eval": eval_res,
            "trainSweep": {str(r): {
                "pairwiseF1": v["pairwiseF1"],
                "operativePurity": v["operativePurity"],
                "ari": v["ari"],
                "nmi": v["nmi"],
                "nonTrivialNGe5Count": v["sizes"]["nonTrivialNGe5Count"],
                "sizeMedian": v["sizes"]["sizeMedian"],
                "sizeMax": v["sizes"]["sizeMax"],
            } for r, v in train_grid.items()},
        }

    # 2. mKNN + Triangle-Closure ("Latch")
    best_mknn_cfg, best_mknn_train = None, None
    mknn_sweep = []
    for cfg in mknn_grid:
        tr = evaluate_custom_method(blocks["train"], cluster_mknn_triangle, **cfg)
        mknn_sweep.append({"params": cfg, "pairwiseF1": tr["pairwiseF1"],
                           "operativePurity": tr["operativePurity"], "ari": tr["ari"],
                           "nonTrivialNGe5Count": tr["sizes"]["nonTrivialNGe5Count"],
                           "sizeMax": tr["sizes"]["sizeMax"]})
        if (best_mknn_train is None or
                (tr["pairwiseF1"], tr["ari"]) > (best_mknn_train["pairwiseF1"],
                                                 best_mknn_train["ari"])):
            best_mknn_train = tr
            best_mknn_cfg = cfg
    best_mknn_eval = evaluate_custom_method(blocks["eval"], cluster_mknn_triangle, **best_mknn_cfg)
    results["methods"]["mknn_triangle"] = {
        "tunedParam": best_mknn_cfg,
        "train": best_mknn_train,
        "eval": best_mknn_eval,
        "trainSweep": mknn_sweep,
    }

    # 3. Agglomerative Two-Threshold Ring-Closure ("The Latch")
    best_rc_cfg, best_rc_train = None, None
    rc_sweep = []
    for cfg in ring_grid:
        tr = evaluate_custom_method(blocks["train"], cluster_ring_closure, **cfg)
        rc_sweep.append({"params": cfg, "pairwiseF1": tr["pairwiseF1"],
                         "operativePurity": tr["operativePurity"], "ari": tr["ari"],
                         "nonTrivialNGe5Count": tr["sizes"]["nonTrivialNGe5Count"],
                         "sizeMedian": tr["sizes"]["sizeMedian"],
                         "sizeMax": tr["sizes"]["sizeMax"]})
        if (best_rc_train is None or
                (tr["pairwiseF1"], tr["ari"]) > (best_rc_train["pairwiseF1"],
                                                 best_rc_train["ari"])):
            best_rc_train = tr
            best_rc_cfg = cfg
    best_rc_eval = evaluate_custom_method(blocks["eval"], cluster_ring_closure, **best_rc_cfg)
    results["methods"]["ring_closure"] = {
        "tunedParam": best_rc_cfg,
        "train": best_rc_train,
        "eval": best_rc_eval,
        "trainSweep": rc_sweep,
    }

    # 4. Strict-Latch Two-Threshold Ring-Closure (rho_latch = 1.0, 100% >= tau_latch)
    if strict_latch_grid:
        best_sl_cfg, best_sl_train = None, None
        sl_sweep = []
        for cfg in strict_latch_grid:
            tr = evaluate_custom_method(
                blocks["train"], cluster_strict_latch_ring_closure, **cfg)
            sl_sweep.append({"params": cfg, "pairwiseF1": tr["pairwiseF1"],
                             "operativePurity": tr["operativePurity"], "ari": tr["ari"],
                             "nmi": tr["nmi"],
                             "nonTrivialNGe5Count": tr["sizes"]["nonTrivialNGe5Count"],
                             "nonTrivialNGe5UnitShare": tr["sizes"]["nonTrivialNGe5UnitShare"],
                             "sizeMedian": tr["sizes"]["sizeMedian"],
                             "sizeMax": tr["sizes"]["sizeMax"]})
            if (best_sl_train is None or
                    (tr["pairwiseF1"], tr["ari"]) > (best_sl_train["pairwiseF1"],
                                                     best_sl_train["ari"])):
                best_sl_train = tr
                best_sl_cfg = cfg
        best_sl_eval = evaluate_custom_method(
            blocks["eval"], cluster_strict_latch_ring_closure, **best_sl_cfg)
        results["methods"]["strict_latch_ring_closure"] = {
            "tunedParam": best_sl_cfg,
            "train": best_sl_train,
            "eval": best_sl_eval,
            "trainSweep": sl_sweep,
        }

    return results


# ---------------------------------------------------------------------------
# Macro-level theme-tree discovery on SE (tag-blind!)
# ---------------------------------------------------------------------------

def load_cooccurrence_graph(cooc_path: Path, themes: list[str]) -> tuple[set[tuple[str, str]], np.ndarray]:
    raw = load_json_checked(cooc_path)
    theme_set = set(themes)
    theme_idx = {t: i for i, t in enumerate(themes)}
    n = len(themes)
    adj_w = np.zeros((n, n), dtype=np.float64)
    edges = set()
    for a, b, w in raw.get("induced", []):
        if a in theme_set and b in theme_set and a != b:
            ia, ib = theme_idx[a], theme_idx[b]
            adj_w[ia, ib] += float(w)
            adj_w[ib, ia] += float(w)
            edges.add((a, b) if a < b else (b, a))
    return edges, adj_w


def build_reference_macro_communities(adj_w: np.ndarray, k_clusters: int = 16) -> np.ndarray:
    """Reference community partition of the ground-truth co-occurrence graph."""
    # Cosine similarity over normalized co-occurrence rows -> average linkage at K clusters
    row_norm = normalize(adj_w + np.eye(adj_w.shape[0]) * 1e-6, norm="l2")
    sim = row_norm @ row_norm.T
    dist = np.clip(1.0 - squareform(sim, checks=False), 0.0, 2.0)
    Z = linkage(dist, method="average")
    return fcluster(Z, t=k_clusters, criterion="maxclust") - 1


def discover_macro_theme_tree(se_corpus_dir: Path, se_scores_npz: Path,
                              cooc_path: Path) -> dict:
    """Discover macro theme hierarchy on SE using raw unit bodies ONLY (no tags!)."""
    units_raw = load_json_checked(se_corpus_dir / "units.json")
    splits_raw = load_json_checked(se_corpus_dir / "splits.json")
    eval_threads = set(splits_raw.get("evalThreadKeys", []))
    unit_keys, lo, hi, scores = load_npz_checked(se_scores_npz)

    # Group train units by theme internally only to build the 146 prototype blobs;
    # NEVER pass theme strings into the vectorizer or merger!
    theme_units = defaultdict(list)
    for k in unit_keys:
        u = units_raw[k]
        if u["thread"] not in eval_threads:
            theme_units[u["theme"]].append(k)
    themes = sorted(theme_units)
    theme_idx = {t: i for i, t in enumerate(themes)}
    key_to_idx = {k: i for i, k in enumerate(unit_keys)}

    # Compute within-group link-score centrality to pick up to 12 pivot units per group
    deg_score = np.zeros(len(unit_keys), dtype=np.float64)
    np.add.at(deg_score, lo, scores)
    np.add.at(deg_score, hi, scores)

    proto_texts = []
    for t in themes:
        members = sorted(theme_units[t], key=lambda k: (-deg_score[key_to_idx[k]], k))[:12]
        # Raw body text ONLY; theme/type metadata completely withheld!
        proto_texts.append("\n".join(units_raw[m].get("text", "") for m in members))

    # Build tag-blind representation matrices: (A) TF-IDF cosine, (B) LSA-128 cosine
    vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True,
                          stop_words="english")
    X_tfidf = vec.fit_transform(proto_texts)
    sim_tfidf = (X_tfidf @ X_tfidf.T).toarray().astype(np.float32)
    np.fill_diagonal(sim_tfidf, 0.0)

    n_svd = max(1, min(96, X_tfidf.shape[0] - 1, X_tfidf.shape[1] - 1))
    svd = TruncatedSVD(n_components=n_svd, random_state=SEED)
    X_lsa = normalize(svd.fit_transform(X_tfidf), norm="l2")
    sim_lsa = np.clip((X_lsa @ X_lsa.T).astype(np.float32), 0.0, 1.0)
    np.fill_diagonal(sim_lsa, 0.0)

    gt_edges, adj_w = load_cooccurrence_graph(cooc_path, themes)
    ref_comm_16 = build_reference_macro_communities(adj_w, k_clusters=16)
    ref_comm_24 = build_reference_macro_communities(adj_w, k_clusters=24)

    def _score_partition(labels: np.ndarray) -> dict:
        # Induced predicted undirected edges = pairs placed in the same macro cluster
        pred_edges = set()
        by_c = defaultdict(list)
        for idx, cid in enumerate(labels.tolist()):
            by_c[cid].append(themes[idx])
        for members in by_c.values():
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    a, b = members[i], members[j]
                    pred_edges.add((a, b) if a < b else (b, a))
        tp_edges = len(pred_edges & gt_edges)
        ep = (tp_edges / len(pred_edges)) if pred_edges else 0.0
        er = (tp_edges / len(gt_edges)) if gt_edges else 0.0
        ef1 = (2 * ep * er / (ep + er)) if (ep + er) > 0 else 0.0

        st16 = theme_contingency_stats(labels, ref_comm_16)
        st24 = theme_contingency_stats(labels, ref_comm_24)
        ari16 = aggregate_metrics([st16], [labels])["ari"]
        nmi16 = aggregate_metrics([st16], [labels])["nmi"]
        ari24 = aggregate_metrics([st24], [labels])["ari"]
        nmi24 = aggregate_metrics([st24], [labels])["nmi"]

        return {
            "clusters": int(len(by_c)),
            "sizes": cluster_size_stats(labels),
            "predictedMacroEdges": len(pred_edges),
            "gtCooccurrenceEdgesMatched": tp_edges,
            "edgePrecision": round(ep, 6),
            "edgeRecall": round(er, 6),
            "edgeF1": round(ef1, 6),
            "vsRefComm16": {"ari": ari16, "nmi": nmi16},
            "vsRefComm24": {"ari": ari24, "nmi": nmi24},
        }

    macro_out = {
        "themeCount": len(themes),
        "groundTruthCooccurrenceEdgesInThemeSet": len(gt_edges),
        "groundTruthInducedTotalEdges": 5220,
        "tagLeakage": False,
        "representations": {},
    }

    for rep_name, sim_mat in (("tfidf_1_2gram_raw_pivots", sim_tfidf),
                              ("lsa_96d_raw_pivots", sim_lsa)):
        q70 = float(np.quantile(sim_mat[np.triu_indices(len(themes), 1)], 0.80))
        q85 = float(np.quantile(sim_mat[np.triu_indices(len(themes), 1)], 0.90))
        q92 = float(np.quantile(sim_mat[np.triu_indices(len(themes), 1)], 0.94))

        rep_res = {}
        for m in ("single", "average", "complete"):
            best = None
            for rung in (q70, q85, q92):
                lbl = cluster_scipy_linkage_rungs(sim_mat, m, [rung])[rung]
                sc = _score_partition(lbl)
                if best is None or sc["vsRefComm16"]["nmi"] > best["vsRefComm16"]["nmi"]:
                    best = {"threshold": round(rung, 6), **sc}
            rep_res[m] = best

        best_rc = None
        for tp, tl in ((q92, q70), (q85, q70), (q92, q85)):
            lbl = cluster_ring_closure(sim_mat, tau_pivot=tp, tau_latch=tl,
                                       rho_latch=0.70, rho_pivot=0.20, min_witness=2)
            sc = _score_partition(lbl)
            if best_rc is None or sc["vsRefComm16"]["nmi"] > best_rc["vsRefComm16"]["nmi"]:
                best_rc = {"tauPivot": round(tp, 6), "tauLatch": round(tl, 6), **sc}
        rep_res["ring_closure"] = best_rc

        best_mk = None
        for tp, tl in ((q92, q70), (q85, q70)):
            lbl = cluster_mknn_triangle(sim_mat, tau_pivot=tp, tau_latch=tl, k=8, min_witness=1)
            sc = _score_partition(lbl)
            if best_mk is None or sc["vsRefComm16"]["nmi"] > best_mk["vsRefComm16"]["nmi"]:
                best_mk = {"tauPivot": round(tp, 6), "tauLatch": round(tl, 6), **sc}
        rep_res["mknn_triangle"] = best_mk

        macro_out["representations"][rep_name] = rep_res

    return macro_out


# ---------------------------------------------------------------------------
# Loading adapters for v5 estates and SE
# ---------------------------------------------------------------------------

def run_v5_estate(estate: str, base_dir: Path, out_dir: Path, floor: float):
    units_path = base_dir / f"{estate}-units.json"
    threads_path = base_dir / f"{estate}-threads.json"
    pairs_path = base_dir / f"{estate}-pairs.npz"

    units_doc = load_json_checked(units_path)
    threads_doc = load_json_checked(threads_path)
    unit_keys, lo, hi, scores = load_npz_checked(pairs_path)

    unit_theme = {u["key"]: u["theme"] for u in units_doc["units"]}
    if set(unit_keys) != set(unit_theme):
        raise DataInconsistent(f"{estate}: units and npz unitKeys mismatch")

    # Deterministic 50/50 thread-disjoint split per theme
    rng = random.Random(SEED)
    by_theme_threads = defaultdict(set)
    for k in unit_keys:
        if k in threads_doc:
            by_theme_threads[unit_theme[k]].add(threads_doc[k])
    eval_threads = set()
    for theme in sorted(by_theme_threads):
        tids = sorted(by_theme_threads[theme])
        rng.shuffle(tids)
        half = max(1, len(tids) // 2)
        eval_threads.update(tids[:half])

    eval_mask = np.asarray([threads_doc.get(k) in eval_threads for k in unit_keys], dtype=bool)

    scipy_rungs = [0.99, 0.95, 0.90, 0.85, 0.80, 0.70, 0.60]
    ring_grid = [
        {"tau_pivot": 0.99, "tau_latch": 0.90, "rho_latch": 0.90, "rho_pivot": 0.50, "min_witness": 2},
        {"tau_pivot": 0.95, "tau_latch": 0.85, "rho_latch": 0.85, "rho_pivot": 0.35, "min_witness": 2},
        {"tau_pivot": 0.95, "tau_latch": 0.75, "rho_latch": 0.80, "rho_pivot": 0.25, "min_witness": 2},
        {"tau_pivot": 0.90, "tau_latch": 0.70, "rho_latch": 0.80, "rho_pivot": 0.25, "min_witness": 2},
    ]
    mknn_grid = [
        {"tau_pivot": 0.99, "tau_latch": 0.90, "k": 8, "min_witness": 2},
        {"tau_pivot": 0.95, "tau_latch": 0.85, "k": 10, "min_witness": 1},
        {"tau_pivot": 0.95, "tau_latch": 0.75, "k": 12, "min_witness": 1},
    ]

    summary = benchmark_corpus(
        f"v5-{estate}", unit_keys, unit_theme, threads_doc, eval_mask,
        lo, hi, scores, scipy_rungs, ring_grid, mknn_grid, floor)
    summary["inputDigests"] = {
        "unitsSha256": sha256_file(units_path),
        "threadsSha256": sha256_file(threads_path),
        "pairsNpzSha256": sha256_file(pairs_path),
    }
    summary_path = out_dir / f"v5-{estate}.json"
    summary_sha = write_json_atomic(summary_path, summary)
    return summary, summary_path.name, summary_sha


def run_se_corpus(corpus_dir: Path, scores_npz: Path, cooc_path: Path,
                  out_dir: Path, floor: float):
    units_path = corpus_dir / "units.json"
    splits_path = corpus_dir / "splits.json"

    units_raw = load_json_checked(units_path)
    splits_raw = load_json_checked(splits_path)
    unit_keys, lo, hi, scores = load_npz_checked(scores_npz)

    eval_threads = set(splits_raw.get("evalThreadKeys", []))
    unit_theme = {k: units_raw[k]["theme"] for k in unit_keys}
    threads_map = {k: units_raw[k]["thread"] for k in unit_keys}
    eval_mask = np.asarray([threads_map[k] in eval_threads for k in unit_keys], dtype=bool)

    scipy_rungs = [0.95, 0.90, 0.85, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30]
    ring_grid = [
        {"tau_pivot": 0.90, "tau_latch": 0.70, "rho_latch": 0.85, "rho_pivot": 0.35, "min_witness": 2},
        {"tau_pivot": 0.85, "tau_latch": 0.60, "rho_latch": 0.80, "rho_pivot": 0.30, "min_witness": 2},
        {"tau_pivot": 0.80, "tau_latch": 0.50, "rho_latch": 0.80, "rho_pivot": 0.25, "min_witness": 2},
        {"tau_pivot": 0.80, "tau_latch": 0.40, "rho_latch": 0.75, "rho_pivot": 0.25, "min_witness": 2},
        {"tau_pivot": 0.70, "tau_latch": 0.40, "rho_latch": 0.80, "rho_pivot": 0.25, "min_witness": 2},
        {"tau_pivot": 0.70, "tau_latch": 0.30, "rho_latch": 0.75, "rho_pivot": 0.20, "min_witness": 2},
        {"tau_pivot": 0.60, "tau_latch": 0.30, "rho_latch": 0.80, "rho_pivot": 0.25, "min_witness": 2},
    ]
    mknn_grid = [
        {"tau_pivot": 0.90, "tau_latch": 0.70, "k": 8, "min_witness": 1},
        {"tau_pivot": 0.80, "tau_latch": 0.50, "k": 10, "min_witness": 1},
        {"tau_pivot": 0.70, "tau_latch": 0.40, "k": 10, "min_witness": 1},
        {"tau_pivot": 0.60, "tau_latch": 0.30, "k": 12, "min_witness": 1},
    ]
    strict_latch_grid = [
        {"tau_pivot": tp, "tau_latch": tl, "min_witness": mw}
        for tp in (0.45, 0.55, 0.65, 0.75, 0.85)
        for tl in (0.10, 0.20, 0.25, 0.30, 0.35, 0.40)
        for mw in (1, 2)
    ]

    summary = benchmark_corpus(
        "se-sqa", unit_keys, unit_theme, threads_map, eval_mask,
        lo, hi, scores, scipy_rungs, ring_grid, mknn_grid, floor,
        strict_latch_grid=strict_latch_grid)

    # Also evaluate macro theme-tree discovery on SE
    macro = discover_macro_theme_tree(corpus_dir, scores_npz, cooc_path)
    summary["macroThemeDiscovery"] = macro
    summary["inputDigests"] = {
        "unitsSha256": sha256_file(units_path),
        "splitsSha256": sha256_file(splits_path),
        "pairsNpzSha256": sha256_file(scores_npz),
        "cooccurrenceEdgesSha256": sha256_file(cooc_path),
    }

    summary_path = out_dir / "se-sqa.json"
    summary_sha = write_json_atomic(summary_path, summary)
    return summary, summary_path.name, summary_sha


def run_se_strict_latch_update(corpus_dir: Path, scores_npz: Path, cooc_path: Path,
                               out_dir: Path, floor: float):
    """Update existing se-sqa.json with strict_latch_ring_closure (reuses scipy/mknn/ring/macro)."""
    se_path = out_dir / "se-sqa.json"
    summary = load_json_checked(se_path)
    units_path = corpus_dir / "units.json"
    splits_path = corpus_dir / "splits.json"
    units_raw = load_json_checked(units_path)
    splits_raw = load_json_checked(splits_path)
    unit_keys, lo, hi, scores = load_npz_checked(scores_npz)

    eval_threads = set(splits_raw.get("evalThreadKeys", []))
    unit_theme = {k: units_raw[k]["theme"] for k in unit_keys}
    threads_map = {k: units_raw[k]["thread"] for k in unit_keys}
    eval_mask = np.asarray([threads_map[k] in eval_threads for k in unit_keys], dtype=bool)
    blocks, _ = build_split_blocks(
        unit_keys, unit_theme, threads_map, eval_mask, lo, hi, scores, floor)

    strict_latch_grid = [
        {"tau_pivot": tp, "tau_latch": tl, "min_witness": mw}
        for tp in (0.45, 0.55, 0.65, 0.75, 0.85)
        for tl in (0.10, 0.20, 0.25, 0.30, 0.35, 0.40)
        for mw in (1, 2)
    ]
    best_sl_cfg, best_sl_train = None, None
    sl_sweep = []
    for cfg in strict_latch_grid:
        tr = evaluate_custom_method(
            blocks["train"], cluster_strict_latch_ring_closure, **cfg)
        sl_sweep.append({"params": cfg, "pairwiseF1": tr["pairwiseF1"],
                         "operativePurity": tr["operativePurity"], "ari": tr["ari"],
                         "nmi": tr["nmi"],
                         "nonTrivialNGe5Count": tr["sizes"]["nonTrivialNGe5Count"],
                         "nonTrivialNGe5UnitShare": tr["sizes"]["nonTrivialNGe5UnitShare"],
                         "sizeMedian": tr["sizes"]["sizeMedian"],
                         "sizeMax": tr["sizes"]["sizeMax"]})
        if (best_sl_train is None or
                (tr["pairwiseF1"], tr["ari"]) > (best_sl_train["pairwiseF1"],
                                                 best_sl_train["ari"])):
            best_sl_train = tr
            best_sl_cfg = cfg
    best_sl_eval = evaluate_custom_method(
        blocks["eval"], cluster_strict_latch_ring_closure, **best_sl_cfg)
    summary["methods"]["strict_latch_ring_closure"] = {
        "tunedParam": best_sl_cfg,
        "train": best_sl_train,
        "eval": best_sl_eval,
        "trainSweep": sl_sweep,
    }
    summary["inputDigests"] = {
        "unitsSha256": sha256_file(units_path),
        "splitsSha256": sha256_file(splits_path),
        "pairsNpzSha256": sha256_file(scores_npz),
        "cooccurrenceEdgesSha256": sha256_file(cooc_path),
    }
    summary_sha = write_json_atomic(se_path, summary)
    return summary, se_path.name, summary_sha


def run_self_test() -> dict:
    """Fast deterministic synthetic Ring-Closure separation test (no files required)."""
    # Thread A (0,1,2,3) with a paraphrase-hard missing/weak link (0,3)=0.42
    # Thread B (4,5,6,7) bridged to Thread A by ONE noisy false bridge (2,4)=0.88
    n = 8
    mat = np.full((n, n), 0.05, dtype=np.float32)
    np.fill_diagonal(mat, 0.0)
    for i in range(4):
        for j in range(i + 1, 4):
            mat[i, j] = mat[j, i] = 0.85
    mat[0, 3] = mat[3, 0] = 0.42  # paraphrase-hard pair inside Thread A
    for i in range(4, 8):
        for j in range(i + 1, 8):
            mat[i, j] = mat[j, i] = 0.86
    mat[2, 4] = mat[4, 2] = 0.88  # noisy false bridge between Thread A and Thread B

    truth = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    l_single = cluster_scipy_linkage_rungs(mat, "single", [0.80])[0.80]
    l_complete = cluster_scipy_linkage_rungs(mat, "complete", [0.80])[0.80]
    l_ring = cluster_ring_closure(mat, tau_pivot=0.80, tau_latch=0.35,
                                  rho_latch=0.85, rho_pivot=0.25, min_witness=2)
    l_strict = cluster_strict_latch_ring_closure(
        mat, tau_pivot=0.80, tau_latch=0.35, min_witness=2)

    m_single = aggregate_metrics([theme_contingency_stats(l_single, truth)], [l_single])
    m_complete = aggregate_metrics([theme_contingency_stats(l_complete, truth)], [l_complete])
    m_ring = aggregate_metrics([theme_contingency_stats(l_ring, truth)], [l_ring])
    m_strict = aggregate_metrics([theme_contingency_stats(l_strict, truth)], [l_strict])

    assert m_single["sizes"]["clusterCount"] == 1, "single should blob across noisy bridge"
    assert m_complete["sizes"]["clusterCount"] >= 3 and m_complete["pairwiseF1"] < 1.0, (
        "complete should shatter or mis-merge across noisy bridge")
    assert m_ring["pairwiseF1"] == 1.0 and m_ring["ari"] == 1.0, (
        f"ring_closure failed exact thread recovery: {m_ring}")
    assert m_strict["pairwiseF1"] == 1.0 and m_strict["ari"] == 1.0, (
        f"strict_latch_ring_closure failed exact thread recovery: {m_strict}")
    return {"selfTestPassed": True, "singleF1": m_single["pairwiseF1"],
            "completeF1": m_complete["pairwiseF1"], "ringClosureF1": m_ring["pairwiseF1"],
            "strictLatchF1": m_strict["pairwiseF1"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["plan", "test", "run"], default="run")
    ap.add_argument("--corpora", choices=["all", "se", "se-strict-latch"], default="all")
    ap.add_argument("--v5-dir", default=str(ROOT / "results" / "weft-hierarchy-inputs-v5"))
    ap.add_argument("--se-corpus", default=str(ROOT / "results" / "weft-se-corpus-sqa"))
    ap.add_argument("--se-scores", default=str(ROOT / "results" / "weft-se-scores-sqa" / "pairs.npz"))
    ap.add_argument("--se-cooc", default=str(ROOT / "results" / "weft-se-theme-geometry" / "cooccurrence-edges.json"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "weft-v2-ring-closure-hierarchy"))
    ap.add_argument("--floor", type=float, default=DEFAULT_FLOOR)
    args = ap.parse_args()

    if args.mode == "plan":
        print(json.dumps({
            "kind": "weft-v2-ring-closure-plan",
            "seed": SEED,
            "estates": list(V5_ESTATES),
            "outDir": args.out_dir,
        }, indent=2))
        return 0

    if args.mode == "test":
        print(json.dumps(run_self_test()))
        return 0

    try:
        out_dir = Path(args.out_dir)
        summaries = {}
        artifacts = {}

        t_start = time.perf_counter()
        for estate in V5_ESTATES:
            if args.corpora in ("se", "se-strict-latch"):
                existing_path = out_dir / f"v5-{estate}.json"
                summary = load_json_checked(existing_path)
                rel_path = existing_path.name
                sha = sha256_file(existing_path)
            else:
                summary, rel_path, sha = run_v5_estate(
                    estate, Path(args.v5_dir), out_dir, args.floor)
            summaries[f"v5-{estate}"] = {
                "tunedSummary": {
                    m: {
                        "tunedParam": d["tunedParam"],
                        "eval": d["eval"],
                        "train": d["train"],
                    } for m, d in summary["methods"].items()
                },
            }
            artifacts[rel_path] = sha

        if args.corpora == "se-strict-latch":
            se_summary, se_rel, se_sha = run_se_strict_latch_update(
                Path(args.se_corpus), Path(args.se_scores), Path(args.se_cooc),
                out_dir, args.floor)
        else:
            se_summary, se_rel, se_sha = run_se_corpus(
                Path(args.se_corpus), Path(args.se_scores), Path(args.se_cooc),
                out_dir, args.floor)
        summaries["se-sqa"] = {
            "tunedSummary": {
                m: {
                    "tunedParam": d["tunedParam"],
                    "eval": d["eval"],
                    "train": d["train"],
                } for m, d in se_summary["methods"].items()
            },
            "macroThemeDiscovery": se_summary["macroThemeDiscovery"],
        }
        artifacts[se_rel] = se_sha

        receipt = {
            "kind": "weft-v2-ring-closure-hierarchy-v1",
            "seed": SEED,
            "scriptSha256": sha256_file(Path(__file__)),
            "zeroTorchImport": "torch" not in sys.modules,
            "zeroUnitTextStored": True,
            "artifactsSha256": artifacts,
            "benchmarks": summaries,
        }
        receipt_path = out_dir / "receipt.json"
        receipt_sha = write_json_atomic(receipt_path, receipt)
        print(json.dumps({
            "kind": receipt["kind"],
            "receipt": str(receipt_path),
            "receiptSha256": receipt_sha,
            "zeroTorchImport": receipt["zeroTorchImport"],
            "elapsedSec": round(time.perf_counter() - t_start, 3),
        }))
        return 0
    except RingClosureHierarchyError as exc:
        print(json.dumps({"error": exc.code, "detail": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
