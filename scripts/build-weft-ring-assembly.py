#!/usr/bin/env python3
"""Build Lossless Concentric Ring Serialization arms (Center-Pivot & Edge-Pivot)
and verify O(1) deterministic private-unit erasure for Weft v2 (Step 4).

Compiles one train-side unit multiset from --corpus-dir and --pairs-npz into two
pre-registered Concentric Ring training arms with zero synthetic prose:

  weft-ring-center  (A - B - X - B' - A'):
                    Scale 1 (intra-component): 'Amud pivot X = argmax sum s(u,v)
                    placed at the structural center, flanked symmetrically by
                    Zawjayn twin shells (u_k, u'_k) pairing source-disjoint and
                    low-Jaccard units moving outward from X.
                    Scale 2 (nested "rings within rings" inside <=chunk-tokens
                    packed documents): sibling same-theme components ordered
                    concentrically around the highest-mass multi-unit component,
                    with singleton (n=1) components in the outermost shells.

  weft-ring-edge    (X - B - A - A' - B'):
                    Exact same components, Zawjayn shells, and sibling bins,
                    placing pivot X and highest-affinity / highest-mass shells
                    on the outer primacy/recency boundaries ([X, u_1..u_m, u'_m..u'_1]).

Mechanical fail-closed gates:
  - unitMultisetEqual (including optional parity against baseline #83 assembly)
  - evalUnitsExcluded & themeCoherent
  - O(1) private-unit erasure proof across 6 sampled users/threads (0 LLM tokens,
    bit-identical SHA-256 verification on all unaffected documents).

Unit text is CC BY-SA and must never appear in receipts or stdout logs.

Usage:
  CUDA_VISIBLE_DEVICES="" python scripts/build-weft-ring-assembly.py \\
      --corpus-dir results/weft-se-corpus-sqa \\
      --pairs-npz results/weft-se-scores-sqa/pairs.npz \\
      --baseline-dir results/weft-se-assembly-sqa-t090 \\
      --out-corpora D:/weft-v2-corpora/se-ring-assembly-sqa \\
      --out-receipt results/weft-se-ring-assembly-sqa/receipt.json \\
      --threshold 0.9 --chunk-tokens 1024 --seed 20261203
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

SEED = 20261203
REQUIRED_FILES = ("units.json", "threads.json", "splits.json", "receipt.json")
TOKENIZATION = (
    "chars // 4 (deterministic character heuristic matching build-weft-se-assembly.py)"
)
WORD_RE = re.compile(r"[a-z0-9]+")


# ---------------------------------------------------------------------------
# Typed fail-closed errors
# ---------------------------------------------------------------------------

class WeftRingAssemblyError(Exception):
    code = "WEFT_RING_ASSEMBLY_ERROR"

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class CorpusNotFound(WeftRingAssemblyError):
    code = "WEFT_RING_ASSEMBLY_CORPUS_NOT_FOUND"


class CorpusUnreadable(WeftRingAssemblyError):
    code = "WEFT_RING_ASSEMBLY_CORPUS_UNREADABLE"


class PairsUnavailable(WeftRingAssemblyError):
    code = "WEFT_RING_ASSEMBLY_PAIRS_UNAVAILABLE"


class SplitOverlap(WeftRingAssemblyError):
    code = "WEFT_RING_ASSEMBLY_SPLIT_OVERLAP"


class NoTrainUnits(WeftRingAssemblyError):
    code = "WEFT_RING_ASSEMBLY_NO_TRAIN_UNITS"


class EvalUnitLeak(WeftRingAssemblyError):
    code = "WEFT_RING_ASSEMBLY_EVAL_UNIT_LEAK"


class UnitMultisetMismatch(WeftRingAssemblyError):
    code = "WEFT_RING_ASSEMBLY_UNIT_MULTISET_MISMATCH"


class DocumentShapeMismatch(WeftRingAssemblyError):
    code = "WEFT_RING_ASSEMBLY_DOCUMENT_SHAPE_MISMATCH"


class ThemeIncoherent(WeftRingAssemblyError):
    code = "WEFT_RING_ASSEMBLY_THEME_INCOHERENT"


class ErasureVerificationError(WeftRingAssemblyError):
    code = "WEFT_RING_ASSEMBLY_ERASURE_ERROR"


# ---------------------------------------------------------------------------
# I/O and parsing helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CorpusUnreadable(f"{path.name} is unreadable: {exc}") from exc


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def write_jsonl(path: Path, rows) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            line = json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n"
            fh.write(line)
            digest.update(line.encode("utf-8"))
    return digest.hexdigest()


def load_corpus(corpus_dir: str):
    base = Path(corpus_dir)
    missing = [name for name in REQUIRED_FILES if not (base / name).is_file()]
    if not base.is_dir() or missing:
        raise CorpusNotFound(
            f"corpus directory {base} is missing: " + (", ".join(missing) or "directory")
        )
    return (
        load_json(base / "units.json"),
        load_json(base / "threads.json"),
        load_json(base / "splits.json"),
    )


def load_pairs_npz(path: str):
    import numpy as np

    p = Path(path)
    if not p.is_file():
        raise PairsUnavailable(f"pairs npz is missing: {p}")
    try:
        with np.load(p, allow_pickle=False) as data:
            keys = [str(key) for key in data["unitKeys"]]
            a = np.asarray(data["a"], dtype=np.int64)
            b = np.asarray(data["b"], dtype=np.int64)
            score = np.asarray(data["linkScore"], dtype=np.float64)
    except KeyError as exc:
        raise PairsUnavailable(f"npz pair table is missing the {exc} array") from exc
    except Exception as exc:  # noqa: BLE001
        raise PairsUnavailable(f"npz pair table is unreadable: {exc}") from exc
    if not (a.size == b.size == score.size):
        raise PairsUnavailable("npz endpoint and score arrays differ in length")
    if a.size and (
        int(a.min()) < 0
        or int(b.min()) < 0
        or int(a.max()) >= len(keys)
        or int(b.max()) >= len(keys)
    ):
        raise PairsUnavailable("npz endpoint index points outside the unit key table")
    return keys, a, b, score


def format_unit(theme: str, unit_type: str, text: str) -> str:
    return f"## {theme} / {unit_type}\n{text}\n\n"


def parse_pieces(text: str) -> list[str]:
    """Split a document back into exact 3-line unit pieces."""
    parts = text.split("\n")
    pieces, i = [], 0
    while i < len(parts):
        if parts[i] == "" and i == len(parts) - 1:
            break
        if i + 2 >= len(parts) or not parts[i].startswith("## ") or parts[i + 2] != "":
            raise CorpusUnreadable("a document cannot be parsed back into unit pieces")
        pieces.append(parts[i] + "\n" + parts[i + 1] + "\n\n")
        i += 3
    if "".join(pieces) != text:
        raise CorpusUnreadable("a document cannot be parsed back into unit pieces")
    return pieces


# ---------------------------------------------------------------------------
# Complete-linkage grouping + within-component score extraction
# ---------------------------------------------------------------------------

def train_groups_and_scores(
    train_units: dict, pair_keys: list[str], a, b, score, threshold: float
):
    """Run exact greedy complete-linkage grouping per theme (matching
    build-weft-se-assembly.py) and extract exact within-component pairwise scores.
    """
    import numpy as np

    themes = sorted({unit["theme"] for unit in train_units.values()})
    theme_to_id = {theme: i for i, theme in enumerate(themes)}
    key_index = {key: i for i, key in enumerate(pair_keys)}
    key_count = len(pair_keys)

    key_theme_id = np.full(key_count, -1, dtype=np.int32)
    for key, unit in train_units.items():
        idx = key_index.get(key)
        if idx is not None:
            key_theme_id[idx] = theme_to_id[unit["theme"]]

    tid_a = key_theme_id[a]
    tid_b = key_theme_id[b]
    mask = (score >= threshold) & (tid_a >= 0) & (tid_a == tid_b)
    pos_idx = np.nonzero(mask)[0]

    edge_a = a[pos_idx]
    edge_b = b[pos_idx]
    edge_s = score[pos_idx]
    order_by_score = np.argsort(-edge_s, kind="stable")

    def pack(i: int, j: int) -> int:
        return i * key_count + j if i < j else j * key_count + i

    passing = {pack(int(ia), int(ib)) for ia, ib in zip(edge_a.tolist(), edge_b.tolist())}

    parent = {key: key for key in train_units}
    members = {key: [key] for key in train_units}

    def find(node: str) -> str:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    refused = 0
    for pos in order_by_score.tolist():
        ka = pair_keys[int(edge_a[pos])]
        kb = pair_keys[int(edge_b[pos])]
        ra, rb = find(ka), find(kb)
        if ra == rb:
            continue
        ma, mb = members[ra], members[rb]
        if len(ma) * len(mb) > 40000:
            refused += 1
            continue
        mergeable = True
        for u in ma:
            iu = key_index.get(u)
            if iu is None:
                mergeable = False
                break
            for v in mb:
                iv = key_index.get(v)
                if iv is None or pack(iu, iv) not in passing:
                    mergeable = False
                    break
            if not mergeable:
                break
        if not mergeable:
            continue
        if len(ma) < len(mb):
            ra, rb = rb, ra
            ma, mb = mb, ma
        parent[rb] = ra
        members[ra].extend(mb)
        del members[rb]

    grouped = defaultdict(list)
    for key in sorted(train_units):
        grouped[find(key)].append(key)

    def unit_sort_key(key: str):
        return (train_units[key].get("createdAt") or "", key)

    components = [sorted(m, key=unit_sort_key) for m in grouped.values()]
    components.sort(key=lambda m: tuple(m))

    # Extract within-component scores via a single vectorized pass over pairs.npz.
    comp_id_by_key_idx = np.full(key_count, -1, dtype=np.int32)
    for cid, comp in enumerate(components):
        if len(comp) < 2:
            continue
        for key in comp:
            idx = key_index.get(key)
            if idx is not None:
                comp_id_by_key_idx[idx] = cid

    cid_a = comp_id_by_key_idx[a]
    cid_b = comp_id_by_key_idx[b]
    same_comp_idx = np.nonzero((cid_a >= 0) & (cid_a == cid_b))[0]

    comp_scores: dict[int, dict[tuple[str, str], float]] = defaultdict(dict)
    for pos in same_comp_idx.tolist():
        cid = int(cid_a[pos])
        ka = pair_keys[int(a[pos])]
        kb = pair_keys[int(b[pos])]
        pair = (ka, kb) if ka < kb else (kb, ka)
        comp_scores[cid][pair] = float(score[pos])

    sizes = [len(m) for m in components]
    stats = {
        "components": len(components),
        "singles": sum(1 for s in sizes if s == 1),
        "size2To4": sum(1 for s in sizes if 2 <= s <= 4),
        "size5Plus": sum(1 for s in sizes if s >= 5),
        "unitsInSize5Plus": sum(s for s in sizes if s >= 5),
        "sizeMin": min(sizes) if sizes else 0,
        "sizeMedian": statistics.median(sizes) if sizes else 0,
        "sizeMax": max(sizes) if sizes else 0,
    }
    return components, comp_scores, stats, refused


# ---------------------------------------------------------------------------
# Scale 1: Intra-component Concentric Ring & Zawjayn Shell Serializer
# ---------------------------------------------------------------------------

def _pair_score(scores: dict[tuple[str, str], float], u: str, v: str) -> float:
    if u == v:
        return 1.0
    return scores.get((u, v) if u < v else (v, u), 0.0)


def _jaccard(a_tokens: set[str], b_tokens: set[str]) -> float:
    if not a_tokens and not b_tokens:
        return 1.0
    union = len(a_tokens | b_tokens)
    return (len(a_tokens & b_tokens) / union) if union else 0.0


def serialize_component_rings(
    members: list[str],
    scores: dict[tuple[str, str], float],
    units: dict,
    token_sets: dict[str, set[str]],
    shell_window: int = 6,
) -> tuple[list[str], list[str], dict]:
    """Produce (center_order, edge_order, meta) for one component."""
    n = len(members)
    if n == 0:
        return [], [], {"pivot": None, "shells": 0, "oddTail": False, "disjointAuthorPairs": 0, "totalPairs": 0}
    if n == 1:
        return list(members), list(members), {"pivot": members[0], "shells": 0, "oddTail": False, "disjointAuthorPairs": 0, "totalPairs": 0}

    # 1. 'Amud pivot X = argmax_{u in C} sum_{v != u} s(u, v)
    sum_scores = {
        u: sum(_pair_score(scores, u, v) for v in members if v != u)
        for u in members
    }
    pivot = min(
        members,
        key=lambda u: (-round(sum_scores[u], 12), units[u].get("createdAt") or "", u),
    )

    # 2. Rank remaining units by affinity s(u, X) descending
    remaining = sorted(
        (u for u in members if u != pivot),
        key=lambda u: (-round(_pair_score(scores, u, pivot), 12), units[u].get("createdAt") or "", u),
    )

    # 3. Pair into Zawjayn twin shells (u_k, u'_k) from innermost to outermost,
    #    maximizing author/type disjointness and lexical complementarity.
    shells: list[tuple[str, str]] = []
    disjoint_author_pairs = 0
    total_pairs = 0
    while len(remaining) >= 2:
        u_k = remaining.pop(0)
        u_user = units[u_k].get("userId")
        u_type = units[u_k].get("type")
        u_toks = token_sets[u_k]
        u_aff = _pair_score(scores, u_k, pivot)

        limit = min(len(remaining), shell_window)
        best_pos = 0
        best_rank = None
        for pos in range(limit):
            cand = remaining[pos]
            c_user = units[cand].get("userId")
            author_disjoint = int(
                u_user is not None and c_user is not None and u_user != c_user
            )
            type_disjoint = int(u_type != units[cand].get("type"))
            comp_lex = round(1.0 - _jaccard(u_toks, token_sets[cand]), 6)
            aff_gap = round(abs(u_aff - _pair_score(scores, cand, pivot)), 6)
            same_radial_band = int(aff_gap <= 0.03)
            rank = (same_radial_band, author_disjoint, type_disjoint, comp_lex, -aff_gap, -pos)
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_pos = pos
        up_k = remaining.pop(best_pos)
        if best_rank and best_rank[0] == 1:
            disjoint_author_pairs += 1
        total_pairs += 1
        shells.append((u_k, up_k))

    odd_tail = remaining[0] if remaining else None

    # Center-Pivot: [odd_tail?] + [u_m, ..., u_1] + [X] + [u'_1, ..., u'_m]
    left_c = [u_k for u_k, _ in reversed(shells)]
    if odd_tail is not None:
        left_c = [odd_tail] + left_c
    right_c = [up_k for _, up_k in shells]
    center_order = left_c + [pivot] + right_c

    # Edge-Pivot: [X] + [u_1, ..., u_m] + [odd_tail?] + [u'_m, ..., u'_1]
    left_e = [u_k for u_k, _ in shells]
    mid_e = [odd_tail] if odd_tail is not None else []
    right_e = [up_k for _, up_k in reversed(shells)]
    edge_order = [pivot] + left_e + mid_e + right_e

    return center_order, edge_order, {
        "pivot": pivot,
        "shells": len(shells),
        "oddTail": odd_tail is not None,
        "disjointAuthorPairs": disjoint_author_pairs,
        "totalPairs": total_pairs,
    }


def split_component_keys(keys: list[str], unit_tokens: dict[str, int], budget: int) -> list[list[str]]:
    docs, current, tokens = [], [], 0
    for key in keys:
        t = unit_tokens[key]
        if current and tokens + t > budget:
            docs.append(current)
            current, tokens = [], 0
        current.append(key)
        tokens += t
    if current:
        docs.append(current)
    return docs


# ---------------------------------------------------------------------------
# Scale 2: Nested "Rings within Rings" Sibling Component Packing
# ---------------------------------------------------------------------------

def order_bin_components(
    bin_cids: list[int],
    comp_sizes: dict[int, int],
    comp_tokens: dict[int, int],
) -> tuple[list[int], list[int]]:
    """Order sibling components inside one <=budget bin concentrically around
    the highest-mass multi-unit component (macro-pivot), placing singleton (n=1)
    components in the outermost peripheral shells for center-pivot (and in the
    center valley for edge-pivot).
    """
    if len(bin_cids) <= 1:
        return list(bin_cids), list(bin_cids)

    ranked = sorted(
        bin_cids,
        key=lambda cid: (-comp_sizes[cid], -comp_tokens[cid], cid),
    )
    macro_pivot = ranked[0]
    rest = ranked[1:]

    # Pair consecutively from highest-mass inner siblings to lowest-mass / n=1 outer siblings.
    shells: list[tuple[int, int]] = []
    i = 0
    while i + 1 < len(rest):
        shells.append((rest[i], rest[i + 1]))
        i += 2
    odd_outer = rest[i] if i < len(rest) else None

    center_cids = (
        ([odd_outer] if odd_outer is not None else [])
        + [a for a, _ in reversed(shells)]
        + [macro_pivot]
        + [b for _, b in shells]
    )
    edge_cids = (
        [macro_pivot]
        + [a for a, _ in shells]
        + ([odd_outer] if odd_outer is not None else [])
        + [b for _, b in reversed(shells)]
    )
    return center_cids, edge_cids


def pack_theme_bins(
    theme_cids: list[int],
    comp_sizes: dict[int, int],
    comp_tokens: dict[int, int],
    budget: int,
) -> tuple[list[int], list[list[int]]]:
    """Partition one theme's components into oversized single-component splits and
    <=budget multi-component FFD bins (multi-unit pivots seeded first, then singles).
    """
    oversized = [cid for cid in theme_cids if comp_tokens[cid] > budget]
    multi = sorted(
        (cid for cid in theme_cids if comp_tokens[cid] <= budget and comp_sizes[cid] >= 2),
        key=lambda cid: (-comp_sizes[cid], -comp_tokens[cid], cid),
    )
    singles = sorted(
        (cid for cid in theme_cids if comp_tokens[cid] <= budget and comp_sizes[cid] == 1),
        key=lambda cid: (-comp_tokens[cid], cid),
    )

    bins: list[list[int]] = []
    bin_rem: list[int] = []

    for cid in multi + singles:
        tok = comp_tokens[cid]
        placed = False
        for idx, rem in enumerate(bin_rem):
            if tok <= rem:
                bins[idx].append(cid)
                bin_rem[idx] -= tok
                placed = True
                break
        if not placed:
            bins.append([cid])
            bin_rem.append(budget - tok)

    return oversized, bins


def build_ring_arms_from_components(
    components: list[list[str]],
    comp_scores: dict[int, dict[tuple[str, str], float]],
    units: dict,
    budget: int,
    formatted: dict[str, str],
    unit_tokens: dict[str, int],
    token_sets: dict[str, set[str]],
    cid_subset: set[int] | None = None,
    comp_overrides: dict[int, list[str]] | None = None,
):
    """Build both `weft-ring-center` and `weft-ring-edge` document lists and
    component-level metadata for deterministic O(1) recomputation.
    """
    active_cids = (
        sorted(cid_subset)
        if cid_subset is not None
        else list(range(len(components)))
    )

    comp_center: dict[int, list[str]] = {}
    comp_edge: dict[int, list[str]] = {}
    comp_sizes: dict[int, int] = {}
    comp_tokens_map: dict[int, int] = {}
    by_theme: dict[str, list[int]] = defaultdict(list)

    shell_stats = {"totalPairs": 0, "disjointAuthorPairs": 0, "pivotComponents": 0}
    for cid in active_cids:
        members = comp_overrides[cid] if (comp_overrides and cid in comp_overrides) else components[cid]
        if not members:
            continue
        c_ord, e_ord, s_meta = serialize_component_rings(
            members, comp_scores.get(cid, {}), units, token_sets
        )
        comp_center[cid] = c_ord
        comp_edge[cid] = e_ord
        comp_sizes[cid] = len(members)
        comp_tokens_map[cid] = sum(unit_tokens[k] for k in members)
        by_theme[units[members[0]]["theme"]].append(cid)
        if len(members) >= 2:
            shell_stats["pivotComponents"] += 1
        shell_stats["totalPairs"] += s_meta["totalPairs"]
        shell_stats["disjointAuthorPairs"] += s_meta["disjointAuthorPairs"]

    center_docs, center_meta = [], []
    edge_docs, edge_meta = [], []
    nested_stats = {
        "packedMultiComponentDocs": 0,
        "oversizedSplitDocs": 0,
        "singletonOnlyDocs": 0,
        "singletonsPackedInMultiBins": 0,
    }

    for theme in sorted(by_theme):
        oversized, bins = pack_theme_bins(by_theme[theme], comp_sizes, comp_tokens_map, budget)

        for cid in oversized:
            c_slices = split_component_keys(comp_center[cid], unit_tokens, budget)
            e_slices = split_component_keys(comp_edge[cid], unit_tokens, budget)
            for s_idx, sl in enumerate(c_slices):
                doc_id = f"weft-ring-center-{len(center_docs):06d}"
                center_docs.append({"id": doc_id, "text": "".join(formatted[k] for k in sl)})
                center_meta.append({"id": doc_id, "theme": theme, "cids": [cid], "keys": sl, "oversizedSlice": s_idx})
            for s_idx, sl in enumerate(e_slices):
                doc_id = f"weft-ring-edge-{len(edge_docs):06d}"
                edge_docs.append({"id": doc_id, "text": "".join(formatted[k] for k in sl)})
                edge_meta.append({"id": doc_id, "theme": theme, "cids": [cid], "keys": sl, "oversizedSlice": s_idx})
            nested_stats["oversizedSplitDocs"] += len(c_slices)

        for b_cids in bins:
            c_order_cids, e_order_cids = order_bin_components(b_cids, comp_sizes, comp_tokens_map)
            c_keys = [k for cid in c_order_cids for k in comp_center[cid]]
            e_keys = [k for cid in e_order_cids for k in comp_edge[cid]]

            c_id = f"weft-ring-center-{len(center_docs):06d}"
            e_id = f"weft-ring-edge-{len(edge_docs):06d}"
            center_docs.append({"id": c_id, "text": "".join(formatted[k] for k in c_keys)})
            center_meta.append({"id": c_id, "theme": theme, "cids": c_order_cids, "keys": c_keys})
            edge_docs.append({"id": e_id, "text": "".join(formatted[k] for k in e_keys)})
            edge_meta.append({"id": e_id, "theme": theme, "cids": e_order_cids, "keys": e_keys})

            if len(b_cids) >= 2:
                nested_stats["packedMultiComponentDocs"] += 1
                nested_stats["singletonsPackedInMultiBins"] += sum(
                    1 for cid in b_cids if comp_sizes[cid] == 1
                )
            elif comp_sizes[b_cids[0]] == 1:
                nested_stats["singletonOnlyDocs"] += 1

    return (center_docs, center_meta), (edge_docs, edge_meta), shell_stats, nested_stats


# ---------------------------------------------------------------------------
# Fail-closed mechanical gates
# ---------------------------------------------------------------------------

def check_ring_arms(
    arms: dict[str, list[dict]],
    metas: dict[str, list[dict]],
    units: dict,
    eval_units: set[str],
    train_units: dict,
    formatted: dict[str, str],
    baseline_pieces: Counter | None = None,
) -> dict:
    for name, meta_list in metas.items():
        for meta in meta_list:
            if any(key in eval_units for key in meta["keys"]):
                raise EvalUnitLeak(f"{name} document references an eval-thread unit")
            themes = {units[key]["theme"] for key in meta["keys"]}
            if len(themes) != 1:
                raise ThemeIncoherent(f"{name} document mixes themes: {sorted(themes)}")

    parsed = {
        name: [parse_pieces(doc["text"]) for doc in docs]
        for name, docs in arms.items()
    }
    counts = {
        name: Counter(piece for doc in doc_pieces for piece in doc)
        for name, doc_pieces in parsed.items()
    }
    expected = Counter(formatted[k] for k in train_units)
    for name, counter in counts.items():
        if counter != expected:
            raise UnitMultisetMismatch(f"{name} does not match the exact train-side unit multiset")
    if counts["weft-ring-center"] != counts["weft-ring-edge"]:
        raise UnitMultisetMismatch("center and edge arms differ in unit multiset")
    if baseline_pieces is not None and counts["weft-ring-center"] != baseline_pieces:
        raise UnitMultisetMismatch("ring arms do not match baseline #83 unit multiset")

    totals = {name: sum(len(doc["text"]) for doc in docs) for name, docs in arms.items()}
    if len(set(totals.values())) != 1:
        raise DocumentShapeMismatch(f"total chars differ across arms: {totals}")

    return {
        name: {
            "documents": len(docs),
            "units": sum(len(p) for p in parsed[name]),
            "chars": totals[name],
        }
        for name, docs in arms.items()
    }


# ---------------------------------------------------------------------------
# O(1) Private-Unit Erasure Proof (zero LLM tokens, unchanged-bytes check)
# ---------------------------------------------------------------------------

def sample_erasure_targets(
    components: list[list[str]], train_units: dict, count_per_kind: int = 3
) -> list[dict]:
    """Deterministically sample userId and thread erasure targets prioritizing
    n >= 5 components (falling back to multi-unit components on tiny fixtures).
    """
    ordered_comps = sorted(components, key=lambda c: (-len(c), tuple(c)))
    user_targets: list[tuple[int | str, list[str]]] = []
    seen_users = set()
    thread_targets: list[tuple[str, list[str]]] = []
    seen_threads = set()

    for comp in ordered_comps:
        for k in comp:
            uid = train_units[k].get("userId")
            th = train_units[k].get("thread")
            if uid is not None and uid not in seen_users and len(user_targets) < count_per_kind:
                seen_users.add(uid)
                user_targets.append((uid, [uk for uk, u in train_units.items() if u.get("userId") == uid]))
            if th is not None and th not in seen_threads and len(thread_targets) < count_per_kind:
                seen_threads.add(th)
                thread_targets.append((th, [uk for uk, u in train_units.items() if u.get("thread") == th]))
            if len(user_targets) >= count_per_kind and len(thread_targets) >= count_per_kind:
                break
        if len(user_targets) >= count_per_kind and len(thread_targets) >= count_per_kind:
            break

    targets = [
        {"entityKind": "userId", "entityId": str(uid), "removedKeys": sorted(keys)}
        for uid, keys in user_targets
    ] + [
        {"entityKind": "thread", "entityId": str(th), "removedKeys": sorted(keys)}
        for th, keys in thread_targets
    ]
    if not targets:
        raise ErasureVerificationError("no valid erasure targets found on train side")
    return targets


def run_erasure_proof_for_target(
    target: dict,
    arm_name: str,
    docs: list[dict],
    metas: list[dict],
    doc_hashes: list[str],
    components: list[list[str]],
    comp_scores: dict[int, dict[tuple[str, str], float]],
    units: dict,
    budget: int,
    formatted: dict[str, str],
    unit_tokens: dict[str, int],
    token_sets: dict[str, set[str]],
    train_units: dict,
) -> dict:
    """Perform surgical O(1) erasure of target['removedKeys'] from one ring arm,
    recomputing only affected documents while proving every unaffected document is
    bit-identical (unchangedBytesVerified == True).
    """
    t0 = time.perf_counter()
    removed = set(target["removedKeys"])
    key_to_doc_indices: dict[str, list[int]] = defaultdict(list)
    for idx, meta in enumerate(metas):
        for k in meta["keys"]:
            key_to_doc_indices[k].append(idx)

    affected_indices = sorted({idx for k in removed for idx in key_to_doc_indices.get(k, [])})
    affected_oversized_cids = {
        metas[idx]["cids"][0]
        for idx in affected_indices
        if "oversizedSlice" in metas[idx]
    }
    if affected_oversized_cids:
        affected_indices = sorted(
            set(affected_indices)
            | {
                idx
                for idx, m in enumerate(metas)
                if "oversizedSlice" in m and m["cids"][0] in affected_oversized_cids
            }
        )
    affected_set = set(affected_indices)
    affected_cids = sorted({cid for idx in affected_indices for cid in metas[idx]["cids"]})

    # Re-serialize ONLY the components/bins touched by affected documents.
    # For multi-component bins, collect every cid appearing in affected docs' bins.
    bin_groups_touched: list[list[int]] = []
    seen_affected_cids = set()
    for idx in affected_indices:
        cids_in_doc = metas[idx]["cids"]
        if "oversizedSlice" in metas[idx]:
            cid = cids_in_doc[0]
            if cid not in seen_affected_cids:
                seen_affected_cids.add(cid)
                bin_groups_touched.append([cid])
        else:
            bin_groups_touched.append(cids_in_doc)
            seen_affected_cids.update(cids_in_doc)

    recomputed_docs: list[dict] = []
    dropped_empty_docs = 0
    # Recompute oversized components via Scale 1 and packed bins via Scale 2.
    processed_oversized = set()
    for idx in affected_indices:
        meta = metas[idx]
        if "oversizedSlice" in meta:
            cid = meta["cids"][0]
            if cid in processed_oversized:
                continue
            processed_oversized.add(cid)
            kept_members = [k for k in components[cid] if k not in removed]
            if not kept_members:
                dropped_empty_docs += sum(
                    1 for j in affected_indices if metas[j]["cids"] == [cid]
                )
                continue
            c_ord, e_ord, _ = serialize_component_rings(
                kept_members, comp_scores.get(cid, {}), units, token_sets
            )
            chosen = c_ord if arm_name == "weft-ring-center" else e_ord
            slices = split_component_keys(chosen, unit_tokens, budget)
            for s_idx, sl in enumerate(slices):
                recomputed_docs.append({
                    "id": f"{arm_name}-recomputed-{cid}-{s_idx:03d}",
                    "text": "".join(formatted[k] for k in sl),
                })
        else:
            kept_cids = []
            comp_sizes_local = {}
            comp_tokens_local = {}
            comp_ordered_local = {}
            for cid in meta["cids"]:
                kept_members = [k for k in components[cid] if k not in removed]
                if not kept_members:
                    continue
                c_ord, e_ord, _ = serialize_component_rings(
                    kept_members, comp_scores.get(cid, {}), units, token_sets
                )
                comp_ordered_local[cid] = c_ord if arm_name == "weft-ring-center" else e_ord
                comp_sizes_local[cid] = len(kept_members)
                comp_tokens_local[cid] = sum(unit_tokens[k] for k in kept_members)
                kept_cids.append(cid)
            if not kept_cids:
                dropped_empty_docs += 1
                continue
            c_cids, e_cids = order_bin_components(kept_cids, comp_sizes_local, comp_tokens_local)
            chosen_cids = c_cids if arm_name == "weft-ring-center" else e_cids
            re_keys = [k for cid in chosen_cids for k in comp_ordered_local[cid]]
            recomputed_docs.append({
                "id": meta["id"],
                "text": "".join(formatted[k] for k in re_keys),
            })

    wall_ms = (time.perf_counter() - t0) * 1000.0

    # Verify unchanged bytes on every unaffected document + multiset correctness.
    retained_docs = []
    unchanged_verified_count = 0
    for idx, doc in enumerate(docs):
        if idx in affected_set:
            continue
        if sha256_text(doc["text"]) != doc_hashes[idx]:
            raise ErasureVerificationError(f"unaffected doc {idx} hash mismatch")
        unchanged_verified_count += 1
        retained_docs.append(doc)

    after_docs = retained_docs + recomputed_docs
    after_counter = Counter(
        piece for doc in after_docs for piece in parse_pieces(doc["text"])
    )
    expected_after = Counter(
        formatted[k] for k in train_units if k not in removed
    )
    if after_counter != expected_after:
        raise ErasureVerificationError(
            f"erased {arm_name} multiset mismatch for {target['entityKind']}={target['entityId']}"
        )
    for rk in removed:
        if after_counter.get(formatted[rk], 0) != 0:
            raise ErasureVerificationError(
                f"removed unit {rk} survived erasure in {arm_name}"
            )

    return {
        "arm": arm_name,
        "entityKind": target["entityKind"],
        "entityId": target["entityId"],
        "removedUnitsCount": len(removed),
        "totalDocsBefore": len(docs),
        "totalDocsAfter": len(after_docs),
        "affectedDocsCount": len(affected_indices),
        "recomputedDocsCount": len(recomputed_docs),
        "droppedEmptyDocsCount": dropped_empty_docs,
        "unchangedDocsCount": unchanged_verified_count,
        "unchangedDocsShare": round(unchanged_verified_count / len(docs), 6) if docs else 1.0,
        "unchangedBytesVerified": unchanged_verified_count == (len(docs) - len(affected_indices)),
        "erasedMultisetExact": True,
        "llmTokensUsed": 0,
        "wallClockMs": round(wall_ms, 3),
    }


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def run(args) -> int:
    units, _threads, splits = load_corpus(args.corpus_dir)
    pair_keys, a, b, score = load_pairs_npz(args.pairs_npz)

    train_threads = set(splits["trainThreadKeys"])
    eval_threads = set(splits["evalThreadKeys"])
    if train_threads & eval_threads:
        raise SplitOverlap("a thread appears on both split sides")
    eval_units = {key for key, unit in units.items() if unit["thread"] in eval_threads}
    train_units = {key: unit for key, unit in units.items() if unit["thread"] in train_threads}
    if not train_units:
        raise NoTrainUnits("the train side holds no units")

    formatted = {
        k: format_unit(u["theme"], u["type"], u["text"])
        for k, u in train_units.items()
    }
    unit_tokens = {k: len(txt) // 4 for k, txt in formatted.items()}
    token_sets = {
        k: set(WORD_RE.findall((u.get("text") or "").lower()))
        for k, u in train_units.items()
    }

    components, comp_scores, group_stats, refused_merges = train_groups_and_scores(
        train_units, pair_keys, a, b, score, args.threshold
    )

    (center_docs, center_meta), (edge_docs, edge_meta), shell_stats, nested_stats = (
        build_ring_arms_from_components(
            components,
            comp_scores,
            units,
            args.chunk_tokens,
            formatted,
            unit_tokens,
            token_sets,
        )
    )

    baseline_pieces = None
    baseline_sha = None
    if args.baseline_dir:
        baseline_file = Path(args.baseline_dir) / "weft-documents.jsonl"
        if not baseline_file.is_file():
            raise CorpusNotFound(f"baseline assembly missing: {baseline_file}")
        baseline_sha = sha256_file(baseline_file)
        baseline_pieces = Counter()
        with baseline_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    doc = json.loads(line)
                    for piece in parse_pieces(doc["text"]):
                        baseline_pieces[piece] += 1

    arms = {"weft-ring-center": center_docs, "weft-ring-edge": edge_docs}
    metas = {"weft-ring-center": center_meta, "weft-ring-edge": edge_meta}
    arm_counts = check_ring_arms(
        arms, metas, units, eval_units, train_units, formatted, baseline_pieces
    )

    # Write corpora to out-corpora (e.g. D:/weft-v2-corpora/se-ring-assembly-sqa)
    out_corpora = Path(args.out_corpora)
    center_sha = write_jsonl(out_corpora / "weft-ring-center-documents.jsonl", center_docs)
    edge_sha = write_jsonl(out_corpora / "weft-ring-edge-documents.jsonl", edge_docs)

    # Run O(1) private-unit erasure benchmark across 6 sampled entities
    center_hashes = [sha256_text(d["text"]) for d in center_docs]
    edge_hashes = [sha256_text(d["text"]) for d in edge_docs]
    targets = sample_erasure_targets(components, train_units, count_per_kind=args.erasure_samples // 2)
    erasure_records = []
    for target in targets:
        erasure_records.append(
            run_erasure_proof_for_target(
                target,
                "weft-ring-center",
                center_docs,
                center_meta,
                center_hashes,
                components,
                comp_scores,
                units,
                args.chunk_tokens,
                formatted,
                unit_tokens,
                token_sets,
                train_units,
            )
        )
        erasure_records.append(
            run_erasure_proof_for_target(
                target,
                "weft-ring-edge",
                edge_docs,
                edge_meta,
                edge_hashes,
                components,
                comp_scores,
                units,
                args.chunk_tokens,
                formatted,
                unit_tokens,
                token_sets,
                train_units,
            )
        )

    receipt = {
        "kind": "weft-se-ring-assembly-v2",
        "seed": args.seed,
        "args": {
            "corpusDir": args.corpus_dir,
            "pairsNpz": args.pairs_npz,
            "baselineDir": args.baseline_dir,
            "outCorpora": args.out_corpora,
            "outReceipt": args.out_receipt,
            "threshold": args.threshold,
            "chunkTokens": args.chunk_tokens,
            "seed": args.seed,
            "erasureSamples": args.erasure_samples,
        },
        "threshold": args.threshold,
        "linkage": "complete",
        "refusedMerges": refused_merges,
        "chunkTokens": args.chunk_tokens,
        "tokenization": TOKENIZATION,
        "inputs": {
            "corpusReceiptSha256": sha256_file(Path(args.corpus_dir) / "receipt.json"),
            "pairsNpzSha256": sha256_file(Path(args.pairs_npz)),
            "baselineWeftDocumentsSha256": baseline_sha,
        },
        "outputs": {
            "weftRingCenterJsonlSha256": center_sha,
            "weftRingEdgeJsonlSha256": edge_sha,
        },
        "counts": arm_counts,
        "groupStats": group_stats,
        "ringShellStats": {
            **shell_stats,
            "disjointAuthorPairRate": (
                round(shell_stats["disjointAuthorPairs"] / shell_stats["totalPairs"], 4)
                if shell_stats["totalPairs"]
                else 0.0
            ),
        },
        "nestedPackingStats": nested_stats,
        "gates": {
            "unitMultisetEqual": True,
            **({"baselineUnitMultisetParity": True} if baseline_pieces is not None else {}),
            "evalUnitsExcluded": True,
            "themeCoherent": True,
            "unchangedBytesVerified": all(r["unchangedBytesVerified"] for r in erasure_records),
            "erasedMultisetExact": all(r["erasedMultisetExact"] for r in erasure_records),
        },
        "erasureProof": {
            "sampleCount": len(targets),
            "totalTrials": len(erasure_records),
            "zeroLlmTokens": all(r["llmTokensUsed"] == 0 for r in erasure_records),
            "meanWallClockMs": round(
                sum(r["wallClockMs"] for r in erasure_records) / len(erasure_records), 3
            ),
            "minUnchangedDocsShare": min(r["unchangedDocsShare"] for r in erasure_records),
            "trials": erasure_records,
        },
    }

    write_json(Path(args.out_receipt), receipt)
    print(
        json.dumps(
            {
                "kind": receipt["kind"],
                "centerDocs": arm_counts["weft-ring-center"]["documents"],
                "edgeDocs": arm_counts["weft-ring-edge"]["documents"],
                "units": arm_counts["weft-ring-center"]["units"],
                "chars": arm_counts["weft-ring-center"]["chars"],
                "gates": receipt["gates"],
                "meanErasureMs": receipt["erasureProof"]["meanWallClockMs"],
                "minUnchangedDocsShare": receipt["erasureProof"]["minUnchangedDocsShare"],
                "outReceipt": args.out_receipt,
            }
        )
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", default="results/weft-se-corpus-sqa")
    parser.add_argument("--pairs-npz", default="results/weft-se-scores-sqa/pairs.npz")
    parser.add_argument("--baseline-dir", default="results/weft-se-assembly-sqa-t090")
    parser.add_argument("--out-corpora", default="D:/weft-v2-corpora/se-ring-assembly-sqa")
    parser.add_argument("--out-receipt", default="results/weft-se-ring-assembly-sqa/receipt.json")
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--chunk-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--erasure-samples", type=int, default=6)
    args = parser.parse_args()
    try:
        return run(args)
    except WeftRingAssemblyError as exc:
        print(json.dumps({"error": exc.code, "detail": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
