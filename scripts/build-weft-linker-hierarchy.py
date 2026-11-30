#!/usr/bin/env python3
"""Weft linker-driven theme hierarchy builder (issue #80, Lane 1).

Consumes the release linker's candidate pair scores and grows a bottom-up
theme hierarchy in link-score space: each round merges the global argmax
cluster pair whose affinity clears the rung. Complete linkage (the default)
uses the minimum observed link score between cluster members, so one low pair
blocks a merge; average linkage uses their mean and stays available for
comparison receipts. Level-stops are tuned on the train slice only, by
maximizing thread purity. Pair compilation draws positives from operative
clusters and hard negatives from same-theme different-cluster pairs. Scores are
injected; this module never imports torch and never scores text.

Fail-closed: a missing input, an absent train-slice thread map, or a measured
prefilter recall below the floor is a typed error; exit code 2 and nothing is
written on failure.

Usage:
  python scripts/build-weft-linker-hierarchy.py --mode plan
  python scripts/build-weft-linker-hierarchy.py --mode run \
      --units units.json --pairs pairs.json|pairs.npz --threads threads.json \
      --out receipt.json [--engine auto|reference|fast] [--linkage complete|average]
  python scripts/build-weft-linker-hierarchy.py --mode compile \
      --units units.json --pairs pairs.json|pairs.npz --threads threads.json \
      --out pairs.jsonl
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261130
DEFAULT_THRESHOLDS = "0.95,0.9,0.85,0.8,0.75,0.7,0.65,0.6"
DEFAULT_FLOOR = 0.99


# ---------------------------------------------------------------------------
# Typed fail-closed errors
# ---------------------------------------------------------------------------

class WeftLinkerHierarchyError(Exception):
    code = "WEFT_LINKER_HIERARCHY_ERROR"

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class UnitsUnavailable(WeftLinkerHierarchyError):
    code = "WEFT_LINKER_HIERARCHY_UNITS_UNAVAILABLE"


class PairsUnavailable(WeftLinkerHierarchyError):
    code = "WEFT_LINKER_HIERARCHY_PAIRS_UNAVAILABLE"


class ThreadsUnavailable(WeftLinkerHierarchyError):
    code = "WEFT_LINKER_HIERARCHY_THREADS_UNAVAILABLE"


class PrefilterRecallBelowFloor(WeftLinkerHierarchyError):
    code = "WEFT_LINKER_HIERARCHY_PREFILTER_RECALL_BELOW_FLOOR"


class NoOperativeRung(WeftLinkerHierarchyError):
    code = "WEFT_LINKER_HIERARCHY_NO_OPERATIVE_RUNG"


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def _read_json(path: str, label: str):
    p = Path(path)
    if not p.is_file():
        raise (UnitsUnavailable if label == "units" else PairsUnavailable)(
            f"{label} file is missing: {p}")
    with p.open(encoding="utf-8") as fh:
        return json.load(fh)


def load_units(path: str) -> dict:
    raw = _read_json(path, "units")
    body = raw if isinstance(raw, list) else raw.get("units", [])
    meta = raw if isinstance(raw, dict) else {}
    units = []
    for u in body:
        if not u.get("key"):
            raise UnitsUnavailable(f"a unit is missing its key: {u}")
        units.append({"key": u["key"], "theme": u.get("theme"),
                      "textPreview": u.get("textPreview", "")})
    if not units:
        raise UnitsUnavailable(f"units file yielded no units: {path}")
    return {"units": units, "modelSha256": meta.get("modelSha256"),
            "k": meta.get("k", meta.get("prefilterK")), "path": str(path)}


class PairArrays:
    """An npz pair table: a unit key order, two endpoint index arrays, scores."""

    def __init__(self, unit_keys, a, b, score):
        self.unit_keys = list(unit_keys)
        self.a = a
        self.b = b
        self.score = score

    def __len__(self):
        return int(self.a.size)

    def values(self):
        # The reference engine and the dict shaped helpers consume this shape.
        keys = self.unit_keys
        for ia, ib, value in zip(self.a, self.b, self.score):
            yield {"a": keys[int(ia)], "b": keys[int(ib)], "linkScore": float(value)}


def load_pairs_npz(path: str) -> dict:
    import numpy as np

    p = Path(path)
    if not p.is_file():
        raise PairsUnavailable(f"pairs file is missing: {p}")
    try:
        with np.load(p, allow_pickle=False) as data:
            keys = [str(key) for key in data["unitKeys"]]
            a = np.asarray(data["a"], dtype=np.int64)
            b = np.asarray(data["b"], dtype=np.int64)
            score = np.asarray(data["linkScore"], dtype=np.float64)
    except KeyError as exc:
        raise PairsUnavailable(f"npz pair table is missing the {exc} array")
    except Exception as exc:  # noqa: BLE001
        raise PairsUnavailable(f"npz pair table is unreadable: {exc}")
    if not (a.size == b.size == score.size):
        raise PairsUnavailable("npz endpoint and score arrays differ in length")
    if a.size and (int(a.min()) < 0 or int(b.min()) < 0
                   or int(a.max()) >= len(keys) or int(b.max()) >= len(keys)):
        raise PairsUnavailable("npz endpoint index points outside the unit key table")
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    return {"pairs": PairArrays(keys, lo, hi, score), "modelSha256": None,
            "k": None, "path": str(path)}


def load_pairs(path: str) -> dict:
    if str(path).lower().endswith(".npz"):
        return load_pairs_npz(path)
    raw = _read_json(path, "pairs")
    body = raw if isinstance(raw, list) else raw.get("pairs", [])
    meta = raw if isinstance(raw, dict) else {}
    pairs = {}
    for p in body:
        a, b = p.get("a"), p.get("b")
        if a is None or b is None:
            raise PairsUnavailable(f"a candidate pair is missing an endpoint: {p}")
        pairs[pair_key(a, b)] = {"a": a, "b": b, "linkScore": float(p["linkScore"])}
    return {"pairs": pairs, "modelSha256": meta.get("modelSha256"),
            "k": meta.get("k", meta.get("prefilterK")), "path": str(path)}


def load_threads(path: str) -> dict:
    p = Path(path)
    if not p.is_file():
        raise ThreadsUnavailable(f"threads file is missing: {p}")
    with p.open(encoding="utf-8") as fh:
        raw = json.load(fh)
    return raw if isinstance(raw, dict) else {}


def pair_key(a: str, b: str) -> str:
    return a + "|" + b if a < b else b + "|" + a


def parse_thresholds(spec: str) -> list[float]:
    rungs = [float(x) for x in str(spec).split(",") if x.strip()]
    return sorted(rungs, reverse=True)


# ---------------------------------------------------------------------------
# Agglomeration (ported from the validated prototype core)
# ---------------------------------------------------------------------------

def cluster_string(cluster: list[str]) -> str:
    return "|".join(sorted(cluster))


def candidates(clusters: list[list[str]], pairs: dict, linkage: str = "average") -> list[dict]:
    """Observed link score affinity per cluster pair, sorted by score then tie-break.

    Average linkage uses the mean observed score, complete linkage the minimum,
    so one low pair blocks a merge. Absent pairs are never counted as zero: only
    pairs present in the candidate pool contribute. Tie-break is the pinned
    member-key rule: the pair whose sorted cluster strings form the
    lexicographically smallest string pair.
    """
    owner = {}
    for i, cluster in enumerate(clusters):
        for k in cluster:
            owner[k] = i
    agg = {}
    for p in pairs.values():
        ia, ib = owner.get(p["a"]), owner.get(p["b"])
        if ia is None or ib is None or ia == ib:
            continue
        lo, hi = (ia, ib) if ia < ib else (ib, ia)
        slot = agg.setdefault((lo, hi), [0.0, 0, float("inf")])
        slot[0] += p["linkScore"]
        slot[1] += 1
        if p["linkScore"] < slot[2]:
            slot[2] = p["linkScore"]
    out = []
    for (lo, hi), (total, n, lowest) in agg.items():
        key_pair = tuple(sorted([cluster_string(clusters[lo]), cluster_string(clusters[hi])]))
        affinity = total / n if linkage == "average" else lowest
        out.append({"i": lo, "j": hi, "n": n, "affinity": affinity, "tie": key_pair})
    out.sort(key=lambda c: (-c["affinity"], c["tie"]))
    return out


def agglomerate(rung: float, clusters_init: list[list[str]], pairs: dict,
                linkage: str = "average"):
    clusters = [list(c) for c in clusters_init]
    while True:
        ranked = candidates(clusters, pairs, linkage)
        if not ranked or ranked[0]["affinity"] < rung:
            break
        best = ranked[0]
        merged = sorted(clusters[best["i"]] + clusters[best["j"]])
        clusters = [c for idx, c in enumerate(clusters) if idx not in (best["i"], best["j"])]
        clusters.append(merged)
    return clusters


def agglomerate_ladder(rungs: list[float], clusters_init: list[list[str]], pairs: dict,
                       linkage: str = "average"):
    """One vectorized merge pass that snapshots the cluster state at every rung.

    Greedy linkage is threshold free: every rung walks the same merge sequence
    and stops at the state where the global argmax drops below its rung. One
    pass therefore yields all rung states as prefixes, instead of rescanning the
    pool once per rung. np.add.at accumulates each group in the input pair
    order, which is the reference accumulation order, so average group sums and
    means equal the reference bit for bit; np.minimum.at gives the complete
    linkage minimum exactly. Ties then follow the pinned member-key rule: the
    winner is the smallest cluster string appearing in a top-affinity pair, then
    the smallest partner string, read off a list kept in string order instead of
    rescanning every tied code in Python.
    """
    import numpy as np

    ordered_rungs = sorted((float(r) for r in rungs), reverse=True)
    snapshots = []
    keys = sorted(k for c in clusters_init for k in c)
    index = {k: i for i, k in enumerate(keys)}
    members = {i: sorted(c) for i, c in enumerate(clusters_init)}
    strings = {i: cluster_string(members[i]) for i in members}
    order = sorted((s, cid) for cid, s in strings.items())
    lab = np.zeros(len(keys), dtype=np.int64)
    for i, cluster in enumerate(clusters_init):
        if cluster:
            lab[[index[k] for k in cluster]] = i
    if not pairs:
        state = lambda: [sorted(m) for m in members.values()]
        return [state() for _ in ordered_rungs]
    if isinstance(pairs, PairArrays):
        if pairs.unit_keys != keys:
            raise PairsUnavailable("the npz unit key order does not match the units file")
        ia, ib, score = pairs.a, pairs.b, pairs.score
    else:
        ia = np.fromiter((index[p["a"]] for p in pairs.values()), dtype=np.int64, count=len(pairs))
        ib = np.fromiter((index[p["b"]] for p in pairs.values()), dtype=np.int64, count=len(pairs))
        score = np.fromiter((p["linkScore"] for p in pairs.values()), dtype=np.float64, count=len(pairs))
    span = max(1, len(clusters_init))
    level = 0
    merges = 0

    while level < len(ordered_rungs):
        ca, cb = lab[ia], lab[ib]
        keep = ca != cb
        if not keep.any():
            while level < len(ordered_rungs):
                snapshots.append([sorted(m) for m in members.values()])
                level += 1
            break
        lo = np.minimum(ca[keep], cb[keep])
        hi = np.maximum(ca[keep], cb[keep])
        code = lo * span + hi
        uniq, inverse = np.unique(code, return_inverse=True)
        if linkage == "average":
            sums = np.zeros(uniq.size, dtype=np.float64)
            np.add.at(sums, inverse, score[keep])
            counts = np.bincount(inverse, minlength=uniq.size)
            affinity = sums / counts
        else:
            affinity = np.full(uniq.size, np.inf, dtype=np.float64)
            np.minimum.at(affinity, inverse, score[keep])
        top = float(affinity.max())
        top_codes = uniq[affinity == top]
        top_lo, top_hi = top_codes // span, top_codes % span
        incident = set(np.unique(np.concatenate((top_lo, top_hi))).tolist())
        for _, candidate in order:
            if candidate in incident:
                best_lo = candidate
                break
        partners = set(np.unique(np.where(
            top_lo == best_lo, top_hi,
            np.where(top_hi == best_lo, top_lo, -1))).tolist())
        partners.discard(-1)
        for _, candidate in order:
            if candidate in partners:
                best_hi = candidate
                break
        while level < len(ordered_rungs) and top < ordered_rungs[level]:
            snapshots.append([sorted(m) for m in members.values()])
            level += 1
        if level == len(ordered_rungs):
            break
        merged = sorted(members[best_lo] + members[best_hi])
        members[best_lo] = merged
        del order[bisect.bisect_left(order, (strings[best_lo], best_lo))]
        del order[bisect.bisect_left(order, (strings[best_hi], best_hi))]
        strings[best_lo] = cluster_string(merged)
        del members[best_hi]
        del strings[best_hi]
        bisect.insort(order, (strings[best_lo], best_lo))
        lab[[index[k] for k in merged]] = best_lo
        merges += 1
        # Edges inside one cluster never cross a cluster boundary again, so
        # periodic compaction keeps the per round scan proportional to the
        # edges that still matter.
        if merges % 512 == 0:
            alive = lab[ia] != lab[ib]
            ia, ib, score = ia[alive], ib[alive], score[alive]
    return snapshots


def agglomerate_fast(rung: float, clusters_init: list[list[str]], pairs: dict,
                     linkage: str = "average"):
    return agglomerate_ladder([rung], clusters_init, pairs, linkage)[0]


def level_payload(rung: float, clusters: list[list[str]]) -> dict:
    sizes = sorted(len(c) for c in clusters)
    ordered = sorted((sorted(c) for c in clusters), key=lambda c: c[0])
    return {
        "threshold": rung,
        "distanceThreshold": 1.0 - rung,
        "clusterCount": len(clusters),
        "singleDocClusters": sum(1 for s in sizes if s == 1),
        "sizeMin": sizes[0],
        "sizeMedian": statistics.median(sizes),
        "sizeMax": sizes[-1],
        "assignments": ordered,
    }


def dominant_theme(cluster: list[str], unit_theme: dict) -> str | None:
    counts = Counter(unit_theme.get(k) for k in cluster)
    best, best_count = None, -1
    for theme in sorted(counts):
        if counts[theme] > best_count:
            best, best_count = theme, counts[theme]
    return best


def theme_purity(clusters: list[list[str]], unit_theme: dict, threads: dict,
                 pairs: dict) -> dict:
    """Per dominant theme: observed pairs within its clusters and same-thread count.

    One owner scan and one pair scan replace the per cluster pair scan, so the
    cost stays linear in the pool instead of multiplying by the cluster count.
    """
    if isinstance(pairs, PairArrays):
        return theme_purity_arrays(clusters, unit_theme, threads, pairs)
    owner = {}
    for index, cluster in enumerate(clusters):
        for key in cluster:
            owner[key] = index
    cluster_theme = [dominant_theme(cluster, unit_theme) for cluster in clusters]
    tally = {}
    for p in pairs.values():
        ia, ib = owner.get(p["a"]), owner.get(p["b"])
        if ia is None or ib is None or ia != ib:
            continue
        slot = tally.setdefault(cluster_theme[ia], [0, 0])
        slot[0] += 1
        if threads.get(p["a"]) is not None and threads.get(p["a"]) == threads.get(p["b"]):
            slot[1] += 1
    return tally


def theme_purity_arrays(clusters: list[list[str]], unit_theme: dict, threads: dict,
                        pairs: PairArrays) -> dict:
    import numpy as np

    index = {key: i for i, key in enumerate(pairs.unit_keys)}
    owner = np.full(len(pairs.unit_keys), -1, dtype=np.int64)
    for cluster_index, cluster in enumerate(clusters):
        if cluster:
            owner[[index[key] for key in cluster]] = cluster_index
    a, b = pairs.a, pairs.b
    owner_a, owner_b = owner[a], owner[b]
    inside = (owner_a == owner_b) & (owner_a >= 0)
    thread_ids = {tid: i for i, tid in enumerate(
        sorted({value for value in threads.values() if value is not None}))}
    tids = np.full(len(pairs.unit_keys), -1, dtype=np.int64)
    for key, tid in threads.items():
        if tid is not None and key in index:
            tids[index[key]] = thread_ids[tid]
    same = inside & (tids[a] == tids[b]) & (tids[a] >= 0)
    themes = sorted({dominant_theme(cluster, unit_theme) for cluster in clusters},
                    key=lambda t: (t is not None, str(t)))
    rank = {theme: i for i, theme in enumerate(themes)}
    cluster_rank = np.asarray([rank[dominant_theme(cluster, unit_theme)]
                               for cluster in clusters], dtype=np.int64)
    counts = np.bincount(cluster_rank[owner_a[np.flatnonzero(inside)]],
                         minlength=len(themes))
    same_counts = np.bincount(cluster_rank[owner_a[np.flatnonzero(same)]],
                              minlength=len(themes))
    return {themes[i]: [int(counts[i]), int(same_counts[i])]
            for i in range(len(themes)) if counts[i]}


def resolve_engine(choice: str) -> str:
    if choice == "reference":
        return "reference"
    if choice == "fast":
        return "fast"
    try:
        import numpy  # noqa: F401
    except ImportError:
        return "reference"
    return "fast"


def split_pairs_by_theme(pairs, unit_keys: list[str], unit_theme: dict):
    """Partition a theme disjoint pool into per theme sub pools.

    When every pair stays inside one theme, each theme agglomerates on its own
    and the rung snapshots are the union of the per theme snapshots. None means
    the pool carries cross theme pairs, so the caller runs one global ladder.
    """
    import numpy as np

    themes = sorted({unit_theme.get(key) for key in unit_keys},
                    key=lambda t: (t is not None, str(t)))
    rank = {theme: i for i, theme in enumerate(themes)}
    unit_rank = np.asarray([rank[unit_theme.get(key)] for key in unit_keys],
                           dtype=np.int64)
    if isinstance(pairs, PairArrays):
        if pairs.unit_keys != unit_keys:
            return None
        rank_a, rank_b = unit_rank[pairs.a], unit_rank[pairs.b]
        if not np.array_equal(rank_a, rank_b):
            return None
    else:
        for p in pairs.values():
            if unit_theme.get(p["a"]) != unit_theme.get(p["b"]):
                return None
    groups = []
    for theme in themes:
        selected = np.flatnonzero(unit_rank == rank[theme]).tolist()
        members = [unit_keys[i] for i in selected]
        if isinstance(pairs, PairArrays):
            keep = rank_a == rank[theme]
            remap = np.full(len(unit_keys), -1, dtype=np.int64)
            remap[selected] = np.arange(len(selected), dtype=np.int64)
            sub = PairArrays(members, remap[pairs.a[keep]], remap[pairs.b[keep]],
                             pairs.score[keep])
        else:
            member_set = set(members)
            sub = {key: p for key, p in pairs.items() if p["a"] in member_set}
        groups.append((members, sub))
    return groups


def fit_levels(rungs: list[float], clusters_init: list[list[str]], pairs: dict,
               unit_theme: dict, threads: dict, engine: str = "reference",
               linkage: str = "average"):
    ordered = sorted(rungs, reverse=True)
    if engine == "fast":
        unit_keys = [cluster[0] for cluster in clusters_init]
        groups = split_pairs_by_theme(pairs, unit_keys, unit_theme)
        if groups is None:
            clusters_by_level = agglomerate_ladder(ordered, clusters_init, pairs, linkage)
        else:
            per_theme = [agglomerate_ladder(ordered, [[key] for key in members], sub, linkage)
                         for members, sub in groups]
            clusters_by_level = [
                [cluster for snapshots in per_theme for cluster in snapshots[level]]
                for level in range(len(ordered))]
    else:
        clusters_by_level = [agglomerate(rung, clusters_init, pairs, linkage)
                             for rung in ordered]
    levels, purity_by_level = [], []
    for rung, clusters in zip(ordered, clusters_by_level):
        levels.append(level_payload(rung, clusters))
        purity_by_level.append(theme_purity(clusters, unit_theme, threads, pairs))
    return levels, clusters_by_level, purity_by_level


def operative_rungs(levels: list[dict], purity_by_level: list[dict], themes: list[str]) -> dict:
    """Pick, per theme, the rung maximizing observed-pair thread purity.

    Ties keep the finer rung (the earlier descending entry). Purity is null when
    a theme has no observed pairs; null ranks below any measured purity.
    """
    operative = {}
    for theme in themes:
        choice = None
        for idx, tally in enumerate(purity_by_level):
            n, same = tally.get(theme, (0, 0))
            purity = (same / n) if n else None
            score = purity if purity is not None else -1.0
            if choice is None or score > choice["score"]:
                choice = {"score": score, "levelIndex": idx, "threshold": levels[idx]["threshold"],
                          "purity": purity, "observedPairs": n, "sameThreadPairs": same}
        if choice is None:
            raise NoOperativeRung(f"no rung could be selected for theme '{theme}'")
        operative[theme] = choice
    return operative


# ---------------------------------------------------------------------------
# Prefilter recall floor (fail-closed)
# ---------------------------------------------------------------------------

def prefilter_recall(unit_keys: list[str], threads: dict, pairs: dict) -> dict:
    if isinstance(pairs, PairArrays):
        return prefilter_recall_npz(unit_keys, threads, pairs)
    true_pairs = 0
    kept = 0
    by_thread = {}
    for k in unit_keys:
        if k in threads:
            by_thread.setdefault(threads[k], []).append(k)
    for members in by_thread.values():
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                true_pairs += 1
                if pair_key(members[i], members[j]) in pairs:
                    kept += 1
    recall = (kept / true_pairs) if true_pairs else 1.0
    return {"truePositivePairs": true_pairs, "keptPositivePairs": kept, "recall": recall}


def prefilter_recall_npz(unit_keys: list[str], threads: dict, pairs: PairArrays) -> dict:
    import numpy as np

    index = {key: i for i, key in enumerate(pairs.unit_keys)}
    if any(key not in index for key in unit_keys):
        raise PairsUnavailable("a unit key is absent from the npz unit key table")
    by_thread = {}
    for key in unit_keys:
        if key in threads:
            by_thread.setdefault(threads[key], []).append(index[key])
    count = len(pairs.unit_keys)
    queries = []
    for members in by_thread.values():
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                lo, hi = members[i], members[j]
                if lo > hi:
                    lo, hi = hi, lo
                queries.append(lo * count + hi)
    true_pairs = len(queries)
    if not true_pairs:
        return {"truePositivePairs": 0, "keptPositivePairs": 0, "recall": 1.0}
    codes = pairs.a * count + pairs.b
    found = np.isin(codes, np.asarray(queries, dtype=np.int64), assume_unique=True)
    kept = int(found.sum())
    recall = kept / true_pairs
    return {"truePositivePairs": true_pairs, "keptPositivePairs": kept, "recall": recall}


# ---------------------------------------------------------------------------
# Pair compilation
# ---------------------------------------------------------------------------

def compile_pairs(units: list[dict], clusters_by_level: list[list[list[str]]],
                  operative: dict, threads: dict) -> list[dict]:
    # Operative cluster index per unit, resolved at its theme's operative rung.
    cluster_of = {}
    for level_index, clusters in enumerate(clusters_by_level):
        for idx, cluster in enumerate(clusters):
            for k in cluster:
                cluster_of.setdefault((level_index, k), idx)
    unit_cluster = {}
    for u in units:
        op = operative.get(u["theme"])
        if op is None:
            raise NoOperativeRung(f"no operative rung for unit theme '{u['theme']}'")
        unit_cluster[u["key"]] = cluster_of[(op["levelIndex"], u["key"])]

    by_theme = {}
    for u in units:
        by_theme.setdefault(u["theme"], []).append(u)
    out = []
    for theme in sorted(by_theme):
        members = sorted(by_theme[theme], key=lambda u: u["key"])
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                a, b = members[i], members[j]
                same_cluster = unit_cluster[a["key"]] == unit_cluster[b["key"]]
                pair_type = ("hierarchy-same-cluster-positive" if same_cluster
                             else "hierarchy-same-theme-different-cluster-negative")
                label = "positive" if same_cluster else "negative"
                out.append({
                    "id": "lh-" + hashlib.sha256(
                        (a["textPreview"] + "\x00" + b["textPreview"] + "\x00" + pair_type)
                        .encode("utf-8")).hexdigest()[:12],
                    "textA": a["textPreview"],
                    "textB": b["textPreview"],
                    "label": label,
                    "pairType": pair_type,
                    "provenance": {
                        "theme": theme,
                        "clusterA": unit_cluster[a["key"]],
                        "clusterB": unit_cluster[b["key"]],
                        "threadA": threads.get(a["key"]),
                        "threadB": threads.get(b["key"]),
                    },
                })
    return out


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------

def load_world(args):
    unit_doc = load_units(args.units) if args.units else None
    if unit_doc is None:
        raise UnitsUnavailable("run and compile modes require --units")
    pair_doc = load_pairs(args.pairs) if args.pairs else None
    if pair_doc is None:
        raise PairsUnavailable("run and compile modes require --pairs")
    if not args.threads:
        raise ThreadsUnavailable("run and compile modes require --threads")
    threads = load_threads(args.threads)
    return unit_doc, pair_doc, threads


def build(args, units_doc, pairs_doc, threads):
    units = units_doc["units"]
    pairs = pairs_doc["pairs"]
    unit_theme = {u["key"]: u["theme"] for u in units}
    unit_keys = [u["key"] for u in units]
    themes = sorted({u["theme"] for u in units})
    rungs = parse_thresholds(args.thresholds)
    floor = float(args.floor)

    recall = prefilter_recall(unit_keys, threads, pairs)
    if recall["recall"] < floor:
        raise PrefilterRecallBelowFloor(
            "measured candidate recall {} is below the floor {} "
            "({} of {} same-thread pairs kept)".format(
                recall["recall"], floor, recall["keptPositivePairs"], recall["truePositivePairs"]))

    clusters_init = [[k] for k in sorted(unit_keys)]
    levels, clusters_by_level, purity_by_level = fit_levels(
        rungs, clusters_init, pairs, unit_theme, threads, resolve_engine(args.engine),
        args.linkage)
    operative = operative_rungs(levels, purity_by_level, themes)
    return {"units": units, "pairs": pairs, "threads": threads, "themes": themes,
            "rungs": rungs, "floor": floor, "recall": recall, "levels": levels,
            "clusters_by_level": clusters_by_level, "operative": operative}


def write_receipt(args, model, units_doc, pairs_doc) -> int:
    meta_sha = units_doc.get("modelSha256") or pairs_doc.get("modelSha256")
    k = units_doc.get("k") if units_doc.get("k") is not None else pairs_doc.get("k")
    operative = {}
    for theme, op in model["operative"].items():
        operative[theme] = {
            "levelIndex": op["levelIndex"],
            "threshold": op["threshold"],
            "purity": op["purity"],
            "observedPairs": op["observedPairs"],
            "sameThreadPairs": op["sameThreadPairs"],
            "clusters": model["levels"][op["levelIndex"]]["assignments"],
        }
    receipt = {
        "kind": "weft-linker-hierarchy-v5",
        "seed": SEED,
        "modelSha256": meta_sha,
        "prefilter": {"k": k, "recall": model["recall"]["recall"],
                      "floor": model["floor"],
                      "truePositivePairs": model["recall"]["truePositivePairs"],
                      "keptPositivePairs": model["recall"]["keptPositivePairs"]},
        "unitCount": len(model["units"]),
        "themeCount": len(model["themes"]),
        "thresholds": model["rungs"],
        "linkage": args.linkage,
        "levels": model["levels"],
        "operativeRungs": operative,
        "mechanicallyVerified": [
            "affinity is the minimum observed link score over pairs between cluster members, "
            "so one low pair blocks a merge"
            if args.linkage == "complete" else
            "affinity is the mean observed link score over pairs between cluster members",
            "candidate pairs absent from the pool never contribute a zero to an affinity",
            "each round merges one cluster pair, the global argmax whose affinity clears the rung",
            "affinity ties break on the lexicographically smallest sorted member-key string pair",
            "prefilter recall is measured over same-thread pairs from the threads map",
            "operative rungs maximize observed-pair thread purity per theme",
            "no torch import; link scores are consumed exactly as provided",
        ],
    }
    out_file = Path(args.out)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    # newline="" disables the Windows CRLF translation so the receipt ships LF only.
    with out_file.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"kind": receipt["kind"], "themes": receipt["themeCount"],
                      "levels": len(receipt["levels"]), "recall": receipt["prefilter"]["recall"],
                      "out": str(out_file)}))
    return 0


def write_compiled(args, model) -> int:
    pairs = compile_pairs(model["units"], model["clusters_by_level"],
                          model["operative"], model["threads"])
    out_file = Path(args.out)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8", newline="\n") as fh:
        for row in pairs:
            fh.write(json.dumps(row) + "\n")
    positives = sum(1 for r in pairs if r["label"] == "positive")
    print(json.dumps({"kind": "weft-linker-hierarchy-pairs", "pairs": len(pairs),
                      "positives": positives, "out": str(out_file)}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["run", "plan", "compile"], default="run")
    ap.add_argument("--units", default=None)
    ap.add_argument("--pairs", default=None)
    ap.add_argument("--threads", default=None)
    ap.add_argument("--thresholds", default=DEFAULT_THRESHOLDS)
    ap.add_argument("--floor", type=float, default=DEFAULT_FLOOR)
    ap.add_argument("--engine", choices=["auto", "reference", "fast"], default="auto")
    ap.add_argument("--linkage", choices=["complete", "average"], default="complete")
    ap.add_argument("--out", default=str(ROOT / "results" / "weft-linker-hierarchy-v5.json"))
    args = ap.parse_args()

    if args.mode == "plan":
        print(json.dumps({
            "kind": "weft-linker-hierarchy-plan",
            "mode": "plan",
            "seed": SEED,
            "thresholds": parse_thresholds(args.thresholds),
            "floor": args.floor,
            "linkage": args.linkage,
            "units": args.units,
            "pairs": args.pairs,
            "threads": args.threads,
            "out": args.out,
        }, indent=2))
        return 0

    try:
        units_doc, pairs_doc, threads = load_world(args)
        model = build(args, units_doc, pairs_doc, threads)
        if args.mode == "compile":
            return write_compiled(args, model)
        return write_receipt(args, model, units_doc, pairs_doc)
    except WeftLinkerHierarchyError as exc:
        print(json.dumps({"error": exc.code, "detail": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
