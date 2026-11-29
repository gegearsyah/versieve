#!/usr/bin/env python3
"""Graph-aware (Arm A) training-pair compiler for the stitched vs graph-aware A/B (issue #78).

Compiles Arm A pairs from a precomputed theme tree so that total pair count,
positive rate, and per-label identity-overlap shares match the stitched compiler
output as closely as integer counts allow: the comparison must not be a
dataset-size artifact, so every deviation from the stitched targets is disclosed
in the receipt rather than hidden.

Fail-closed contract. Tree, embeddings, corpus, and stitched reference inputs
are validated against a fixed schema; any gap, unreconstructible docKey, or
unreachable quota is a typed error with exit code 2, and nothing is written to
the artifact on a typed failure.

Usage:
  python scripts/compile-weft-graphaware-pairs.py --mode plan --profile regional-logistics
  python scripts/compile-weft-graphaware-pairs.py --profile regional-logistics
  python scripts/compile-weft-graphaware-pairs.py --profile <name> --tree <p> --embeddings <p> --corpus <p> --stitched <p>
  python scripts/compile-weft-graphaware-pairs.py --profile <name> --label-rule parent
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PROFILES = ("regional-logistics", "hospital-network", "municipal-office")
POLICY = "weft-graphaware-pairs-v1"
TREE_KIND = "weft-theme-tree-v5"
RECEIPT_KIND = "weft-graphaware-pairs-receipt-v1"
DEFAULT_SEED = 20261130
HARD_SHARE = 0.5
HARD_NEGATIVE_COSINE = 0.55
SPAN_FLOOR = 0.8
POSITIVE_POOL_SEED_OFFSET = 101
SIBLING_POOL_SEED_OFFSET = 202
EASY_POOL_SEED_OFFSET = 303
EASY_BATCH = 100_000
EASY_BATCH_LIMIT = 500
IDENTITY_DOC_ID_LIMIT = 40_000
STRATUM_OVERLAP = 1
STRATUM_DISJOINT = 0
LABEL_CIRCULARITY = (
    "Arm A's training labels are tree-derived, and the tree is derived from the corpus the eval also draws from. "
    "Training-pair labels are only ever a means; the verdict is read entirely off the shared ground-truth eval and "
    "heldout sets, which the tree never sees."
)
LABEL_CIRCULARITY_PARENT = (
    "Arm A's training labels are tree-derived: under the parent label rule the labels come from the parent rung "
    "of the theme tree, and the tree is built by the frozen encoder. Training-pair labels are only ever a means; "
    "the verdict is read entirely off the shared ground-truth eval and heldout sets, which the tree never sees."
)
FLOOR_NOTE_PARENT = (
    "the sibling pool and the parent merge floor are finest-rule mechanisms; under the parent rule no pair is "
    "dropped for a floor, and droppedFloorCandidates and hardPoolAvailable are null because the cross-parent "
    "negative pools are drawn by seeded rejection sampling rather than materialized in full"
)
COMPARISON_NOTE = (
    "Scale matched to the stitched arm within the receipt's disclosed deltas; the stitched set's specialty pairs "
    "(about 1,883 rows across strata, compliance, non-knowledge, private-unit classes) are stitched-compiler products "
    "and are not mirrored in Arm A; disclosed."
)
FORCE_SPAN_MECHANISM = (
    "force-include pass: each eligible finest cluster contributes one seeded random positive whenever the "
    "per-stratum quota arithmetic allows; clusters whose only candidates land in an exhausted stratum stay "
    "uncovered and the residual shortfall is disclosed"
)
FORCE_SPAN_MECHANISM_PARENT = (
    "force-include pass: each eligible parent cluster contributes one seeded random positive whenever the "
    "per-stratum quota arithmetic allows; clusters whose only candidates land in an exhausted stratum stay "
    "uncovered and the residual shortfall is disclosed"
)


# ---------------------------------------------------------------------------
# Typed fail-closed errors (same shape as scripts/train-weft-specialist.py)
# ---------------------------------------------------------------------------

class GraphAwarePairsError(Exception):
    code = "WEFT_GRAPHAWARE_PAIRS_ERROR"

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class TreeUnavailable(GraphAwarePairsError):
    code = "WEFT_GRAPHAWARE_TREE_UNAVAILABLE"


class TreeInvalid(GraphAwarePairsError):
    code = "WEFT_GRAPHAWARE_TREE_INVALID"


class EmbeddingsInvalid(GraphAwarePairsError):
    code = "WEFT_GRAPHAWARE_EMBEDDINGS_INVALID"


class CorpusInvalid(GraphAwarePairsError):
    code = "WEFT_GRAPHAWARE_CORPUS_INVALID"


class StitchedReferenceInvalid(GraphAwarePairsError):
    code = "WEFT_GRAPHAWARE_STITCHED_INVALID"


class ReconstructionUnavailable(GraphAwarePairsError):
    code = "WEFT_GRAPHAWARE_RECONSTRUCTION_UNAVAILABLE"


class PoolUnavailable(GraphAwarePairsError):
    code = "WEFT_GRAPHAWARE_POOL_UNAVAILABLE"


class QuotaUnavailable(GraphAwarePairsError):
    code = "WEFT_GRAPHAWARE_QUOTA_UNAVAILABLE"


def round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


def doc_key(doc_id: str, text: str) -> str:
    return doc_id + "#" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def read_jsonl(path: Path, exc):
    if not path.is_file():
        raise exc(f"input absent: {path}")
    rows = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except Exception as err:
            raise exc(f"{path.name}:{lineno}: malformed jsonl: {err}") from err
    return rows


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def load_tree(path: Path, profile: str):
    if not path.is_file():
        raise TreeUnavailable(f"theme tree absent: {path}")
    try:
        tree = json.loads(path.read_text(encoding="utf-8"))
    except Exception as err:
        raise TreeInvalid(f"theme tree not json: {err}") from err
    if tree.get("kind") != TREE_KIND:
        raise TreeInvalid(f"unexpected tree kind: {tree.get('kind')!r}")
    if tree.get("profile") != profile:
        raise TreeInvalid(f"tree profile {tree.get('profile')!r} does not match requested {profile!r}")
    levels = tree.get("levels")
    ops = tree.get("operativeLevels") or {}
    if not isinstance(levels, list) or not levels:
        raise TreeInvalid("tree has no levels")
    try:
        finest_i = int(ops["finest"])
        parent_i = int(ops["parent"])
        floor = float(ops["parentMergeThreshold"])
    except Exception as err:
        raise TreeInvalid(f"operativeLevels malformed: {err}") from err
    if not (0 <= finest_i < len(levels)) or not (0 <= parent_i < len(levels)):
        raise TreeInvalid("operative level indices out of range")
    if (tree.get("linkage") or {}).get("chosen") not in ("complete", "average"):
        raise TreeInvalid(f"unexpected chosen linkage: {(tree.get('linkage') or {}).get('chosen')!r}")
    for level in (levels[finest_i], levels[parent_i]):
        assignments = level.get("assignments")
        if not isinstance(assignments, list) or not assignments:
            raise TreeInvalid("an operative level has no assignments")
    return tree, finest_i, parent_i, floor


def universe_from_tree(tree, finest_i: int, parent_i: int):
    finest_clusters = [list(c) for c in tree["levels"][finest_i]["assignments"]]
    parent_clusters = [list(c) for c in tree["levels"][parent_i]["assignments"]]
    keys = []
    for cluster in finest_clusters:
        for dk in cluster:
            if not isinstance(dk, str) or "#" not in dk:
                raise TreeInvalid(f"malformed docKey in the operative finest level: {dk!r}")
            keys.append(dk)
    if len(set(keys)) != len(keys):
        raise TreeInvalid("a docKey appears twice in the operative finest level")
    keys.sort()
    inFinest = set(keys)
    covered = set()
    for cluster in parent_clusters:
        for dk in cluster:
            if dk not in inFinest:
                raise TreeInvalid(f"parent level covers an unknown docKey: {dk!r}")
            covered.add(dk)
    if covered != inFinest:
        raise TreeInvalid("the parent level does not cover exactly the operative finest universe")
    return keys, finest_clusters, parent_clusters


def load_embeddings(path: Path, doc_keys: list[str]) -> np.ndarray:
    if not path.is_file():
        raise EmbeddingsInvalid(f"embeddings absent: {path}")
    try:
        with np.load(path, allow_pickle=False) as npz:
            keys = [str(x) for x in npz["docKeys"]]
            matrix = np.asarray(npz["matrix"], dtype=np.float32)
    except EmbeddingsInvalid:
        raise
    except Exception as err:
        raise EmbeddingsInvalid(f"embeddings unreadable: {err}") from err
    if matrix.ndim != 2 or matrix.shape[0] != len(keys):
        raise EmbeddingsInvalid("embeddings matrix must be float32 and row-aligned with docKeys")
    index = {k: i for i, k in enumerate(keys)}
    if len(index) != len(keys):
        raise EmbeddingsInvalid("embeddings docKeys contain duplicates")
    missing = [k for k in doc_keys if k not in index]
    if missing:
        raise EmbeddingsInvalid(f"embeddings missing {len(missing)} tree docKeys, e.g. {missing[0]}")
    # unit-normalize once so every dot product downstream is a cosine
    rows = matrix[[index[k] for k in doc_keys]]
    norms = np.linalg.norm(rows, axis=1)
    bad = [doc_keys[i] for i in np.flatnonzero(norms <= 0.0)]
    if bad:
        raise EmbeddingsInvalid(f"zero-norm embedding vector: {bad[0]}")
    return rows / norms[:, None]


def load_corpus(path: Path):
    if not path.is_file():
        raise CorpusInvalid(f"corpus absent: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as err:
        raise CorpusInvalid(f"corpus not json: {err}") from err
    docs = data.get("docs")
    if not isinstance(docs, list) or not docs:
        raise CorpusInvalid("corpus has no docs")
    byId = {}
    for doc in docs:
        ident = doc.get("identities") or []
        byId[str(doc.get("id"))] = {
            "theme": doc.get("theme"),
            "keys": frozenset(str(i.get("key")) for i in ident if i.get("key") is not None),
        }
    return byId


def load_stitched(profile_path: Path, merged_path: Path):
    rows = read_jsonl(profile_path, StitchedReferenceInvalid)
    if not rows:
        raise StitchedReferenceInvalid("stitched per-profile reference is empty")

    def overlap(row):
        try:
            return int((row.get("provenance") or {}).get("identityOverlap") or 0)
        except Exception:
            return 0

    pos = [r for r in rows if r.get("label") == "positive"]
    neg = [r for r in rows if r.get("label") == "negative"]
    if not pos or not neg:
        raise StitchedReferenceInvalid(
            "stitched reference lacks a positive or negative half for the mirroring targets")
    textByDocKey = {}
    for r in rows:
        prov = r.get("provenance") or {}
        docIds = prov.get("docIds") or []
        texts = [r.get("textA"), r.get("textB")]
        if len(docIds) == 2 and all(t is not None for t in texts):
            for did, text in zip(docIds, texts):
                textByDocKey[doc_key(str(did), str(text))] = str(text)
    merged = read_jsonl(merged_path, StitchedReferenceInvalid)
    if not merged:
        raise StitchedReferenceInvalid("stitched merged reference is empty")
    return {
        "targetTotal": len(rows),
        "posOverlapShare": sum(1 for r in pos if overlap(r) > 0) / len(pos),
        "negOverlapShare": sum(1 for r in neg if overlap(r) > 0) / len(neg),
        "maskedCount": sum(1 for r in rows if r.get("pairType") == "identity-masked-positive"),
        "mergedPositiveRate": sum(1 for r in merged if r.get("label") == "positive") / len(merged),
        "textByDocKey": textByDocKey,
    }


def build_overlap(doc_ids, corpus):
    # the pairwise docId identity table keeps strata assignment vectorizable over large pools
    uniq = sorted(set(doc_ids))
    missing = [d for d in uniq if d not in corpus]
    if missing:
        raise CorpusInvalid(f"corpus lacks {len(missing)} docIds present in the tree, e.g. {missing[0]}")
    if len(uniq) > IDENTITY_DOC_ID_LIMIT:
        raise PoolUnavailable(f"identity table too large: {len(uniq)} docIds exceeds the {IDENTITY_DOC_ID_LIMIT} limit")
    code = {d: i for i, d in enumerate(uniq)}
    themes = {}
    keyCodes = {}
    for d in uniq:
        entry = corpus[d]
        if entry["theme"] is None:
            raise CorpusInvalid(f"corpus doc without a theme: {d}")
        themes[d] = str(entry["theme"])
        for key in entry["keys"]:
            keyCodes.setdefault(key, []).append(code[d])
    table = np.zeros((len(uniq), len(uniq)), dtype=bool)
    for key in sorted(keyCodes):
        c = np.asarray(keyCodes[key], dtype=np.int64)
        if c.size > 1:
            table[np.ix_(c, c)] = True
    return np.asarray([code[d] for d in doc_ids], dtype=np.int64), table, themes


class World:
    """Everything the compilation rules need, validated once up front."""

    def __init__(self, args):
        self.profile = args.profile
        # declared is None when the flag is absent, so the default-path receipt stays byte-identical
        self.label_rule_declared = args.label_rule
        self.label_rule = args.label_rule or "finest"
        tree, self.finest_i, self.parent_i, self.floor = load_tree(args.tree, args.profile)
        self.doc_keys, self.finest_clusters, self.parent_clusters = universe_from_tree(tree, self.finest_i, self.parent_i)
        self.stitched = load_stitched(args.stitched, args.stitched_merged)
        self.matrix = load_embeddings(args.embeddings, self.doc_keys)
        self.corpus = load_corpus(args.corpus)
        # docId texts live only in the stitched rows; the tree carries docKeys alone
        missing = [k for k in self.doc_keys if k not in self.stitched["textByDocKey"]]
        if missing:
            raise ReconstructionUnavailable(
                f"{len(missing)} tree docKeys cannot be reconstructed from the stitched rows, e.g. {missing[0]}")
        keyIndex = {k: i for i, k in enumerate(self.doc_keys)}
        self.texts = [self.stitched["textByDocKey"][k] for k in self.doc_keys]
        self.doc_ids = [k.split("#", 1)[0] for k in self.doc_keys]
        self.doc_codes, self.table, self.themes = build_overlap(self.doc_ids, self.corpus)
        self.finest = np.zeros(len(self.doc_keys), dtype=np.int64)
        self.parent = np.zeros(len(self.doc_keys), dtype=np.int64)
        for ci, cluster in enumerate(self.finest_clusters):
            self.finest[[keyIndex[dk] for dk in cluster]] = ci
        for pi, cluster in enumerate(self.parent_clusters):
            self.parent[[keyIndex[dk] for dk in cluster]] = pi
        self.seed = args.seed

    def targets(self):
        total = self.stitched["targetTotal"]
        rate = self.stitched["mergedPositiveRate"]
        positives = round_half_up(total * rate)
        return {
            "total": total,
            "positives": positives,
            "negatives": total - positives,
            "positiveRate": rate,
            "posOverlapShare": self.stitched["posOverlapShare"],
            "negOverlapShare": self.stitched["negOverlapShare"],
        }

    def identity_overlap(self, i, j) -> int:
        return len(self.corpus[self.doc_ids[i]]["keys"] & self.corpus[self.doc_ids[j]]["keys"])

    def strata_of(self, i, j) -> int:
        return STRATUM_OVERLAP if self.table[self.doc_codes[i], self.doc_codes[j]] else STRATUM_DISJOINT


class Pools:
    """Candidate pools from the operative tree levels, all docId-differ filtered."""

    def __init__(self, world: World):
        self.world = world
        n = len(world.doc_keys)
        self.excludedSameDoc = 0
        # positives co-cluster at the label rung: the operative finest level by default, the parent rung under --label-rule parent
        parent_rule = world.label_rule == "parent"
        self.parent_rule = parent_rule
        self.rung = world.parent if parent_rule else world.finest
        clusters = world.parent_clusters if parent_rule else world.finest_clusters
        self.nClusters = len(clusters)
        pos_i, pos_j, pos_tag = [], [], []
        self.clusterRows = []
        for ci in range(len(clusters)):
            members = np.flatnonzero(self.rung == ci)
            start = len(pos_i)
            if members.size >= 2:
                r, c = np.triu_indices(members.size, k=1)
                ia, ib = members[r], members[c]
                sameDoc = world.doc_codes[ia] == world.doc_codes[ib]
                # same-document chunk pairs are excluded from positives but still counted
                self.excludedSameDoc += int(sameDoc.sum())
                ia, ib = ia[~sameDoc], ib[~sameDoc]
                pos_i.extend(ia.tolist())
                pos_j.extend(ib.tolist())
                pos_tag.extend([ci] * len(ia))
            self.clusterRows.append(np.arange(start, len(pos_i), dtype=np.int64))
        self.pos_i = np.asarray(pos_i, dtype=np.int64)
        self.pos_j = np.asarray(pos_j, dtype=np.int64)
        self.pos_tag = np.asarray(pos_tag, dtype=np.int64) if pos_tag else np.empty(0, dtype=np.int64)
        self.pos_strata = (world.table[world.doc_codes[self.pos_i], world.doc_codes[self.pos_j]].astype(np.int64)
                           if self.pos_i.size else np.empty(0, dtype=np.int64))
        self.pos_cos = self._cos(self.pos_i, self.pos_j)
        if parent_rule:
            # the sibling pool and its floor only make sense at the finest cut; the parent rule
            # mines hard negatives from the cross-parent cosine tail by rejection sampling instead
            self.droppedFloorCandidates = None
            self.hardPoolAvailable = None
            return
        # hard pool: sibling pairs across finest clusters sharing a parent
        sib_i, sib_j, sib_parent = [], [], []
        for pi in range(len(world.parent_clusters)):
            members = np.flatnonzero(world.parent == pi)
            if members.size < 2:
                continue
            r, c = np.triu_indices(members.size, k=1)
            ia, ib = members[r], members[c]
            keep = (world.finest[ia] != world.finest[ib]) & (world.doc_codes[ia] != world.doc_codes[ib])
            sib_i.extend(ia[keep].tolist())
            sib_j.extend(ib[keep].tolist())
            sib_parent.extend([pi] * int(keep.sum()))
        hi = np.asarray(sib_i, dtype=np.int64)
        hj = np.asarray(sib_j, dtype=np.int64)
        hp = np.asarray(sib_parent, dtype=np.int64)
        if hi.size:
            cos = self._cos(hi, hj)
            kept = cos < world.floor
            # pairs at or above the parent merge threshold are probable false negatives:
            # the tree itself would have merged them, so they are dropped, never labeled
            self.droppedFloorCandidates = int((~kept).sum())
            self.hard_i = hi[kept]
            self.hard_j = hj[kept]
            self.hard_parent = hp[kept]
            self.hard_cos = cos[kept].astype(np.float32)
            self.hard_strata = world.table[world.doc_codes[self.hard_i], world.doc_codes[self.hard_j]].astype(np.int64)
        else:
            self.droppedFloorCandidates = 0
            self.hard_i = np.empty(0, dtype=np.int64)
            self.hard_j = np.empty(0, dtype=np.int64)
            self.hard_parent = np.empty(0, dtype=np.int64)
            self.hard_cos = np.empty(0, dtype=np.float32)
            self.hard_strata = np.empty(0, dtype=np.int64)
        self.hardPoolAvailable = int(self.hard_i.size)
        self.nFinest = self.nClusters

    def _cos(self, i_arr: np.ndarray, j_arr: np.ndarray) -> np.ndarray:
        if i_arr.size == 0:
            return np.empty(0, dtype=np.float32)
        return np.einsum("ij,ij->i", self.world.matrix[i_arr], self.world.matrix[j_arr]).astype(np.float32)

    def positive_counts(self):
        return {
            "positivePoolCount": int(self.pos_i.size),
            "excludedSameDoc": self.excludedSameDoc,
        }

    def easy_pairs(self, need: dict, rng) -> list[tuple[int, int]]:
        # the cross-cluster pool dwarfs the quota at full scale, so uniform rejection
        # sampling avoids materializing ~19M index pairs to keep a small fraction
        w = self.world
        chosen = []
        used = set()
        pending = dict(need)
        for _ in range(EASY_BATCH_LIMIT):
            if pending[STRATUM_OVERLAP] <= 0 and pending[STRATUM_DISJOINT] <= 0:
                return chosen
            a = rng.integers(0, n := len(w.doc_keys), EASY_BATCH)
            b = rng.integers(0, n, EASY_BATCH)
            lo, hi = np.minimum(a, b), np.maximum(a, b)
            ok = (lo != hi) & (w.finest[lo] != w.finest[hi]) & (w.parent[lo] != w.parent[hi]) \
                & (w.doc_codes[lo] != w.doc_codes[hi])
            lo, hi = lo[ok], hi[ok]
            strata = w.table[w.doc_codes[lo], w.doc_codes[hi]]
            for stratum in (STRATUM_OVERLAP, STRATUM_DISJOINT):
                if pending[stratum] <= 0:
                    continue
                for p in np.flatnonzero(strata == stratum):
                    if pending[stratum] <= 0:
                        break
                    pair = (int(lo[p]), int(hi[p]))
                    if pair in used:
                        continue
                    used.add(pair)
                    chosen.append(pair)
                    pending[stratum] -= 1
        raise QuotaUnavailable(
            f"combined negative pools cannot reach the target negatives; unresolved stratum needs "
            f"{ {k: v for k, v in pending.items() if v > 0} } after {EASY_BATCH_LIMIT} rejection-sampling batches")

    def _reject_band(self, need: dict, rng, used: set, hard_band: bool):
        # seeded rejection draw of cross-parent pairs inside one cosine band; the parent-rule
        # hard band is a thin tail, so enumerating the full cross-parent pool would waste the quota pass
        w = self.world
        n = len(w.doc_keys)
        chosen = []
        pending = dict(need)
        for _ in range(EASY_BATCH_LIMIT):
            if pending[STRATUM_OVERLAP] <= 0 and pending[STRATUM_DISJOINT] <= 0:
                break
            a = rng.integers(0, n, EASY_BATCH)
            b = rng.integers(0, n, EASY_BATCH)
            lo, hi = np.minimum(a, b), np.maximum(a, b)
            ok = (lo != hi) & (w.parent[lo] != w.parent[hi]) & (w.doc_codes[lo] != w.doc_codes[hi])
            lo, hi = lo[ok], hi[ok]
            strata = w.table[w.doc_codes[lo], w.doc_codes[hi]]
            if lo.size:
                cos = np.einsum("ij,ij->i", w.matrix[lo], w.matrix[hi]).astype(np.float32)
                band = cos >= HARD_NEGATIVE_COSINE if hard_band else cos < HARD_NEGATIVE_COSINE
            else:
                band = np.empty(0, dtype=bool)
            for stratum in (STRATUM_OVERLAP, STRATUM_DISJOINT):
                if pending[stratum] <= 0:
                    continue
                for p in np.flatnonzero(band & (strata == stratum)):
                    if pending[stratum] <= 0:
                        break
                    pair = (int(lo[p]), int(hi[p]))
                    if pair in used:
                        continue
                    used.add(pair)
                    chosen.append(pair)
                    pending[stratum] -= 1
        taken = {s: need[s] - pending[s] if need[s] > 0 else 0 for s in (STRATUM_OVERLAP, STRATUM_DISJOINT)}
        shortfall = {s: max(0, pending[s]) if need[s] > 0 else 0 for s in (STRATUM_OVERLAP, STRATUM_DISJOINT)}
        return chosen, taken, shortfall

    def parent_negatives(self, rng, negatives: int, neg_overlap_need: int):
        # parent rule: no sibling pool; hard negatives are the cross-parent tail at or above the cut
        hard_target = round_half_up(negatives * HARD_SHARE)
        easy_target = negatives - hard_target
        hard_need = [
            (STRATUM_OVERLAP, round_half_up(hard_target * (neg_overlap_need / negatives))),
            (STRATUM_DISJOINT, 0),
        ]
        hard_need[1] = (STRATUM_DISJOINT, hard_target - hard_need[0][1])
        used = set()
        hard_chosen, hard_taken, hard_shortfall = self._reject_band(
            {s: q for s, q in hard_need}, rng, used, True)
        easy_need = {
            STRATUM_OVERLAP: max(0, neg_overlap_need - hard_taken[STRATUM_OVERLAP]),
            STRATUM_DISJOINT: max(0, (negatives - neg_overlap_need) - hard_taken[STRATUM_DISJOINT]),
        }
        easy_chosen, _, easy_shortfall = self._reject_band(easy_need, rng, used, False)
        if easy_shortfall[STRATUM_OVERLAP] or easy_shortfall[STRATUM_DISJOINT]:
            raise QuotaUnavailable(
                f"cross-parent easy pool cannot reach the target negatives; unresolved stratum needs "
                f"{ {str(k): v for k, v in easy_shortfall.items()} } after {EASY_BATCH_LIMIT} rejection-sampling batches")
        return hard_chosen, easy_chosen, {
            "easyTarget": easy_target,
            "hardTarget": hard_target,
            "easyAchieved": len(easy_chosen),
            "hardAchieved": len(hard_chosen),
            "easyFillFromHardShortfall": hard_target - len(hard_chosen),
            "hardShortfallStrata": {str(k): v for k, v in hard_shortfall.items()},
        }


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def quota_take(strata: np.ndarray, quotas, rng, free: np.ndarray):
    """Take per-stratum counts from the free rows of one pool (seeded, no replacement)."""
    chosen = []
    taken = {}
    shortfall = {}
    for stratum, quota in quotas:
        remaining = int(quota)
        take = 0
        if remaining > 0:
            cand = np.flatnonzero(free & (strata == stratum))
            take = min(int(cand.size), remaining)
            if take:
                picked = np.zeros(int(cand.size), dtype=bool)
                for slot in rng.choice(int(cand.size), size=take, replace=False):
                    row = int(cand[int(slot)])
                    picked[int(slot)] = True
                    free[row] = False
                    chosen.append(row)
        taken[stratum] = take
        if remaining > take:
            shortfall[stratum] = remaining - take
    return chosen, taken, shortfall


def sample_positives(pool: Pools, target: int, need: dict, rng):
    # cluster-span discipline: an upfront force-include pass reserves one candidate
    # per eligible cluster before the remaining stratum quotas are filled
    free = np.ones(int(pool.pos_i.size), dtype=bool)
    chosen = []
    taken = {STRATUM_OVERLAP: 0, STRATUM_DISJOINT: 0}
    covered = set()
    for ci in range(pool.nClusters):
        if len(chosen) >= target:
            break
        rows = pool.clusterRows[ci]
        rows = rows[free[rows]]
        if rows.size == 0:
            continue
        pick = int(rng.choice(rows))
        stratum = int(pool.pos_strata[pick])
        if need[stratum] <= 0:
            continue
        chosen.append(pick)
        free[pick] = False
        need[stratum] -= 1
        taken[stratum] += 1
        covered.add(int(pool.rung[pool.pos_i[pick]]))
        covered.add(int(pool.rung[pool.pos_j[pick]]))
    fill, fillTaken, shortfall = quota_take(
        pool.pos_strata,
        [(s, need[s]) for s in (STRATUM_OVERLAP, STRATUM_DISJOINT)],
        rng,
        free,
    )
    chosen.extend(fill)
    overlaps = {s: taken[s] + fillTaken[s] for s in taken}
    eligible = {ci for ci in range(pool.nClusters) if pool.clusterRows[ci].size > 0}
    spanned = ({int(pool.rung[pool.pos_i[p]]) for p in chosen}
               | {int(pool.rung[pool.pos_j[p]]) for p in chosen}) & eligible
    return chosen, overlaps, shortfall, len(spanned)


def sample_negatives(pool: Pools, rng, negatives: int, neg_overlap_need: int):
    hard_target = round_half_up(negatives * HARD_SHARE)
    easy_target = negatives - hard_target
    hard_need = [
        (STRATUM_OVERLAP, round_half_up(hard_target * (neg_overlap_need / negatives))),
        (STRATUM_DISJOINT, 0),
    ]
    hard_need[1] = (STRATUM_DISJOINT, hard_target - hard_need[0][1])
    free = np.ones(pool.hardPoolAvailable, dtype=bool)
    hard_chosen, hard_taken, hard_shortfall = quota_take(pool.hard_strata, hard_need, rng, free)
    hard_total = sum(hard_taken.values())
    easy_need = {
        STRATUM_OVERLAP: max(0, neg_overlap_need - hard_taken[STRATUM_OVERLAP]),
        STRATUM_DISJOINT: max(0, (negatives - neg_overlap_need) - hard_taken[STRATUM_DISJOINT]),
    }
    easy_chosen = pool.easy_pairs(easy_need, rng)
    return hard_chosen, easy_chosen, {
        "easyTarget": easy_target,
        "hardTarget": hard_target,
        "easyAchieved": len(easy_chosen),
        "hardAchieved": hard_total,
        "easyFillFromHardShortfall": hard_target - hard_total,
        "hardShortfallStrata": {str(k): v for k, v in hard_shortfall.items()},
        "hardPoolAvailable": pool.hardPoolAvailable,
        "droppedFloorCandidates": pool.droppedFloorCandidates,
    }


# ---------------------------------------------------------------------------
# Row assembly and output
# ---------------------------------------------------------------------------

def share(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 6) if denominator else 0.0


def cos_stats(cos: np.ndarray) -> dict:
    if cos.size == 0:
        return {"mean": None, "p10": None, "median": None, "p90": None}
    return {
        "mean": round(float(cos.mean()), 6),
        "p10": round(float(np.percentile(cos, 10)), 6),
        "median": round(float(np.median(cos)), 6),
        "p90": round(float(np.percentile(cos, 90)), 6),
    }


def build_row(world: World, i: int, j: int, pair_type: str, label: str, parent_cluster, cosine: float):
    didA, didB = world.doc_ids[i], world.doc_ids[j]
    overlap = world.identity_overlap(i, j)
    # the id pins the exact text/label payload so any re-derivation is verifiable
    payload = json.dumps({"textA": world.texts[i], "textB": world.texts[j], "label": label},
                         separators=(",", ":"))
    return {
        "id": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "policy": POLICY,
        "pairType": pair_type,
        "label": label,
        "textA": world.texts[i],
        "textB": world.texts[j],
        "provenance": {
            "docIds": [didA, didB],
            "themes": [world.themes[didA], world.themes[didB]],
            "identityOverlap": overlap,
            "identityDisjoint": overlap == 0,
            "docDocCosine": round(float(cosine), 6),
            "finestClusterA": int(world.finest[i]),
            "finestClusterB": int(world.finest[j]),
            "parentCluster": None if parent_cluster is None else int(parent_cluster),
            "sources": ["synthetic-estate", "synthetic-estate"],
        },
    }


def compile_pairs(world: World, pools: Pools):
    """Draw all pairs; returns rows plus receipt fragments. Plan mode stops before this."""
    targets = world.targets()
    target_positives = targets["positives"]
    target_negatives = targets["negatives"]
    if target_positives <= 0 or target_negatives <= 0:
        raise QuotaUnavailable(f"degenerate targets: {target_positives} positives, {target_negatives} negatives")
    pos_rng = np.random.default_rng(world.seed + POSITIVE_POOL_SEED_OFFSET)
    sib_rng = np.random.default_rng(world.seed + SIBLING_POOL_SEED_OFFSET)
    easy_rng = np.random.default_rng(world.seed + EASY_POOL_SEED_OFFSET)
    need = {
        STRATUM_OVERLAP: round_half_up(target_positives * targets["posOverlapShare"]),
        STRATUM_DISJOINT: 0,
    }
    need[STRATUM_DISJOINT] = target_positives - need[STRATUM_OVERLAP]
    pos_chosen, pos_taken, pos_shortfall, spanned = sample_positives(pools, target_positives, need, pos_rng)
    neg_overlap_need = round_half_up(target_negatives * targets["negOverlapShare"])
    if pools.parent_rule:
        hard_chosen, easy_chosen, neg_stats = pools.parent_negatives(sib_rng, target_negatives, neg_overlap_need)
        hard_arr = np.asarray(hard_chosen, dtype=np.int64) if hard_chosen else np.empty((0, 2), dtype=np.int64)
        hard_cos = pools._cos(hard_arr[:, 0], hard_arr[:, 1]) if hard_chosen else np.empty(0, dtype=np.float32)
    else:
        hard_chosen, easy_chosen, neg_stats = sample_negatives(pools, sib_rng, target_negatives, neg_overlap_need)

    rows = []
    for p in pos_chosen:
        i, j = int(pools.pos_i[p]), int(pools.pos_j[p])
        rows.append(build_row(world, i, j, "graphaware-cocluster-positive", "positive",
                              int(world.parent[i]), float(pools.pos_cos[p])))
    if pools.parent_rule:
        for slot, (i, j) in enumerate(hard_chosen):
            rows.append(build_row(world, int(i), int(j), "graphaware-near-topic-negative", "negative",
                                  None, float(hard_cos[slot])))
    else:
        for p in hard_chosen:
            i, j = int(pools.hard_i[p]), int(pools.hard_j[p])
            rows.append(build_row(world, i, j, "graphaware-sibling-negative", "negative",
                                  int(pools.hard_parent[p]), float(pools.hard_cos[p])))
    easy_arr = np.asarray(easy_chosen, dtype=np.int64) if easy_chosen else np.empty((0, 2), dtype=np.int64)
    easy_cos = pools._cos(easy_arr[:, 0], easy_arr[:, 1]) if easy_chosen else np.empty(0, dtype=np.float32)
    for slot, (i, j) in enumerate(easy_chosen):
        rows.append(build_row(world, i, j, "graphaware-cross-cluster-negative", "negative",
                              None, float(easy_cos[slot])))
    rows.sort(key=lambda r: r["id"])

    positives = [r for r in rows if r["label"] == "positive"]
    negatives = [r for r in rows if r["label"] == "negative"]
    pair_counts = {"graphaware-cocluster-positive": 0, "graphaware-cross-cluster-negative": 0,
                   "graphaware-near-topic-negative" if pools.parent_rule else "graphaware-sibling-negative": 0}
    for r in rows:
        pair_counts[r["pairType"]] += 1
    receipt_positives = {
        **pools.positive_counts(),
        "eligibleClusters": sum(1 for rowsOf in pools.clusterRows if rowsOf.size > 0),
        "clustersSpanned": spanned,
        "spannedPct": round(spanned / max(1, sum(1 for rowsOf in pools.clusterRows if rowsOf.size > 0)), 6),
        "spanMechanism": FORCE_SPAN_MECHANISM_PARENT if pools.parent_rule else FORCE_SPAN_MECHANISM,
        "strataShortfall": {str(k): v for k, v in pos_shortfall.items()},
    }
    if pools.parent_rule:
        receipt_positives["pairCosineStats"] = cos_stats(
            np.asarray([pools.pos_cos[p] for p in pos_chosen], dtype=np.float32))
        neg_stats.update({
            "hardPoolCosineThreshold": HARD_NEGATIVE_COSINE,
            "easyPairCount": len(easy_chosen),
            "hardPairCount": len(hard_chosen),
            "easyCosineStats": cos_stats(easy_cos),
            "hardCosineStats": cos_stats(hard_cos),
            "droppedFloorCandidates": None,
            "hardPoolAvailable": None,
            "floorNote": FLOOR_NOTE_PARENT,
        })
    receipt = {
        "kind": RECEIPT_KIND,
        "profile": world.profile,
        "seed": world.seed,
        **({"labelRule": world.label_rule_declared} if world.label_rule_declared else {}),
        "targets": {
            "total": targets["total"],
            "positives": targets["positives"],
            "negatives": targets["negatives"],
            "positiveRate": round(targets["positiveRate"], 6),
            "identityOverlapSharePositive": round(targets["posOverlapShare"], 6),
            "identityOverlapShareNegative": round(targets["negOverlapShare"], 6),
        },
        "achieved": {
            "total": len(rows),
            "positives": len(positives),
            "negatives": len(negatives),
            "positiveRate": share(len(positives), len(rows)),
            "identityOverlapSharePositive": share(
                sum(1 for r in positives if r["provenance"]["identityOverlap"] > 0), len(positives)),
            "identityOverlapShareNegative": share(
                sum(1 for r in negatives if r["provenance"]["identityOverlap"] > 0), len(negatives)),
        },
        "negatives": neg_stats,
        "positives": receipt_positives,
        "pairTypeCounts": pair_counts,
        "maskedIdentityStitched": world.stitched["maskedCount"],
        "maskedIdentityNote": (
            f"the stitched reference carries {world.stitched['maskedCount']} identity-masked-positive rows; "
            "masked identities have no Arm A analog, so none are fabricated and the count is disclosed"),
        "labelCircularity": LABEL_CIRCULARITY_PARENT if pools.parent_rule else LABEL_CIRCULARITY,
        "comparisonNote": COMPARISON_NOTE,
    }
    return rows, receipt


def write_outputs(out_dir: Path, rows, receipt):
    data = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows).encode("utf-8")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train.jsonl").write_bytes(data)
    with open(out_dir / "train.jsonl.gz", "wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=9, mtime=0) as gz:
            # mtime=0 keeps the gz bytes deterministic across runs
            gz.write(data)
    (out_dir / "receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def resolve_paths(args):
    profile = args.profile
    args.tree = Path(args.tree) if args.tree else ROOT / "results" / f"weft-theme-tree-v5-{profile}.json"
    args.embeddings = (Path(args.embeddings) if args.embeddings
                       else ROOT / "results" / f"weft-theme-tree-v5-{profile}.embeddings.tmp.npz")
    args.corpus = (Path(args.corpus) if args.corpus
                   else ROOT / "results" / f"weft-fullscale-live-corpus-v5-{profile}.tmp.json")
    args.stitched = (Path(args.stitched) if args.stitched
                     else ROOT / "results" / f"weft-training-pairs-fullscale-live-v5-{profile}" / "train.jsonl")
    args.stitched_merged = (Path(args.stitched_merged) if args.stitched_merged
                            else ROOT / "results" / "weft-training-pairs-fullscale-live-v5" / "train.jsonl")
    args.out_dir = (Path(args.out_dir) if args.out_dir
                    else ROOT / "results" / f"weft-training-pairs-graphaware-v5-{profile}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="compile graph-aware (Arm A) training pairs from a theme tree")
    parser.add_argument("--profile", required=True, choices=PROFILES)
    parser.add_argument("--tree")
    parser.add_argument("--embeddings")
    parser.add_argument("--corpus")
    parser.add_argument("--stitched")
    parser.add_argument("--stitched-merged")
    parser.add_argument("--out-dir")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--label-rule", choices=("finest", "parent"))
    parser.add_argument("--mode", choices=("compile", "plan"), default="compile")
    args = parser.parse_args(argv)
    resolve_paths(args)
    try:
        world = World(args)
        pools = Pools(world)
        if args.mode == "plan":
            targets = world.targets()
            payload = {
                "mode": "plan",
                "profile": world.profile,
                "seed": world.seed,
                "targetTotal": targets["total"],
                "targetPositives": targets["positives"],
                "targetNegatives": targets["negatives"],
                "targetPositiveRate": round(targets["positiveRate"], 6),
                "posOverlapShare": round(targets["posOverlapShare"], 6),
                "negOverlapShare": round(targets["negOverlapShare"], 6),
                "positivePool": pools.positive_counts(),
                "hardPoolAvailable": pools.hardPoolAvailable,
                "droppedFloorCandidates": pools.droppedFloorCandidates,
                "easySampling": "uniform rejection sampling (the cross-cluster pool is too large to enumerate)",
                "universeDocs": len(world.doc_keys),
            }
            if world.label_rule == "parent":
                payload["labelRule"] = "parent"
                payload["hardPoolCosineThreshold"] = HARD_NEGATIVE_COSINE
            print(json.dumps(payload, ensure_ascii=False))
            return 0
        rows, receipt = compile_pairs(world, pools)
        write_outputs(args.out_dir, rows, receipt)
        print(json.dumps({
            "profile": world.profile,
            "pairs": len(rows),
            "positives": receipt["achieved"]["positives"],
            "droppedFloor": pools.droppedFloorCandidates,
            "out": str(args.out_dir).replace("\\", "/"),
        }, ensure_ascii=False))
        return 0
    except GraphAwarePairsError as exc:
        # typed failures exit 2 with a machine-readable code and write nothing
        sys.stderr.write(json.dumps({"error": exc.code, "detail": exc.detail}) + "\n")
        return 2


if __name__ == "__main__":
    sys.exit(main())
