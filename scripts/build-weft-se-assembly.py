#!/usr/bin/env python3
"""Build the two Stack Exchange training arms for the downstream benchmark (#83).

Compiles one train-side unit multiset into three fine-tune corpora that differ
only in assembly:

  weft arm           units joined by greedy complete linkage: within each theme
                     the threshold-passing linker pairs are visited in descending
                     score order, two components merge only when every cross pair
                     clears --threshold, and over-budget components split at unit
                     boundaries. Never thread metadata, never the theme head.
  random arm         the same units, seeded shuffled, cut into the same
                     per-document unit-count sequence so document count and
                     budget shape match.
  theme-control arm  grouped by the corpus theme field with no linker linkage:
                     each theme's units are seeded shuffled and packed into the
                     same per-document unit-count sequence, isolating theme
                     grouping from linker linkage.

Unit text is CC BY-SA and must never be committed; the receipt carries counts,
hashes and gates only.

Fail-closed: a missing or unreadable input, overlapping split sides, a leaked
eval unit, an unequal unit multiset, a document-shape mismatch, or a
theme-incoherent weft document is a typed error; exit code 2 and no receipt is
written.

Usage:
  python scripts/build-weft-se-assembly.py --corpus-dir <dir> --pairs-npz <file> \
      --out <dir> --threshold <float> [--chunk-tokens 1024] [--seed 20261130]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

SEED = 20261130
REQUIRED_FILES = ("units.json", "threads.json", "splits.json", "receipt.json")
TOKENIZATION = ("chars // 4 (deterministic character heuristic; the fine-tune "
                "stage re-tokenizes, this budget only shapes document sizes)")


# ---------------------------------------------------------------------------
# Typed fail-closed errors
# ---------------------------------------------------------------------------

class WeftSeAssemblyError(Exception):
    code = "WEFT_SE_ASSEMBLY_ERROR"

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class CorpusNotFound(WeftSeAssemblyError):
    code = "WEFT_SE_ASSEMBLY_CORPUS_NOT_FOUND"


class CorpusUnreadable(WeftSeAssemblyError):
    code = "WEFT_SE_ASSEMBLY_CORPUS_UNREADABLE"


class PairsUnavailable(WeftSeAssemblyError):
    code = "WEFT_SE_ASSEMBLY_PAIRS_UNAVAILABLE"


class SplitOverlap(WeftSeAssemblyError):
    code = "WEFT_SE_ASSEMBLY_SPLIT_OVERLAP"


class NoTrainUnits(WeftSeAssemblyError):
    code = "WEFT_SE_ASSEMBLY_NO_TRAIN_UNITS"


class EvalUnitLeak(WeftSeAssemblyError):
    code = "WEFT_SE_ASSEMBLY_EVAL_UNIT_LEAK"


class UnitMultisetMismatch(WeftSeAssemblyError):
    code = "WEFT_SE_ASSEMBLY_UNIT_MULTISET_MISMATCH"


class DocumentShapeMismatch(WeftSeAssemblyError):
    code = "WEFT_SE_ASSEMBLY_DOCUMENT_SHAPE_MISMATCH"


class ThemeIncoherent(WeftSeAssemblyError):
    code = "WEFT_SE_ASSEMBLY_THEME_INCOHERENT"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CorpusUnreadable(f"{path.name} is unreadable: {exc}")


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def load_corpus(corpus_dir: str):
    base = Path(corpus_dir)
    missing = [name for name in REQUIRED_FILES if not (base / name).is_file()]
    if not base.is_dir() or missing:
        raise CorpusNotFound(
            f"corpus directory {base} is missing: " + (", ".join(missing) or "directory"))
    return (load_json(base / "units.json"), load_json(base / "threads.json"),
            load_json(base / "splits.json"))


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
        raise PairsUnavailable(f"npz pair table is missing the {exc} array")
    except Exception as exc:  # noqa: BLE001
        raise PairsUnavailable(f"npz pair table is unreadable: {exc}")
    if not (a.size == b.size == score.size):
        raise PairsUnavailable("npz endpoint and score arrays differ in length")
    if a.size and (int(a.min()) < 0 or int(b.min()) < 0
                   or int(a.max()) >= len(keys) or int(b.max()) >= len(keys)):
        raise PairsUnavailable("npz endpoint index points outside the unit key table")
    return keys, a, b, score


def format_unit(theme: str, unit_type: str, text: str) -> str:
    return f"## {theme} / {unit_type}\n{text}\n\n"


def parse_pieces(text: str) -> list[str]:
    """Split a document back into its unit pieces.

    Unit text is single-line in the corpus contract (whitespace collapsed), so a
    piece is exactly three lines: a '## ' header, the text, and a blank line. A
    text that itself starts with '## ' therefore cannot be mistaken for a header.
    """
    parts = text.split("\n")
    pieces, i = [], 0
    while i < len(parts):
        if parts[i] == "" and i == len(parts) - 1:
            break
        if (i + 2 >= len(parts) or not parts[i].startswith("## ") or parts[i + 2] != ""):
            raise CorpusUnreadable("a document cannot be parsed back into unit pieces")
        pieces.append(parts[i] + "\n" + parts[i + 1] + "\n\n")
        i += 3
    if "".join(pieces) != text:
        raise CorpusUnreadable("a document cannot be parsed back into unit pieces")
    return pieces


# ---------------------------------------------------------------------------
# Weft grouping
# ---------------------------------------------------------------------------

def train_groups(train_units: dict, pair_keys, a, b, score, threshold: float):
    """Greedy complete-linkage components per theme.

    Only pairs with both endpoints on the train side and in one theme count, so
    the corpus's ground-truth thread metadata and the theme head never shape a
    document. Pairs are visited in descending score order; two components merge
    only when every cross pair clears the rung. An absent pair is below the rung
    by construction (the matrix is exhaustive within themes), so it blocks a
    merge. Returns ordered component member-key lists, size stats and the
    refused-merge count.
    """
    import numpy as np

    theme_of = {key: unit["theme"] for key, unit in train_units.items()}
    key_index = {key: i for i, key in enumerate(pair_keys)}
    key_count = len(pair_keys)

    def pack(i: int, j: int) -> int:
        return i * key_count + j if i < j else j * key_count + i

    # Filter in numpy up front so a full exhaustive pair table never materializes as
    # Python tuples; only same-theme train edges clearing the rung are kept.
    mask = score >= threshold
    keep_a, keep_b, keep_s = [], [], []
    for pos in np.nonzero(mask)[0].tolist():
        ia, ib = int(a[pos]), int(b[pos])
        ka, kb = pair_keys[ia], pair_keys[ib]
        if ka in theme_of and kb in theme_of and theme_of[ka] == theme_of[kb]:
            keep_a.append(ia)
            keep_b.append(ib)
            keep_s.append(float(score[pos]))
    edge_a = np.asarray(keep_a, dtype=np.int64)
    edge_b = np.asarray(keep_b, dtype=np.int64)
    order_by_score = np.argsort(-np.asarray(keep_s, dtype=np.float64), kind="stable")

    # Compact threshold-passing pair set for the complete-linkage cross check.
    passing = {pack(ia, ib) for ia, ib in zip(keep_a, keep_b)}

    parent = {key: key for key in train_units}
    members = {key: [key] for key in train_units}

    def find(node: str) -> str:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    refused = 0
    for pos in order_by_score.tolist():
        ia, ib = int(edge_a[pos]), int(edge_b[pos])
        ka, kb = pair_keys[ia], pair_keys[ib]
        ra, rb = find(ka), find(kb)
        if ra == rb:
            continue
        ma, mb = members[ra], members[rb]
        # Safety valve: a quadratic cross check on outsized blobs is refused.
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
    # created-at order inside a component, stable tie-break on the unit key.
    def order(key: str):
        return (train_units[key].get("createdAt") or "", key)

    components = [sorted(members, key=order) for members in grouped.values()]
    components.sort(key=lambda members: tuple(members))
    sizes = [len(members) for members in components]
    stats = {
        "components": len(components),
        "singles": sum(1 for size in sizes if size == 1),
        "sizeMin": min(sizes) if sizes else 0,
        "sizeMedian": statistics.median(sizes) if sizes else 0,
        "sizeMax": max(sizes) if sizes else 0,
    }
    return components, stats, refused


def split_component(pieces: list[str], budget: int) -> list[list[str]]:
    """Cut a component into consecutive documents no larger than the budget.

    Units are atomic: a unit is never split across documents. A single unit
    larger than the budget is its own document.
    """
    documents, current, tokens = [], [], 0
    for piece in pieces:
        piece_tokens = len(piece) // 4
        if current and tokens + piece_tokens > budget:
            documents.append(current)
            current, tokens = [], 0
        current.append(piece)
        tokens += piece_tokens
    if current:
        documents.append(current)
    return documents


# ---------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------

def build_weft_arm(components, units: dict, budget: int):
    docs = []  # each: {"keys": [...], "text": str}
    for members in components:
        pieces = [format_unit(units[key]["theme"], units[key]["type"], units[key]["text"])
                  for key in members]
        # split_component returns pieces only; map them back to keys in order.
        offset = 0
        for group in split_component(pieces, budget):
            members_slice = members[offset:offset + len(group)]
            offset += len(group)
            docs.append({"keys": members_slice, "text": "".join(group)})
        if offset != len(members):
            raise DocumentShapeMismatch("a component split dropped or repeated units")
    return [{"id": f"weft-{i:06d}", "text": doc["text"]} for i, doc in enumerate(docs)], docs


def build_random_arm(unit_keys: list[str], units: dict, unit_counts: list[int],
                     seed: int) -> list[dict]:
    """Seeded shuffle of the same units, cut into the weft arm's unit-count shape."""
    pieces = [format_unit(units[key]["theme"], units[key]["type"], units[key]["text"])
              for key in unit_keys]
    rng = random.Random(seed)
    rng.shuffle(pieces)
    docs, offset = [], 0
    for i, count in enumerate(unit_counts):
        docs.append({"id": f"random-{i:06d}", "text": "".join(pieces[offset:offset + count])})
        offset += count
    if offset != len(pieces):
        raise DocumentShapeMismatch(
            f"the random arm consumed {offset} of {len(pieces)} units")
    return docs


def build_theme_control_arm(weft_meta, units: dict, seed: int):
    """Group by the corpus theme field only, with no linker linkage.

    Each theme's units are seeded-shuffled and packed into the same per-document
    unit-count sequence the weft arm produced, so document count and budget shape
    match the other arms while documents stay inside one theme. This isolates
    theme grouping from linker linkage.
    """
    by_theme = defaultdict(list)
    for meta in weft_meta:
        by_theme[units[meta["keys"][0]]["theme"]].extend(meta["keys"])
    rng = random.Random(seed)
    queues = {}
    for theme in sorted(by_theme):
        keys = sorted(by_theme[theme])
        rng.shuffle(keys)
        queues[theme] = keys

    cursor = {theme: 0 for theme in queues}
    docs, meta_out = [], []
    for i, meta in enumerate(weft_meta):
        theme = units[meta["keys"][0]]["theme"]
        count = len(meta["keys"])
        start = cursor[theme]
        keys = queues[theme][start:start + count]
        cursor[theme] = start + count
        text = "".join(format_unit(units[key]["theme"], units[key]["type"], units[key]["text"])
                       for key in keys)
        docs.append({"id": f"theme-control-{i:06d}", "text": text})
        meta_out.append({"keys": keys, "theme": theme})
    if any(cursor[theme] != len(queues[theme]) for theme in queues):
        raise DocumentShapeMismatch("the theme-control arm did not consume every unit")
    return docs, meta_out


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------

def check_arms(arms: dict, metas: dict, units: dict,
               eval_units: set, train_units: set) -> None:
    # Gate 2: no eval-thread unit reaches any arm. The random and theme-control
    # arms are built from the weft arm's train keys, so their documents carry no
    # key of their own; gate 1 pins their multiset to the checked weft side.
    for name in ("weft", "theme-control"):
        for meta in metas[name]:
            if any(key in eval_units for key in meta["keys"]):
                raise EvalUnitLeak(f"a {name} document references an eval-thread unit")

    # Gate 1: parse every emitted arm; all three unit multisets must match and
    # equal the train-side multiset exactly.
    parsed = {name: [parse_pieces(doc["text"]) for doc in docs]
              for name, docs in arms.items()}
    counts = {name: Counter(piece for doc in lists for piece in doc)
              for name, lists in parsed.items()}
    expected = Counter(format_unit(units[key]["theme"], units[key]["type"], units[key]["text"])
                       for key in train_units)
    for name, counter in counts.items():
        if counter != expected:
            raise UnitMultisetMismatch(
                f"the {name} arm does not carry exactly the train-side unit multiset")
    if not (counts["weft"] == counts["random"] == counts["theme-control"]):
        raise UnitMultisetMismatch("the three arms carry different unit multisets")

    # Gate 3: identical document counts, identical per-document unit-count
    # sequences (the budget shape both non-weft arms replay), and identical total
    # chars. Identical per-document char counts are impossible for a genuine
    # regrouping of atomic, variable-length units.
    shapes = {name: [len(doc) for doc in lists] for name, lists in parsed.items()}
    if (len({len(sequence) for sequence in shapes.values()}) != 1
            or not (shapes["weft"] == shapes["random"] == shapes["theme-control"])):
        raise DocumentShapeMismatch(
            "document shapes differ: " + ", ".join(
                f"{name} {len(seq)}/{seq}" for name, seq in shapes.items()))
    totals = {name: sum(len(doc["text"]) for doc in docs)
              for name, docs in arms.items()}
    if len(set(totals.values())) != 1:
        raise DocumentShapeMismatch(f"total chars differ: {totals}")

    # Gate 4: every weft and theme-control document stays inside one theme.
    for name in ("weft", "theme-control"):
        for meta in metas[name]:
            themes = {units[key]["theme"] for key in meta["keys"]}
            if len(themes) != 1:
                raise ThemeIncoherent(
                    f"a {name} document mixes themes: {sorted(themes)}")


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def run(args) -> int:
    units, _threads, splits = load_corpus(args.corpus_dir)
    pair_keys, a, b, score = load_pairs_npz(args.pairs_npz)

    train_threads = set(splits["trainThreadKeys"])
    eval_threads = set(splits["evalThreadKeys"])
    if train_threads & eval_threads:
        raise SplitOverlap("a thread appears on both split sides")
    eval_units = {key for key, unit in units.items() if unit["thread"] in eval_threads}
    train_units = {key: unit for key, unit in units.items()
                   if unit["thread"] in train_threads}
    if not train_units:
        raise NoTrainUnits("the train side holds no units")

    components, group_stats, refused_merges = train_groups(
        train_units, pair_keys, a, b, score, args.threshold)

    weft_documents, weft_meta = build_weft_arm(components, units, args.chunk_tokens)
    unit_counts = [len(meta["keys"]) for meta in weft_meta]
    unit_keys = [key for meta in weft_meta for key in meta["keys"]]
    random_documents = build_random_arm(unit_keys, units, unit_counts, args.seed)
    theme_control_documents, theme_control_meta = build_theme_control_arm(
        weft_meta, units, args.seed)

    arms = {
        "weft": weft_documents,
        "random": random_documents,
        "theme-control": theme_control_documents,
    }
    check_arms(arms, {"weft": weft_meta, "theme-control": theme_control_meta},
               units, eval_units, set(train_units))

    receipt = {
        "kind": "weft-se-assembly-v1",
        "armCount": 3,
        "seed": args.seed,
        "args": {
            "corpusDir": args.corpus_dir,
            "pairsNpz": args.pairs_npz,
            "out": args.out,
            "threshold": args.threshold,
            "chunkTokens": args.chunk_tokens,
            "seed": args.seed,
        },
        "threshold": args.threshold,
        "linkage": "complete",
        "refusedMerges": refused_merges,
        "chunkTokens": args.chunk_tokens,
        "tokenization": TOKENIZATION,
        "corpusReceiptSha256": sha256_file(Path(args.corpus_dir) / "receipt.json"),
        "pairsNpzSha256": sha256_file(Path(args.pairs_npz)),
        "counts": {
            arm: {"documents": len(docs),
                  "units": sum(len(parse_pieces(doc["text"])) for doc in docs),
                  "chars": sum(len(doc["text"]) for doc in docs)}
            for arm, docs in arms.items()
        },
        "groupStats": group_stats,
        "gates": {
            "unitMultisetEqual": True,
            "evalUnitsExcluded": True,
            "documentShapeEqual": True,
            "themeCoherent": True,
        },
        "mechanicallyVerified": [
            "documents are grouped by greedy complete linkage over pairs at or above "
            "the threshold: a merge needs every cross pair above the rung, so a single "
            "high edge never chains two blobs; never by corpus thread metadata or the "
            "theme head",
            "units inside a group follow createdAt order with the unit key as a stable "
            "tie-break; groups never pack together",
            "each group larger than chunk-tokens splits at unit boundaries and an under "
            "budget group stays underfull",
            "the random arm replays the weft per-document unit-count sequence, so "
            "document counts and total chars match; per-document char counts can differ "
            "because units are atomic and variable length",
            "the theme-control arm groups by the corpus theme field only, seeded-shuffles "
            "each theme's units, and replays the same per-document unit-count sequence, so "
            "documents stay inside one theme with no linker linkage",
            "every train-side unit appears exactly once in each of the three arms; "
            "eval-thread units appear in none of them",
            "every weft and theme-control document carries units from one theme",
            "the receipt carries counts, stats and hashes only, never unit text",
        ],
    }

    out_dir = Path(args.out)
    write_jsonl(out_dir / "weft-documents.jsonl", weft_documents)
    write_jsonl(out_dir / "random-documents.jsonl", random_documents)
    write_jsonl(out_dir / "theme-control-documents.jsonl", theme_control_documents)
    write_json(out_dir / "receipt.json", receipt)
    print(json.dumps({"kind": receipt["kind"],
                      "weftDocuments": receipt["counts"]["weft"]["documents"],
                      "randomDocuments": receipt["counts"]["random"]["documents"],
                      "themeControlDocuments": receipt["counts"]["theme-control"]["documents"],
                      "out": str(out_dir)}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", required=True)
    parser.add_argument("--pairs-npz", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--chunk-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    try:
        return run(args)
    except WeftSeAssemblyError as exc:
        print(json.dumps({"error": exc.code, "detail": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
