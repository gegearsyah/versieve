#!/usr/bin/env python3
"""Compile Stack Exchange corpus units into linker training and eval pairs (#83).

Consumes the units/threads/splits/receipt files written by
build-weft-se-corpus.py and emits three pair types per split side:

  se-same-thread-positive                     two units, same thread
  se-same-theme-different-thread-negative     two units, same theme, other thread
  se-different-theme-negative                 two units, different themes

Train pairs draw only from train threads and eval pairs only from eval threads.
Pair text is CC BY-SA and must never be committed; the receipt carries counts,
pool sizes, shortfalls, hashes and gates only.

Usage:
  python scripts/build-weft-se-pairs.py --corpus-dir <dir> --out <dir> \
      [--pairs-per-type 50000] [--eval-pairs-per-type 2000] [--seed 20261130]
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

TYPE_ORDER = (
    ("se-same-thread-positive", "positive"),
    ("se-same-theme-different-thread-negative", "negative"),
    ("se-different-theme-negative", "negative"),
)
REQUIRED_FILES = ("units.json", "threads.json", "splits.json", "receipt.json")


class WeftSePairsError(Exception):
    code = "WEFT_SE_PAIRS_ERROR"

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class CorpusNotFound(WeftSePairsError):
    code = "WEFT_SE_PAIRS_CORPUS_NOT_FOUND"


class CorpusUnreadable(WeftSePairsError):
    code = "WEFT_SE_PAIRS_CORPUS_UNREADABLE"


class EmptyPool(WeftSePairsError):
    code = "WEFT_SE_PAIRS_EMPTY_POOL"


class ThreadSplitLeak(WeftSePairsError):
    code = "WEFT_SE_PAIRS_THREAD_SPLIT_LEAK"


class TypeInvariantBroken(WeftSePairsError):
    code = "WEFT_SE_PAIRS_TYPE_INVARIANT_BROKEN"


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


def load_corpus(corpus_dir: str):
    base = Path(corpus_dir)
    missing = [name for name in REQUIRED_FILES if not (base / name).is_file()]
    if not base.is_dir() or missing:
        raise CorpusNotFound(
            f"corpus directory {base} is missing: " + (", ".join(missing) or "directory"))
    return (load_json(base / "units.json"), load_json(base / "threads.json"),
            load_json(base / "splits.json"))


def units_on_side(units: dict, side_threads: set) -> dict:
    return {key: unit for key, unit in units.items()
            if unit["thread"] in side_threads}


# ---------------------------------------------------------------------------
# Pool samplers: deterministic, no replacement, sorted input order
# ---------------------------------------------------------------------------

def sample_same_thread(side_units: dict, cap: int, rng: random.Random):
    by_thread = defaultdict(list)
    for key in sorted(side_units):
        by_thread[side_units[key]["thread"]].append(key)
    size = sum(len(keys) * (len(keys) - 1) // 2 for keys in by_thread.values())
    k = min(cap, size)
    if k == 0:
        return [], size
    pool = [(keys[i], keys[j]) for keys in by_thread.values()
            for i in range(len(keys)) for j in range(i + 1, len(keys))]
    return (pool if k == size else rng.sample(pool, k)), size


def sample_same_theme(side_units: dict, cap: int, rng: random.Random):
    by_theme = defaultdict(lambda: defaultdict(list))
    for key in sorted(side_units):
        unit = side_units[key]
        by_theme[unit["theme"]][unit["thread"]].append(key)

    thread_pairs = []
    size = 0
    for theme in sorted(by_theme):
        thread_map = by_theme[theme]
        threads = sorted(thread_map)
        for i in range(len(threads)):
            for j in range(i + 1, len(threads)):
                thread_pairs.append((theme, threads[i], threads[j]))
                size += len(thread_map[threads[i]]) * len(thread_map[threads[j]])

    k = min(cap, size)
    if k == 0:
        return [], size
    if k == size:
        pairs = []
        for theme, thread_a, thread_b in thread_pairs:
            thread_map = by_theme[theme]
            for anchor in thread_map[thread_a]:
                for candidate in thread_map[thread_b]:
                    pairs.append((anchor, candidate))
        return pairs, size

    # Uniform over the exhaustive cross-thread same-theme unit-pair population:
    # draw a thread pair weighted by its unit count, then a unit from each side.
    cumulative, running = [], 0
    for theme, thread_a, thread_b in thread_pairs:
        running += len(by_theme[theme][thread_a]) * len(by_theme[theme][thread_b])
        cumulative.append(running)

    seen, pairs, draws = set(), [], 0
    limit = max(1000 * k, 100000)
    while len(pairs) < k and draws < limit:
        draws += 1
        index = bisect.bisect_right(cumulative, rng.randrange(size))
        theme, thread_a, thread_b = thread_pairs[index]
        keys_a, keys_b = by_theme[theme][thread_a], by_theme[theme][thread_b]
        pair = (keys_a[rng.randrange(len(keys_a))],
                keys_b[rng.randrange(len(keys_b))])
        if pair in seen:
            continue
        seen.add(pair)
        pairs.append(pair)
    if len(pairs) < k:
        # shortcut: near-exhaustive caps defeat rejection sampling; sorted scan only then
        for theme, thread_a, thread_b in thread_pairs:
            keys_a, keys_b = by_theme[theme][thread_a], by_theme[theme][thread_b]
            for anchor in keys_a:
                for candidate in keys_b:
                    if (anchor, candidate) in seen:
                        continue
                    seen.add((anchor, candidate))
                    pairs.append((anchor, candidate))
                    if len(pairs) == k:
                        return pairs, size
    return pairs, size


def sample_different_theme(side_units: dict, cap: int, rng: random.Random):
    keys = sorted(side_units)
    n = len(keys)
    if n < 2:
        return [], 0
    themes = [side_units[key]["theme"] for key in keys]
    counts = Counter(themes)
    size = n * (n - 1) // 2 - sum(c * (c - 1) // 2 for c in counts.values())
    k = min(cap, size)
    if k == 0:
        return [], size
    if k == size:
        return [(keys[i], keys[j]) for i in range(n)
                for j in range(i + 1, n) if themes[i] != themes[j]], size

    seen, pairs, draws = set(), [], 0
    limit = max(1000 * k, 100000)
    while len(pairs) < k and draws < limit:
        draws += 1
        i, j = rng.sample(range(n), 2)
        if i > j:
            i, j = j, i
        if themes[i] == themes[j] or (i, j) in seen:
            continue
        seen.add((i, j))
        pairs.append((keys[i], keys[j]))
    if len(pairs) < k:
        # shortcut: theme skew defeats rejection sampling; sorted scan only then
        for i in range(n):
            for j in range(i + 1, n):
                if themes[i] != themes[j] and (i, j) not in seen:
                    seen.add((i, j))
                    pairs.append((keys[i], keys[j]))
                    if len(pairs) == k:
                        break
            if len(pairs) == k:
                break
    return pairs, size


def build_side(side_units: dict, cap: int, rng: random.Random):
    pools, sizes = {}, {}
    for pair_type, sampler in (("se-same-thread-positive", sample_same_thread),
                               ("se-same-theme-different-thread-negative", sample_same_theme),
                               ("se-different-theme-negative", sample_different_theme)):
        pools[pair_type], sizes[pair_type] = sampler(side_units, cap, rng)
    return pools, sizes


# ---------------------------------------------------------------------------
# Rows, gates and receipts
# ---------------------------------------------------------------------------

def make_row(side: str, pair_type: str, label: str, ordinal: int,
             anchor: str, candidate: str, units: dict) -> dict:
    return {
        "id": f"{side}-{pair_type}-{ordinal}",
        "textA": units[anchor]["text"],
        "textB": units[candidate]["text"],
        "label": label,
        "provenance": {"themes": [units[anchor]["theme"], units[candidate]["theme"]]},
        "pairType": pair_type,
    }


def rows_for_side(side: str, pools: dict, units: dict) -> list[dict]:
    rows = []
    for pair_type, label in TYPE_ORDER:
        for ordinal, (anchor, candidate) in enumerate(pools[pair_type]):
            rows.append(make_row(side, pair_type, label, ordinal, anchor, candidate, units))
    return rows


def verify_pairs(side: str, pools: dict, units: dict, side_threads: set) -> None:
    for pair_type, pair_list in pools.items():
        for anchor, candidate in pair_list:
            unit_a, unit_b = units.get(anchor), units.get(candidate)
            if unit_a is None or unit_b is None:
                raise TypeInvariantBroken(f"{side} {pair_type} references an unknown unit")
            if unit_a["thread"] not in side_threads or unit_b["thread"] not in side_threads:
                raise ThreadSplitLeak(
                    f"{side} {pair_type} pairs a unit from another split side")
            if pair_type == "se-same-thread-positive":
                if unit_a["thread"] != unit_b["thread"]:
                    raise TypeInvariantBroken(f"{side} positive pair spans two threads")
            elif pair_type == "se-same-theme-different-thread-negative":
                if unit_a["theme"] != unit_b["theme"] or unit_a["thread"] == unit_b["thread"]:
                    raise TypeInvariantBroken(
                        f"{side} same-theme negative breaks theme/thread rules")
            elif unit_a["theme"] == unit_b["theme"]:
                raise TypeInvariantBroken(f"{side} different-theme negative shares a theme")


def write_pairs(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def run(args) -> int:
    units, _threads, splits = load_corpus(args.corpus_dir)
    train_threads = set(splits["trainThreadKeys"])
    eval_threads = set(splits["evalThreadKeys"])
    if train_threads & eval_threads:
        raise ThreadSplitLeak("a thread appears on both split sides")

    rng = random.Random(args.seed)
    train_units = units_on_side(units, train_threads)
    eval_units = units_on_side(units, eval_threads)
    train_pools, train_sizes = build_side(train_units, args.pairs_per_type, rng)
    eval_pools, eval_sizes = build_side(eval_units, args.eval_pairs_per_type, rng)

    caps = {"train": args.pairs_per_type, "eval": args.eval_pairs_per_type}
    for side, pools in (("train", train_pools), ("eval", eval_pools)):
        for pair_type, _ in TYPE_ORDER:
            if not pools[pair_type]:
                raise EmptyPool(f"{side} {pair_type} pool is empty")

    verify_pairs("train", train_pools, units, train_threads)
    verify_pairs("eval", eval_pools, units, eval_threads)

    receipt = {
        "kind": "weft-se-pairs-v1",
        "seed": args.seed,
        "args": {
            "corpusDir": args.corpus_dir,
            "out": args.out,
            "pairsPerType": args.pairs_per_type,
            "evalPairsPerType": args.eval_pairs_per_type,
            "seed": args.seed,
        },
        "corpusReceiptSha256": sha256_file(Path(args.corpus_dir) / "receipt.json"),
        "counts": {
            "train": {t: len(train_pools[t]) for t, _ in TYPE_ORDER},
            "eval": {t: len(eval_pools[t]) for t, _ in TYPE_ORDER},
        },
        "poolSizes": {"train": train_sizes, "eval": eval_sizes},
        "shortfalls": {
            side: {t: max(0, caps[side] - len(pools[t])) for t, _ in TYPE_ORDER}
            for side, pools in (("train", train_pools), ("eval", eval_pools))
        },
        "gates": {"threadSplitClean": True, "typeInvariantsHold": True},
    }

    out_dir = Path(args.out)
    train_rows = rows_for_side("train", train_pools, units)
    eval_rows = rows_for_side("eval", eval_pools, units)
    write_pairs(out_dir / "train.jsonl", train_rows)
    write_pairs(out_dir / "eval.jsonl", eval_rows)
    write_json(out_dir / "receipt.json", receipt)
    print(json.dumps({"kind": receipt["kind"], "train": len(train_rows),
                      "eval": len(eval_rows), "out": str(out_dir)}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--pairs-per-type", type=int, default=50000)
    parser.add_argument("--eval-pairs-per-type", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()
    try:
        return run(args)
    except WeftSePairsError as exc:
        print(json.dumps({"error": exc.code, "detail": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
