#!/usr/bin/env python3
"""Merge the SE and Enron pair corpora into the Weft v2 training diet (#82/#84).

Both sources already emit the exact pair schema train-weft-specialist.py
consumes (`id`, `textA`, `textB`, `label`, `provenance.themes` with two
entries, `pairType`), so the merge copies raw JSONL lines unchanged:

  SE rows first, then Enron rows, each in source file order.

Train rows come only from the two train.jsonl files; eval rows only from the
two eval.jsonl files. No resampling, rebalancing or dropping: the union is
the diet. Row counts are asserted against the source receipts and against the
hard-coded totals (288,147 train / 10,321 eval) fail-closed.

Writes results/weft-v2-diet/{train.jsonl,eval.jsonl,receipt.json}; the receipt
sits beside train.jsonl because that is the trainer's convention
(`train_path.with_name("receipt.json")`). It carries counts, hashes, gates and
the merge rule only, never unit text. A rerun is byte-identical.

Usage:
  python scripts/merge-weft-v2-diet.py [--out results/weft-v2-diet]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "results/weft-v2-diet"
SEED = 20261201
SIDES = ("train", "eval")
REQUIRED_FIELDS = ("id", "textA", "textB", "label", "provenance")

# Fixed merge order: SE rows first, then Enron rows. Expected row counts are
# the source receipts' sums and are asserted, not derived.
SOURCES = (
    {"name": "se-crosstheme-sqa",
     "dir": ROOT / "results/weft-se-pairs-crosstheme-sqa",
     "expectedRows": {"train": 150000, "eval": 6000}},
    {"name": "enron-edrm",
     "dir": Path("D:/enron-full/compiled/weft-enron-corpus-edrm"),
     "expectedRows": {"train": 138147, "eval": 4321}},
)
EXPECTED_TOTAL_ROWS = {"train": 288147, "eval": 10321}


class WeftV2DietError(Exception):
    code = "WEFT_V2_DIET_ERROR"

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class SourceUnavailable(WeftV2DietError):
    code = "WEFT_V2_DIET_SOURCE_UNAVAILABLE"


class SourceUnreadable(WeftV2DietError):
    code = "WEFT_V2_DIET_SOURCE_UNREADABLE"


class MalformedPair(WeftV2DietError):
    code = "WEFT_V2_DIET_MALFORMED_PAIR"


class DuplicatePair(WeftV2DietError):
    code = "WEFT_V2_DIET_DUPLICATE_PAIR"


class CountMismatch(WeftV2DietError):
    code = "WEFT_V2_DIET_COUNT_MISMATCH"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SourceUnreadable(f"{path.name} is unreadable: {exc}")


def check_row(raw: bytes, label: str):
    """Validate one line against the trainer's load_pairs() contract."""
    try:
        row = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MalformedPair(f"{label}: not JSON: {exc}")
    missing = [key for key in REQUIRED_FIELDS if key not in row]
    if missing:
        raise MalformedPair(f"{label}: missing fields {missing}")
    themes = row["provenance"].get("themes") if isinstance(row["provenance"], dict) else None
    if not isinstance(themes, list) or len(themes) != 2:
        raise MalformedPair(f"{label}: provenance.themes must have two entries")
    if row["label"] not in ("positive", "negative"):
        raise MalformedPair(f"{label}: label must be positive or negative")
    return str(row["id"]), str(row.get("pairType", "unknown"))


def merge_side(side: str, out_path: Path) -> dict:
    tmp = out_path.with_name(out_path.name + f".tmp-{os.getpid()}")
    digest = hashlib.sha256()
    seen = set()
    merged_counts = Counter()
    sources = []
    try:
        with tmp.open("wb") as out:
            for spec in SOURCES:
                src_dir: Path = spec["dir"]
                path = src_dir / f"{side}.jsonl"
                receipt_path = src_dir / "receipt.json"
                if not path.is_file():
                    raise SourceUnavailable(f"{spec['name']}: pair file absent: {path}")
                if not receipt_path.is_file():
                    raise SourceUnavailable(f"{spec['name']}: receipt absent: {receipt_path}")
                receipt = load_json(receipt_path)
                counts = receipt.get("counts", {})
                expected_from_receipt = counts.get(side, counts.get("pairs", {}).get(side))
                if expected_from_receipt is None:
                    raise SourceUnreadable(f"{spec['name']}: receipt has no counts.{side}")

                src_digest = hashlib.sha256()
                src_bytes = 0
                src_counts = Counter()
                src_rows = 0
                with path.open("rb") as fh:
                    for lineno, raw in enumerate(fh, 1):
                        src_digest.update(raw)
                        src_bytes += len(raw)
                        line = raw.rstrip(b"\r\n")
                        if not line:
                            continue
                        row_id, pair_type = check_row(
                            line, f"{spec['name']}/{side}.jsonl:{lineno}")
                        if row_id in seen:
                            raise DuplicatePair(
                                f"{spec['name']}/{side}.jsonl:{lineno}: duplicate id {row_id}")
                        seen.add(row_id)
                        out.write(line + b"\n")
                        digest.update(line + b"\n")
                        src_counts[pair_type] += 1
                        src_rows += 1

                expected = spec["expectedRows"][side]
                if src_rows != expected:
                    raise CountMismatch(
                        f"{spec['name']}/{side}: {src_rows} rows, expected {expected}")
                if dict(src_counts) != expected_from_receipt:
                    raise CountMismatch(
                        f"{spec['name']}/{side}: pair-type counts {dict(src_counts)} "
                        f"disagree with receipt {expected_from_receipt}")
                recorded = receipt.get("files", {}).get(f"{side}.jsonl", {}).get("sha256")
                if recorded and recorded != src_digest.hexdigest():
                    raise CountMismatch(
                        f"{spec['name']}/{side}: sha256 disagrees with receipt")

                sources.append({
                    "name": spec["name"],
                    "dir": str(src_dir).replace("\\", "/"),
                    "receiptSha256": sha256_file(receipt_path),
                    "file": f"{side}.jsonl",
                    "sha256": src_digest.hexdigest(),
                    "bytes": src_bytes,
                    "rows": src_rows,
                    "byPairType": dict(sorted(src_counts.items())),
                })
                merged_counts.update(src_counts)

        total = sum(merged_counts.values())
        if total != EXPECTED_TOTAL_ROWS[side]:
            raise CountMismatch(f"merged {side}: {total} rows, expected {EXPECTED_TOTAL_ROWS[side]}")
        os.replace(tmp, out_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

    return {
        "sources": sources,
        "merged": {
            "rows": total,
            "byPairType": dict(sorted(merged_counts.items())),
            "bytes": out_path.stat().st_size,
            "sha256": digest.hexdigest(),
        },
    }


def write_receipt(out_dir: Path, payload: dict) -> None:
    path = out_dir / "receipt.json"
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    tmp.write_bytes(json.dumps(payload, indent=2).encode("utf-8"))
    os.replace(tmp, path)


def run(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    train = merge_side("train", out_dir / "train.jsonl")
    evaluation = merge_side("eval", out_dir / "eval.jsonl")
    receipt = {
        "kind": "weft-v2-diet-v1",
        "schemaVersion": 1,
        "seed": SEED,
        "mergeRule": ("SE rows first, then Enron rows, each in source file order; "
                      "raw JSONL lines copied unchanged; no resampling, rebalancing "
                      "or dropping; train rows only from train.jsonl, eval rows only "
                      "from eval.jsonl; the merge is deterministic regardless of seed"),
        "trainerContract": {
            "consumer": "scripts/train-weft-specialist.py load_pairs()",
            "requiredFields": ["id", "textA", "textB", "label", "provenance.themes[2]"],
            "optionalFields": ["pairType"],
            "labelMapping": "label == 'positive' -> 1.0, otherwise 0.0",
            "trainFile": "train.jsonl",
            "receiptConvention": "receipt.json beside train.jsonl; the trainer records its digest",
        },
        "sources": train["sources"] + [
            {**item, "side": "eval"} for item in evaluation["sources"]],
        "merged": {"train": train["merged"], "eval": evaluation["merged"]},
        "gates": {
            "perSourceCountsMatchReceipts": True,
            "mergedTotalsExact": True,
            "idsUniquePerSide": True,
            "rowContentUnchanged": "raw JSONL line copy",
            "lineEndings": "LF (emitted with \\n)",
        },
    }
    write_receipt(out_dir, receipt)
    return receipt


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Merge SE + Enron pairs into the Weft v2 diet")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)
    try:
        receipt = run(Path(args.out))
        print(json.dumps({
            "out": args.out,
            "train": receipt["merged"]["train"],
            "eval": receipt["merged"]["eval"],
        }))
        return 0
    except WeftV2DietError as exc:
        print(json.dumps({"error": exc.code, "detail": exc.detail}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
