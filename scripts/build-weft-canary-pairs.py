#!/usr/bin/env python3
"""Build never-trained canary eval sets for the Weft v2 zero-shot matrix.

Downloads the PAWS-X English test split and the MTEB TwitterSemEval2015 pair
classification test split from Hugging Face and writes them in the matrix eval
JSONL format (textA, textB, label, pairType). Both are paraphrase-pair
benchmarks with published all-MiniLM-L6-v2 scores, so they double as a check
on our scorer. Output goes to a fresh directory outside the repo.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import urllib.request
from pathlib import Path

SOURCES = {
    "pawsx_en": {
        "url": "https://huggingface.co/datasets/google-research-datasets/paws-x/resolve/main/en/test-00000-of-00001.parquet",
        "license": "Google PAWS: freely usable (see LICENSE in google-research-datasets/paws)",
        "out": "pawsx-en-test.jsonl",
        "posType": "pawsx-paraphrase-positive",
        "negType": "pawsx-wordswap-negative",
    },
    "twitter_semeval2015": {
        "url": "https://huggingface.co/datasets/mteb/twittersemeval2015-pairclassification/resolve/main/data/test-00000-of-00001.parquet",
        "license": "not specified in the MTEB dataset card",
        "out": "twitter-semeval2015-test.jsonl",
        "posType": "twitter-paraphrase-positive",
        "negType": "twitter-nonparaphrase-negative",
    },
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Build PAWS-X and TwitterSemEval2015 canary eval sets")
    ap.add_argument("--out-dir", type=Path, default=Path("D:/weft-v2-corpora/canaries"))
    ap.add_argument("--receipt", type=Path, default=Path("results/weft-v2-canaries/receipt.json"))
    args = ap.parse_args()

    import pyarrow.parquet as pq

    args.out_dir.mkdir(parents=True, exist_ok=True)
    receipt: dict = {"kind": "weft-v2-canary-pairs-v1", "sources": {}}
    for key, src in SOURCES.items():
        raw_path = args.out_dir / f"{key}.parquet"
        if not raw_path.is_file():
            req = urllib.request.Request(src["url"], headers={"User-Agent": "WeftV2-CanaryStager/1.0"})
            with urllib.request.urlopen(req, timeout=300) as resp:
                raw_path.write_bytes(resp.read())
        raw = raw_path.read_bytes()
        table = pq.read_table(io.BytesIO(raw))
        cols = set(table.column_names)
        label_col = "label" if "label" in cols else "labels"
        if not {"sentence1", "sentence2", label_col} <= cols:
            print(json.dumps({"error": "SCHEMA", "key": key, "columns": sorted(cols)}), file=sys.stderr)
            return 2
        s1s, s2s, labels_flat = table["sentence1"].to_pylist(), table["sentence2"].to_pylist(), table[label_col].to_pylist()
        if len(s1s) == 1 and isinstance(s1s[0], list):  # MTEB packs the whole split as one row of lists
            s1s, s2s, labels_flat = s1s[0], s2s[0], labels_flat[0]
        labels_flat = [int(lab[0]) if isinstance(lab, list) else int(lab) for lab in labels_flat]
        out_path = args.out_dir / src["out"]
        counts = {src["posType"]: 0, src["negType"]: 0}
        with out_path.open("w", encoding="utf-8", newline="\n") as fh:
            for i, (s1, s2, positive) in enumerate(zip(s1s, s2s, (lab == 1 for lab in labels_flat))):
                pt = src["posType"] if positive else src["negType"]
                counts[pt] += 1
                fh.write(json.dumps({
                    "id": f"{key}-{i}",
                    "label": "positive" if positive else "negative",
                    "pairType": pt,
                    "provenance": {"source": key, "ring": 0 if positive else 3, "themes": [key, key]},
                    "textA": str(s1),
                    "textB": str(s2),
                }, ensure_ascii=False) + "\n")
        receipt["sources"][key] = {
            "url": src["url"],
            "license": src["license"],
            "parquetSha256": sha256_bytes(raw),
            "out": str(out_path),
            "outSha256": sha256_bytes(out_path.read_bytes()),
            "rows": sum(counts.values()),
            "byPairType": counts,
        }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "ok", **{k: v["rows"] for k, v in receipt["sources"].items()}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
