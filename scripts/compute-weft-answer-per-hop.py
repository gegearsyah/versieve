#!/usr/bin/env python3
"""Per-hop answer statistics for one MuSiQue answer scores jsonl file.

Reads scores-musique-answer-q2417.jsonl (one row per question: hops plus per-arm
exactMatch, f1, answerInContext and contextTokens) and writes the per-hop JSON
claimed in the paper, using the benchmark's paired bootstrap.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH_PATH = ROOT / "scripts" / "run-weft-openpool-ringwalk-bench.py"
ARMS = ("noContext", "flatCosine", "ringWalk")


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser(description="Per-hop answer stats for a scores jsonl file")
    ap.add_argument("scores", type=Path)
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()

    rows = [
        json.loads(line)
        for line in args.scores.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    bench = load_module("weft_openpool", BENCH_PATH)

    def section(subset: list[dict]) -> dict:
        arms = {}
        for arm in ARMS:
            em = np.array([r["arms"][arm]["exactMatch"] for r in subset], dtype=np.float64)
            f1 = np.array([r["arms"][arm]["f1"] for r in subset], dtype=np.float64)
            ctx = np.array([r["arms"][arm]["contextTokens"] for r in subset], dtype=np.float64)
            in_ctx = np.array(
                [1.0 if r["arms"][arm]["answerInContext"] else 0.0 for r in subset],
                dtype=np.float64,
            )
            arms[arm] = {
                "exactMatch": round(float(em.mean()), 6),
                "f1": round(float(f1.mean()), 6),
                "answerInContextRate": round(float(in_ctx.mean()), 6),
                "meanContextTokens": round(float(ctx.mean()), 2),
            }
        paired = {}
        for key in ("exactMatch", "f1"):
            ring = np.array([r["arms"]["ringWalk"][key] for r in subset], dtype=np.float64)
            flat = np.array([r["arms"]["flatCosine"][key] for r in subset], dtype=np.float64)
            paired[key] = bench.paired_bootstrap_ci(ring - flat, seed=args.seed)
        return {"n": len(subset), "arms": arms, "ringWalkMinusFlat": paired}

    by_hop: dict[int, list[dict]] = {}
    for row in rows:
        by_hop.setdefault(int(row["hops"]), []).append(row)

    payload = {
        "kind": "weft-musique-answer-bench-per-hop",
        "source": args.scores.name,
        "sampleSeed": args.seed,
        "all": section(rows),
        "perHop": {str(h): section(by_hop[h]) for h in sorted(by_hop)},
    }
    out_path = args.scores.with_name(f"per-hop-{args.scores.stem[len('scores-'):]}.json")
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out_path).replace("\\", "/"), "n": len(rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
