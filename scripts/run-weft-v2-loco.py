#!/usr/bin/env python3
"""Leave-one-corpus-out folds for Weft v2.

For each fold: train the generalist with one domain excluded from train and val
(threshold picked only from the kept domains), score all four matrix cells with
that fold's model, then drop the fold's 15 GB feature cache.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDS = ("enron-edrm", "se-sqa", "ubuntu-irc", "synthetic-v5")
CACHE_ROOT = Path("D:/weft-v2-corpora/loco-cache")
BASE_RECEIPT = ROOT / "results" / "weft-v2-zeroshot-matrix" / "receipt.json"
CANARIES = Path("D:/weft-v2-corpora/canaries")
CANARY_ARGS = [
    part
    for flag, name in (("--pawsx-eval", "pawsx-en-test.jsonl"), ("--twitter-eval", "twitter-semeval2015-test.jsonl"))
    if (CANARIES / name).is_file()
    for part in (flag, str(CANARIES / name))
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Leave-one-corpus-out folds for Weft v2")
    ap.add_argument("--folds", nargs="+", default=list(FOLDS), choices=FOLDS)
    ap.add_argument("--num-threads", type=int, default=4)
    args = ap.parse_args()

    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": str(args.num_threads)}
    threads = ["--num-threads", str(args.num_threads)]
    for fold in args.folds:
        cache = CACHE_ROOT / fold
        model_dir = ROOT / "models" / "weft-v2-loco" / fold
        out_dir = ROOT / "results" / "weft-v2-loco" / fold
        subprocess.run(
            [
                sys.executable, "scripts/train-weft-v2-generalist.py", "--mode", "train",
                "--exclude-domain", fold, "--cache-dir", str(cache),
                "--out-model-dir", str(model_dir), "--receipt-out", str(out_dir / "training-receipt.json"),
                *threads,
            ],
            cwd=ROOT, env=env, check=True,
        )
        shutil.rmtree(cache, ignore_errors=True)  # 15 GB per fold, never reused
        subprocess.run(
            [
                sys.executable, "scripts/run-weft-v2-zeroshot-matrix.py", "--mode", "run",
                "--weft-v2-model-dir", str(model_dir), "--merge-existing", str(BASE_RECEIPT),
                "--out", str(out_dir / "matrix-receipt.json"), *threads,
                *CANARY_ARGS,
            ],
            cwd=ROOT, env=env, check=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
