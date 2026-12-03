#!/bin/bash
# Redo queue after the weft eval OOM crash: run the weft eval first, then chain
# the resume-safe batch (it skips any stage whose receipt already exists).
cd "C:/Users/GEYE ARDIANSYAH/Downloads/Innovation Hub/matilda-portable" || exit 1

D=results/weft-se-bench-sqa/lfm3-weft
if [ ! -f $D/benchmark-receipt.json ]; then
  echo "=== EVAL lfm3-tuned weft redo $(date +%H:%M:%S) ===" >> results/se-bench.log
  KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=D:/rtio-tf5-site C:/Python312/python.exe -u scripts/run-weft-se-benchmark.py --mode eval --model lfm3 --arm weft --adapter-dir $D/adapter --eval-questions results/weft-se-evalq-sqa/eval-questions.jsonl --out $D --seed 20261130 >> results/se-bench.log 2>&1 || echo "EVAL FAILED lfm3-tuned weft redo" >> results/se-bench.log
fi

bash results/lfm3-batch.sh
