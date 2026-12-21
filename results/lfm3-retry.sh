#!/bin/bash
# Crash-tolerant lfm3-tuned batch. The LFM3 custom code creeps VRAM slowly under
# transformers 5.24 cache-off generation; empty_cache does not release whatever
# it retains, so long evals eventually OOM (weft died at question 431 twice).
# A fresh process recovers it, and the resume-safe runner reuses flushed
# predictions, so each crash costs only a model reload (~3 min). Greedy decode
# is deterministic: answers are token-identical across restart boundaries.
cd "C:/Users/GEYE ARDIANSYAH/Downloads/Innovation Hub/matilda-portable" || exit 1

(while true; do
  FREE=$(powershell -NoProfile -Command '[math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB,1)')
  echo "$(date +%H:%M:%S) freeGB: $FREE" >> results/se-bench-memory.log
  sleep 300
done) &
SAMPLER=$!

for A in weft random theme-control; do
  D=results/weft-se-bench-sqa/lfm3-$A
  if [ ! -f $D/finetune-receipt.json ]; then
    echo "=== TRAIN lfm3-tuned $A $(date +%H:%M:%S) ===" >> results/se-bench.log
    KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=D:/rtio-tf5-site C:/Python312/python.exe -u scripts/run-weft-se-benchmark.py --mode train --model lfm3 --arm $A --docs results/weft-se-assembly-sqa-t090/$A-documents.jsonl --adapter-dir $D/adapter --out $D --epochs 1 --seed 20261130 >> results/se-bench.log 2>&1 || echo "TRAIN FAILED lfm3-tuned $A" >> results/se-bench.log
  fi
  N=0
  until [ -f $D/benchmark-receipt.json ] || [ $N -ge 12 ]; do
    N=$((N+1))
    echo "=== EVAL lfm3-tuned $A attempt $N ($(wc -l < $D/predictions.jsonl 2>/dev/null || echo 0) answered) $(date +%H:%M:%S) ===" >> results/se-bench.log
    KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=D:/rtio-tf5-site C:/Python312/python.exe -u scripts/run-weft-se-benchmark.py --mode eval --model lfm3 --arm $A --adapter-dir $D/adapter --eval-questions results/weft-se-evalq-sqa/eval-questions.jsonl --out $D --seed 20261130 >> results/se-bench.log 2>&1 || echo "EVAL CRASH lfm3-tuned $A attempt $N (resumable)" >> results/se-bench.log
    sleep 10
  done
  [ -f $D/benchmark-receipt.json ] || echo "EVAL STUCK lfm3-tuned $A after $N attempts, needs human" >> results/se-bench.log
done
kill $SAMPLER 2>/dev/null
echo "=== LFM3-TUNED RETRY BATCH COMPLETE $(date +%H:%M:%S) ===" >> results/se-bench.log
