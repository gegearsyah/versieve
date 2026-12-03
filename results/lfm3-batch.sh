#!/bin/bash
# Detached lfm3-tuned batch: resume-safe, logs free RAM, survives Claude Code restarts.
cd "C:/Users/GEYE ARDIANSYAH/Downloads/Innovation Hub/matilda-portable" || exit 1

# RAM recorder, every 5 minutes, dies with this script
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
  if [ ! -f $D/benchmark-receipt.json ]; then
    echo "=== EVAL lfm3-tuned $A $(date +%H:%M:%S) ===" >> results/se-bench.log
    KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=D:/rtio-tf5-site C:/Python312/python.exe -u scripts/run-weft-se-benchmark.py --mode eval --model lfm3 --arm $A --adapter-dir $D/adapter --eval-questions results/weft-se-evalq-sqa/eval-questions.jsonl --out $D --seed 20261130 >> results/se-bench.log 2>&1 || echo "EVAL FAILED lfm3-tuned $A" >> results/se-bench.log
  fi
done
kill $SAMPLER 2>/dev/null
echo "=== LFM3-TUNED BATCH COMPLETE $(date +%H:%M:%S) ===" >> results/se-bench.log
