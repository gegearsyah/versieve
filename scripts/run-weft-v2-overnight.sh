#!/usr/bin/env bash
# Overnight queue: everything CPU-heavy runs one job at a time (two at once
# exhausted commit memory). Waits for the running fold driver, then:
#   1. Enron + Ubuntu IRC folds
#   2. "answers" variant A (SE accepted-answer pairs) and B (A + SWE-bench train)
#   3. Matrix rescoring of the current Weft v2 with canaries + overlap buckets
# Each step logs to results/weft-v2-loco/ and continues on failure.
set -u
cd "/c/Users/GEYE ARDIANSYAH/Downloads/Innovation Hub/matilda-portable" || exit 1
L=results/weft-v2-loco
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=4
CAN="--pawsx-eval D:/weft-v2-corpora/canaries/pawsx-en-test.jsonl --twitter-eval D:/weft-v2-corpora/canaries/twitter-semeval2015-test.jsonl"
A=D:/weft-v2-corpora/answers

while powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ForEach-Object { \$_.CommandLine }" | grep -q 'run-weft-v2-loco.py'; do sleep 60; done

python scripts/run-weft-v2-loco.py --folds enron-edrm ubuntu-irc --num-threads 4 > $L/run-a.log 2>&1 || echo "folds A failed" >> $L/overnight-status.log

train_variant () {  # name, extra train files..., val files appended
  name=$1; shift
  python scripts/train-weft-v2-generalist.py --mode train --num-threads 4 \
    --extra-train "$@" \
    --val-files results/weft-training-pairs-fullscale-live-v5/eval.jsonl D:/weft-v2-corpora/weft-v2-ring-diet/eval.jsonl $A/$name-val.jsonl \
    --cache-dir D:/weft-v2-corpora/loco-cache/$name \
    --out-model-dir models/weft-v2-loco/$name --receipt-out $L/$name/training-receipt.json \
    > $L/$name-train.log 2>&1 || { echo "$name train failed" >> $L/overnight-status.log; return 1; }
  rm -rf D:/weft-v2-corpora/loco-cache/$name
  python scripts/run-weft-v2-zeroshot-matrix.py --mode run --num-threads 4 --weft-v2-model-dir models/weft-v2-loco/$name \
    --out $L/$name/matrix-receipt.json $CAN > $L/$name-matrix.log 2>&1 || echo "$name matrix failed" >> $L/overnight-status.log
}
cp $A/se-answers-val.jsonl $A/answers-se-val.jsonl
cp $A/se-answers-val.jsonl $A/answers-se+swebench-val.jsonl
cat $A/swebench-answers-val.jsonl >> $A/answers-se+swebench-val.jsonl
train_variant answers-se $A/se-answers-train.jsonl
train_variant answers-se+swebench $A/se-answers-train.jsonl $A/swebench-answers-train.jsonl

python scripts/run-weft-v2-zeroshot-matrix.py --mode run --num-threads 4 --weft-v2-model-dir models/weft-v2-generalist \
  --out results/weft-v2-zeroshot-matrix/receipt.json $CAN > $L/v2-matrix-canaries.log 2>&1 || echo "v2 matrix failed" >> $L/overnight-status.log
echo "queue done $(date)" >> $L/overnight-status.log
