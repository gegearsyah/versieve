# Weft open-pool strong zero-training baselines (MuSiQue, issue #101 step 2)

- **Receipt SHA-256**: `5a147d8b14e3397041508397cdce4be926199b001ec182641e5ab61c4beba28b`
- **Questions**: `2417`, **passages**: `21100`
- **CPU-only / zero training / zero raw text**: `cudaAvailable=False`, `zeroTextInReceipt=True`
- **Metric**: `all_hops@10` = all supporting passages in the top 10; `Rec@10` = support recall at 10

| Arm | Flat `all_hops@10` | `+Ring Walk` `all_hops@10` | Walk - Flat (95% CI) | Flat `Rec@10` | `+RW Rec@10` | Seconds |
|---|---:|---:|---|---:|---:|---:|
| `bm25_okapi` | 0.1324 | 0.2482 | +0.1158 `[+0.1001, +0.1312]` | 0.4871 | 0.5448 | 44.7 |
| `bm25_rm3` | 0.1812 | 0.1928 | +0.0116 `[-0.0033, +0.0265]` | 0.4706 | 0.4320 | 48.6 |
| `cross_encoder` | 0.2660 | 0.3558 | +0.0898 `[+0.0728, +0.1067]` | 0.6197 | 0.6496 | 18101.0 |

Cross-encoder: `cross-encoder/ms-marco-MiniLM-L-6-v2`, pool = union of top 100 BM25 and top 100 `sentence-transformers/all-MiniLM-L6-v2` candidates, mean candidate count 179.6, max length 256, batch 64.
