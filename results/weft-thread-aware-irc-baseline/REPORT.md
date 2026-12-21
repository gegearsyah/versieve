# Weft v2: Thread-Aware Baseline against the Automatic Ring on Ubuntu IRC

- **Encoder:** `sentence-transformers/all-MiniLM-L6-v2` (CPU-only)
- **Elapsed:** `10.33s`
- **Reply-chain pairs given to both arms:** `28012`
- **Baseline arm:** `thread_chain_seed_expand` — flat frozen cosine ranks the units, the walk starts from the top hit, remaining places filled by reply-chain expansion from that hit, then dense rank order.
- **Reproduction check against** `results/weft-pivot-closure-bench/receipt.json`: k=4=True, k=6=True
- **Bootstrap:** `10000` paired resamples of queries, seed `20261203`, 95% percentile interval of ring minus baseline.

## Recall (296 queries; low-overlap subset in parentheses)

| Arm | Fix@4 | Complete (X+A')@4 | Low-Ov Fix@4 | Low-Ov Complete@4 | Fix@6 | Complete@6 | Low-Ov Fix@6 | Low-Ov Complete@6 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| thread_chain_seed_expand | 0.1791 (0.1734) | 0.1149 (0.1169) | 0.1734 | 0.1169 | 0.2872 (0.2702) | 0.2095 (0.1976) | 0.2702 | 0.1976 |
| pivot_witnessed_concentric_rings | 0.2568 (0.2339) | 0.1318 (0.1129) | 0.2339 | 0.1129 | 0.2939 (0.2581) | 0.1858 (0.1573) | 0.2581 | 0.1573 |

## Paired bootstrap, ring minus baseline (95% interval)

| Metric | k | Subset | Baseline recall | Mean delta | 95% CI | Excludes zero |
| :--- | :--- | :--- | ---: | ---: | :--- | :---: |
| closingFixRecall | k=4 | all queries | 0.179054 | 0.077703 | [0.023649, 0.131757] | True |
| closingFixRecall | k=4 | low overlap | 0.173387 | 0.060484 | [0.000000, 0.120968] | False |
| completePairPivotPlusFixRecall | k=4 | all queries | 0.114865 | 0.016892 | [-0.027027, 0.060811] | False |
| completePairPivotPlusFixRecall | k=4 | low overlap | 0.116935 | -0.004032 | [-0.052419, 0.040323] | False |
| lowOverlapClosingFixRecall | k=4 | low overlap | 0.173387 | 0.060484 | [0.000000, 0.120968] | False |
| lowOverlapCompletePairRecall | k=4 | low overlap | 0.116935 | -0.004032 | [-0.052419, 0.040323] | False |
| closingFixRecall | k=6 | all queries | 0.287162 | 0.006757 | [-0.050676, 0.064189] | False |
| closingFixRecall | k=6 | low overlap | 0.270161 | -0.012097 | [-0.072581, 0.052419] | False |
| completePairPivotPlusFixRecall | k=6 | all queries | 0.209459 | -0.023649 | [-0.074324, 0.027027] | False |
| completePairPivotPlusFixRecall | k=6 | low overlap | 0.197581 | -0.040323 | [-0.092742, 0.012198] | False |
| lowOverlapClosingFixRecall | k=6 | low overlap | 0.270161 | -0.012097 | [-0.072581, 0.052419] | False |
| lowOverlapCompletePairRecall | k=6 | low overlap | 0.197581 | -0.040323 | [-0.092742, 0.012198] | False |
