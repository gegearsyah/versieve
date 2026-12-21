# Weft v2: Ring Order against Plain Packing on Automatic Clusters, Paired Bootstrap

- **Encoder:** `sentence-transformers/all-MiniLM-L6-v2` (CPU-only)
- **Elapsed:** `11.55s`
- **Bootstrap:** `10000` paired resamples of queries, seed `20261203`, 95% percentile interval of centre minus arm
- **Same run as** `results/weft-pivot-closure-layout-bench/REPORT.md`; the point estimates below are identical.
- **Ubuntu IRC:** 296 queries, `lowOverlap` subset 248 (from the layout bench).
- **Stack Exchange SQA:** 865 queries; this bench composes no `lowOverlap` indicator, so only all-queries differences exist; the SE layout-table metric is any-answer recall (the closing-fix metric exists only on Ubuntu IRC).

| Corpus | k | Subset | Arm | Recall | Paired diff vs centre | 95% CI |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| Ubuntu IRC (closing fix) | k=4 | all queries | centre | 0.256757 | baseline (centre) | - |
| Ubuntu IRC (closing fix) | k=4 | all queries | pivot_first | 0.114865 | 0.141892 | [0.101351, 0.182432] |
| Ubuntu IRC (closing fix) | k=4 | all queries | chronological | 0.104730 | 0.152027 | [0.111486, 0.195946] |
| Ubuntu IRC (closing fix) | k=4 | all queries | random_s1 | 0.239865 | 0.016892 | [-0.020270, 0.054054] |
| Ubuntu IRC (closing fix) | k=4 | all queries | random_s2 | 0.155405 | 0.101351 | [0.057432, 0.145270] |
| Ubuntu IRC (closing fix) | k=4 | all queries | random_s3 | 0.206081 | 0.050676 | [0.013514, 0.087838] |
| Ubuntu IRC (closing fix) | k=4 | low overlap | centre | 0.233871 | baseline (centre) | - |
| Ubuntu IRC (closing fix) | k=4 | low overlap | pivot_first | 0.096774 | 0.137097 | [0.096774, 0.185484] |
| Ubuntu IRC (closing fix) | k=4 | low overlap | chronological | 0.084677 | 0.149194 | [0.104839, 0.197581] |
| Ubuntu IRC (closing fix) | k=4 | low overlap | random_s1 | 0.213710 | 0.020161 | [-0.024194, 0.060484] |
| Ubuntu IRC (closing fix) | k=4 | low overlap | random_s2 | 0.129032 | 0.104839 | [0.056452, 0.153226] |
| Ubuntu IRC (closing fix) | k=4 | low overlap | random_s3 | 0.177419 | 0.056452 | [0.016129, 0.096774] |

| Ubuntu IRC (closing fix) | k=6 | all queries | centre | 0.293919 | baseline (centre) | - |
| Ubuntu IRC (closing fix) | k=6 | all queries | pivot_first | 0.182432 | 0.111486 | [0.074324, 0.152027] |
| Ubuntu IRC (closing fix) | k=6 | all queries | chronological | 0.179054 | 0.114865 | [0.074324, 0.155405] |
| Ubuntu IRC (closing fix) | k=6 | all queries | random_s1 | 0.290541 | 0.003378 | [-0.033784, 0.037162] |
| Ubuntu IRC (closing fix) | k=6 | all queries | random_s2 | 0.260135 | 0.033784 | [-0.006757, 0.074324] |
| Ubuntu IRC (closing fix) | k=6 | all queries | random_s3 | 0.270270 | 0.023649 | [-0.010135, 0.057432] |
| Ubuntu IRC (closing fix) | k=6 | low overlap | centre | 0.258065 | baseline (centre) | - |
| Ubuntu IRC (closing fix) | k=6 | low overlap | pivot_first | 0.141129 | 0.116935 | [0.076613, 0.161290] |
| Ubuntu IRC (closing fix) | k=6 | low overlap | chronological | 0.141129 | 0.116935 | [0.072581, 0.161290] |
| Ubuntu IRC (closing fix) | k=6 | low overlap | random_s1 | 0.250000 | 0.008065 | [-0.032258, 0.048387] |
| Ubuntu IRC (closing fix) | k=6 | low overlap | random_s2 | 0.213710 | 0.044355 | [0.000000, 0.088710] |
| Ubuntu IRC (closing fix) | k=6 | low overlap | random_s3 | 0.225806 | 0.032258 | [-0.008065, 0.072581] |

| Stack Exchange SQA (any answer) | k=4 | all queries | centre | 0.924855 | baseline (centre) | - |
| Stack Exchange SQA (any answer) | k=4 | all queries | pivot_first | 0.726012 | 0.198844 | [0.172254, 0.226590] |
| Stack Exchange SQA (any answer) | k=4 | all queries | chronological | 0.885549 | 0.039306 | [0.024277, 0.054335] |
| Stack Exchange SQA (any answer) | k=4 | all queries | random_s1 | 0.804624 | 0.120231 | [0.098266, 0.142197] |
| Stack Exchange SQA (any answer) | k=4 | all queries | random_s2 | 0.877457 | 0.047399 | [0.032370, 0.063584] |
| Stack Exchange SQA (any answer) | k=4 | all queries | random_s3 | 0.810405 | 0.114451 | [0.093642, 0.136416] |

| Stack Exchange SQA (any answer) | k=6 | all queries | centre | 0.936416 | baseline (centre) | - |
| Stack Exchange SQA (any answer) | k=6 | all queries | pivot_first | 0.904046 | 0.032370 | [0.019653, 0.046243] |
| Stack Exchange SQA (any answer) | k=6 | all queries | chronological | 0.937572 | -0.001156 | [-0.005780, 0.003468] |
| Stack Exchange SQA (any answer) | k=6 | all queries | random_s1 | 0.922543 | 0.013873 | [0.004624, 0.024277] |
| Stack Exchange SQA (any answer) | k=6 | all queries | random_s2 | 0.936416 | 0.000000 | [-0.005780, 0.005780] |
| Stack Exchange SQA (any answer) | k=6 | all queries | random_s3 | 0.923699 | 0.012717 | [0.004624, 0.021965] |

