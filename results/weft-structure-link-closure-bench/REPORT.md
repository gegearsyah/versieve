# Structure-link closure bench (CUAD)

CPU only, encoder `sentence-transformers/all-MiniLM-L6-v2`, dataset SHA-256 `ed0b77d85bdf4014d7495800e8e4a70565b48ee6f8a2e5dca9cf8655dbf10eae`.
Passages: 22914 from 510 contracts. Query set: odd-index contracts, 2139 queries, same for every arm.
B5/B4 engine retrieval returns 4 ids including the query, which is removed before scoring, so B4/B5 score over at most 3 slots while B1/B2/B3 score over 4.

## Default thresholds (tauPivot 0.6, tauLatch 0.34, tauCore 0.56)

| Arm | Clusters | Mean size | Max size | Mean largest-cluster share | Recall@4 | Queries | Build s |
|---|---|---|---|---|---|---|---|
| B1_flat | n/a | n/a | n/a | n/a | 0.2846 | 2139 | 3.9 |
| B2_bm25 | n/a | n/a | n/a | n/a | 0.3631 | 2139 | 2.3 |
| B3_average_linkage | 357 | 31.09 | 306 | 0.9344 | 0.3896 | 2139 | 4.1 |
| B4_strict_only | 2867 | 3.87 | 24 | 0.4304 | 0.1572 | 2139 | 12.7 |
| B5_strict_plus_links | 2864 | 3.88 | 24 | 0.4304 | 0.1572 | 2139 | 14.0 |

## Percentile thresholds (tauPivot = tauCore = 0.9287, tauLatch = 0.5293)

| Arm | Clusters | Mean size | Max size | Mean largest-cluster share | Recall@4 | Queries | Build s |
|---|---|---|---|---|---|---|---|
| B1_flat | n/a | n/a | n/a | n/a | 0.2846 | 2139 | 3.9 |
| B2_bm25 | n/a | n/a | n/a | n/a | 0.3631 | 2139 | 2.3 |
| B3_average_linkage | 357 | 31.09 | 306 | 0.9344 | 0.3896 | 2139 | 4.1 |
| B4_strict_only | 10149 | 1.09 | 24 | 0.1508 | 0.2508 | 2139 | 2.4 |
| B5_strict_plus_links | 10149 | 1.09 | 24 | 0.1508 | 0.2508 | 2139 | 3.2 |

## What the numbers show

1. Paired recall@4, B5 minus B4: +0.0000 [+0.0000, +0.0000] at default and +0.0000 [+0.0000, +0.0000] at the percentile set.
2. Mean recall@4 at default: B1 0.2846, B2 0.3631, B3 0.3896, B4 0.1572, B5 0.1572.
3. B5 minus B3 at default is -0.2325; B5 minus B1 is -0.1274.
4. Over-merge at default: B5 has 2864 clusters, max size 24, mean largest-cluster share 0.4304; B4 has 2867 clusters, max size 24, share 0.4304.
5. Build seconds at default: B1 3.9, B2 2.3, B3 4.1, B4 12.7, B5 14.0; embedding 804.0.

## Diagnosis

Engine guard confirmed by reading lines 954-965: with `hubClearanceMargin = -1` the veto `nb.score > sw + 1` can never hold (scores are at most 1, `sw` at least 0), so the external-hub test always passes.
Over-merge and recall are over all 510 contracts; the query set is the same 2,139 odd-contract queries. `unitsMoved` compares passage membership against the no-provenance run at the same setting. The table reports the links (provenance) run; all twelve runs are in `diagnosis.json`.

| Setting | Clusters | Mean size | Recall@4 | unitsMoved |
|---|---|---|---|---|
| S1 | 4671 | 4.91 | 0.1572 | 94 |
| S2 | 4323 | 5.30 | 0.1519 | 4039 |
| S3 | 4416 | 5.19 | 0.1450 | 207 |
| S4 | 4647 | 4.93 | 0.1572 | 228 |
| S5 | 3794 | 6.04 | 0.1567 | 255 |
| S6 | 3023 | 7.58 | 0.1203 | 13237 |

1. At S1 provenance moved 94 of 22914 passages and recall@4 changed by +0.0000 against strict.
2. Switching clearance off (S2) moved 4039 passages (recall -0.0059); raising the cap to 128 (S3) moved 207 (recall -0.0011).
3. A 0.45 witness bar (S4) moved 228 (recall +0.0000); a 0.45 trigger with a 0.45 witness bar (S5) moved 255 (recall +0.0000); all relaxed (S6) moved 13237 (recall -0.0254).
4. A = 298579 same-contract pairs score at least 0.56; 22 of 510 contracts contain a hub, 488 contain none, with 42 hub passages in total.
5. The condition blocking the most provenance merges is all three together, because relaxing it moved the most passages of the five relaxations.
