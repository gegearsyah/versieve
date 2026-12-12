# Structure-link closure bench (PEP documents)

CPU only, encoder `sentence-transformers/all-MiniLM-L6-v2`, corpus receipt SHA-256 `4dcded881028839dda5d3dcef60a60e866b1db60340760246f251395cd37a4de`.
Sections: 13893 from 745 PEPs. Query set: odd-index PEPs, 1928 queries, same for every arm.
B5/B4 engine retrieval returns 4 ids including the query, which is removed before scoring, so B4/B5 score over at most 3 slots while B1/B2/B3 score over 4.

## Default thresholds (tauPivot 0.6, tauLatch 0.34, tauCore 0.56)

| Arm | Clusters | Mean size | Max size | Mean largest-cluster share | Recall@4 | Queries | Build s |
|---|---|---|---|---|---|---|---|
| B1_flat | n/a | n/a | n/a | n/a | 0.0173 | 1928 | 2.4 |
| B2_bm25 | n/a | n/a | n/a | n/a | 0.0158 | 1928 | 2.4 |
| B3_average_linkage | 6793 | 1.06 | 11 | 0.1124 | 0.0172 | 1928 | 5.4 |
| B4_strict_only | 3002 | 2.39 | 24 | 0.3186 | 0.0122 | 1928 | 13.6 |
| B5_strict_plus_links | 3002 | 2.39 | 24 | 0.3186 | 0.0122 | 1928 | 13.2 |

## Percentile thresholds (tauPivot = tauCore = 1.0000, tauLatch = 0.5700)

| Arm | Clusters | Mean size | Max size | Mean largest-cluster share | Recall@4 | Queries | Build s |
|---|---|---|---|---|---|---|---|
| B1_flat | n/a | n/a | n/a | n/a | 0.0173 | 1928 | 2.4 |
| B2_bm25 | n/a | n/a | n/a | n/a | 0.0158 | 1928 | 2.4 |
| B3_average_linkage | 6793 | 1.06 | 11 | 0.1124 | 0.0172 | 1928 | 5.4 |
| B4_strict_only | 6886 | 1.04 | 8 | 0.0853 | 0.0137 | 1928 | 1.7 |
| B5_strict_plus_links | 6886 | 1.04 | 8 | 0.0853 | 0.0137 | 1928 | 1.7 |

## What the numbers show

Decision rule (issue #100) outcome: Ring is a forum feature: B5 equals B4.

1. Paired recall@4, B5 minus B4: +0.0000 [+0.0000, +0.0000] at default and +0.0000 [+0.0000, +0.0000] at the percentile set.
2. Mean recall@4 at default: B1 0.0173, B2 0.0158, B3 0.0172, B4 0.0122, B5 0.0122.
3. B5 minus B3 at default is -0.0050; B5 minus B1 is -0.0050.
4. Over-merge at default: B5 has 3002 clusters, max size 24, mean largest-cluster share 0.3186; B4 has 3002 clusters, max size 24, share 0.3186.
5. Build seconds at default: B1 2.4, B2 2.4, B3 5.4, B4 13.6, B5 13.2; embedding 904.7.
