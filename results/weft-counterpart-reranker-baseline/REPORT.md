# Counterpart-retrieval cross-encoder re-ranker baseline

Spec: gegearsyah/versieve#101, Baselines step 2. Zero-shot, no training.

- Candidate pool per query: top 100 frozen `sentence-transformers/all-MiniLM-L6-v2` cosine union top 100 Okapi BM25 (k1 1.5, b 0.75), at most 200 units.
- Re-ranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`, CPU, max length 256, batch 64, 4 torch threads.
- Wall clock: 6379.99 s.

## Stack Exchange SQA (865 questions, 7447 units)

| Arm | Any-Answer Recall@4 | Any-Answer Recall@6 |
| --- | --- | --- |
| Cross-encoder re-ranker | 0.3838 | 0.4324 |
| Ring (paper row) | 0.9249 | 0.9364 |

Candidate count per question: min 144, median 175, max 197. Re-rank time 5881.39 s.

## Ubuntu IRC (296 queries, 248 with Jaccard below 0.10)

| Arm | Closing-Fix Recall@4 | Closing-Fix Recall@6 | Low-overlap @4 | Low-overlap @6 |
| --- | --- | --- | --- | --- |
| Cross-encoder re-ranker | 0.0574 | 0.0777 | 0.0202 | 0.0323 |
| Ring (paper row) | 0.2568 | 0.2939 | 0.2339 | 0.2581 |

Candidate count per question: min 152, median 185.0, max 199. Re-rank time 486.01 s.

Ring rows are quoted from `results/weft-pivot-closure-bench/receipt.json` (pivot_witnessed_concentric_rings).
