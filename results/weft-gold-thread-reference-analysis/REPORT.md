# Gold-thread reference analysis (reviewer-proofing round, measurement 1)

Spec: `docs/2026-12-13-spec-ring-reviewer-proofing-round.md` (issue #103).

## What was measured

Per-query classification of the Stack Exchange block of `tab:retrieval` in
`paper/versieve-knowledge-as-a-ring.tex`:

- Reference row (gold-thread ring index), 0.914 any-answer recall@4 / 0.994 @6:
  receipt `results/weft-v2-ring-retrieval-bench/receipt.json`, arm
  `concentric_mirror_latch_gold` of `scripts/run-weft-ring-retrieval-bench.py`.
- Automatic row (Pivot-Witnessed Rings, 0 train), 0.9249 / 0.9364: receipt
  `results/weft-pivot-closure-layout-bench/receipt.json`, arm
  `pivot_witnessed_concentric_rings` of `scripts/run-weft-pivot-closure-bench.py`
  ("center"); the per-query 0/1 hits are taken from the same-run CI receipt
  `results/weft-pivot-closure-layout-bench-ci/receipt.json`
  (`benchmarks.stackExchangeSqa.perQueryAnyAnswer.pivot_witnessed_concentric_rings`),
  800/865 at k=4 and 810/865 at k=6.

Both arms are hit-scored by the same rule: a hit is any unit of type `answer`
belonging to the query's gold thread inside the arm's first k units
(`scripts/run-weft-ring-retrieval-bench.py:1230` and
`scripts/run-weft-pivot-closure-bench.py:1799`). Same 865 queries in both
scripts (identical filter and sort, verified by exact reproduction of all
headline numbers, including the second arm `concentric_mirror_latch_pred`).

## Reproduction checks (all passed)

- Gold arm recomputed with the imported bench module: any 0.914451 (k=4),
  0.99422 (k=6); best 0.855491 / 0.987283; author-disjoint 0.857803 / 0.94104.
  All equal the headline receipt to all printed digits.
- Second arm (`concentric_mirror_latch_pred`, independently recomputed from
  `pairs.npz` + strict-latch clustering): 0.584971 / 0.678613, equal to the
  headline receipt, confirming query alignment.
- Auto arm from recorded per-query hits: 0.924855 / 0.936416, equal to the
  layout receipt.

## Confusion matrix (gold index vs automatic ring)

| k | both hit | auto only | gold only | neither |
| --- | ---: | ---: | ---: | ---: |
| 4 | 738 | 62 | 53 | 12 |
| 6 | 805 | 5 | 55 | 0 |

## Category counts over the auto-only queries

| Category | k=4 (62 queries) | k=6 (5 queries) |
| :--- | ---: | ---: |
| (a) answer inside gold thread, ranked beyond first k | 62 | 5 |
| (b) every answer-bearing unit retrieved is outside the gold thread | 0 | 0 |
| (c) both | 0 | 0 |
| (d) other | 0 | 0 |

The measured cause is (a), and it is budget composition, not thread routing:

- In every one of the 62 k=4 cases the BM25 seed unit routes into the query's
  own gold-thread ring (`seedUnitInsideQueryThreadRing`: 62), and the deeper
  gold-index ranking reaches a gold answer at analysis depth 32 via the seed
  ring expansion, never via the BM25 fallback (68 answer units beyond k, mean
  walk rank 5.471).
- What the gold index spends its first 4 units on in those 62 queries: 186
  comment units and 62 question units, 0 answer units. The gold thread ring
  ranks the question and comments before the first answer.
- No case shows the gold index retrieving foreign-thread answers (category b
  is 0), so the answer is never "the automatic ring found answers outside the
  gold thread".

At k=6 the same mechanism runs the other way: with 6 slots the walk reaches
the answer (mean walk rank 7.0 for the remaining 5) and the reference exceeds
the automatic ring, 0.99422 vs 0.936416; the automatic ring's clusters cap
attachments, so 55 queries have the gold index hitting where the automatic
ring misses.

## Facts a paper sentence can rely on

- Both rows judge the same 865 queries against the same gold-thread answer
  units; the hit sets draw from `allAns` in both scripts, so the comparison is
  like for like in what counts as a hit.
- The automatic row's advantage at k=4 is exactly 62 queries, all of the form:
  the answer unit is in the gold thread, the gold-thread ring has it within
  reach (mean walk rank 5.471), but the ring walk fills the first 4 slots with
  the question unit and comments.
- The seed ranker differs between the two rows and is part of each index: the
  gold reference starts its walk from the BM25 top unit (k1=1.2, b=0.75;
  `run-weft-ring-retrieval-bench.py:1165,1211-1213`); the automatic ring
  starts from the dense MiniLM-L6 cosine top unit
  (`run-weft-pivot-closure-bench.py:1751,1781-1782`). Each falls back to its
  own ranker's ordering when a ring is smaller than k.

## Method

`scripts/run-weft-gold-thread-reference-analysis.py` imports
`run-weft-ring-retrieval-bench.py` via `importlib` (same loader pattern the
Weft scripts use), rebuilds the gold ring index and the predicted strict-latch
index from the same `results/weft-se-*` inputs, and re-runs only the Stack
Exchange scoring loop. No encoder is run: the automatic ring's per-query hits
are read from the recorded CI receipt. Analysis depth for the beyond-k
classification: 32. CPU only, at most 3 threads. No existing file under
`results/` was modified.
