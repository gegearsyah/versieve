# Theme-hierarchy idea capture: founder proposal, grounding, and the gate before the lane — 2026-11-29

The founder proposed this on 2026-11-29 after the W5-v5 gates landed. This
note captures the idea, grounds it in what the repo already measured, and
records the sequencing the founder set. Nothing is built; this is the record
before any design or spend.

## 1. The idea as proposed

Make a big chunk of word embedding for each theme group, loop through the
data again, and build a bigger group chunk from the group chunks, repeating
until the dataset becomes progressively more profound and detailed at the
top. Possibly add a small model to judge themes. The founder's own condition:
this happens only after benchmarking the current model and workflow against
the local-modal workflow, to see whether a graph-like theme-aware dataset
beats a normal stitched dataset.

## 2. What the repo already has, and the measured warning

The proposal is recursive hierarchical agglomeration over embeddings. Level
one already exists: the W6 theme-node seam
(2026-11-28-w6-theme-nodes-verdict.md) agglomerates certified Weft link
scores with an order-independent union-find and writes `themeNodes` as typed
nodes into the company-brain connection graph.

The warning was measured, not theorized: on the synthetic estate the
agglomeration produced exactly one theme node (287 joins, everything merged).
Unbounded merge-until-big is the trajectory that ends in a single blob, and
a giant averaged embedding is a smoothed generic direction; the
paraphrase-discriminating detail the link head depends on lives at leaf
level. The structural fix, not a new model: strict per-level join thresholds
(for example 0.9, then 0.75, then 0.6), every level kept as its own layer of
theme nodes, and the recursion stops when a level merges nothing. The final
blob is never the only artifact.

## 3. Where the idea earns its keep

1. Hard-negative mining. Two themes adjacent in the tree is the recipe of the
   compliance-near-requirement negative, the class where BM25 collapses to
   0.3929 while the head holds 0.9167 (W5-v5 gate 5). Tree adjacency
   generates that class at scale without teacher calls.
2. Richer labels. A subtree-depth label (same branch at depth 3, different at
   depth 4) is a richer supervision signal than a binary link, and it feeds
   the graph-grounded standalone-knowledge training-data product directly: a
   theme hierarchy over the corpus is the knowledge graph that data
   describes.
3. The small theme judge is probably unnecessary at this stage. The
   specialist carries a 128-dim theme projection head, and once the hierarchy
   exists its labels are free; the tree is the judge. A tiny distilled
   classifier is only worth building if the seam needs standalone theme
   verdicts with no corpus in memory.

## 5. Sequencing ruling, refined 2026-11-29 after the prior-art research

The graph-aware vs stitched A/B rides the #59 corpus (the paraphrase-hard,
source-axis strata are what make the shootout discriminating; on the current
corpus BM25 saturates identity_disjoint at 1.0 and the A/B cannot mean
anything). The spec for the A/B lane is cut only after the agent owning #59
finishes its strata rework; the hierarchy loop stays gated behind the A/B
result, as section 4 already ruled. Full prior-art grounding:
2026-11-29-theme-hierarchy-prior-art-research.md.

## 6. Constraints that bind this lane before it starts

- The identity axis stays orthogonal: the tree merges knowledge, never
  people (the Weft ruling). If person-hood leaks into merge keys, the
  regenerate-minus-unit erasure receipts stop being provable.
- The benchmark gate comes first (founder-set): graph-aware versus stitched
  pair compilation, same corpus, same recipe, same gate suite, one kernel
  run, zero API spend. The hierarchy lane starts only if the graph-aware
  dataset wins.
- The v5 gate numbers are the comparison floor: within-coverage 0.9564,
  held-out shape 0.8160, strata bucket 0.9145 vs BM25 0.8101.
