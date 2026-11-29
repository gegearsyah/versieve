# Graph-aware vs stitched A/B spec: does a tree-compiled pair set beat the v5 compiler set — 2026-11-29

The lane the founder set (idea capture section 5, sequencing ruling): one
kernel, zero API spend, same corpus, same recipe, same gate suite, and a
binary verdict that gates the theme-hierarchy loop (#75). This note is the
spec the next agent executes; it binds before any code is written.

## 1. The question and why it can be asked now

Does a theme tree compiled over the v5 corpus produce a training pair set
that beats the stitched compiler set (the thing W5-v5 actually trained on)?
The #59 estate extension shipped the paraphrase-hard strata that make the
shootout discriminating, so the gate the founder set ("benchmark first, then
the hierarchy") is now runnable. The comparison floor is the stitched v5
numbers: within-coverage F1 0.9564, held-out shape 0.8160, strata bucket
0.9145 against BM25 0.8101.

Per the founder ruling of 2026-11-29 (gate 4 retired, gate 2 binding), the
primary outcome is gate 2: held-out profile raw F1 on knowledge never
trained on. The A/B's hypothesis is that tree-adjacency hard negatives
teach the head to separate theme-adjacent knowledge, which is exactly the
class where the v5 score geometry collapses (the diagnosis note's mid-band:
1,713 negatives piled just under the 0.5 boundary, 542 just above, 107
positives stranded below).

## 2. The two arms

Both arms train the same architecture (frozen all-MiniLM-L6-v2 base, int8
heads), same seed 20261130, same hyperparameters, same eval instruments.
Only the training pair compilation differs.

- **Arm B (stitched, the baseline):** the v5 merged train set exactly as
  shipped, 145,883 pairs across the twelve pair types. Nothing is
  regenerated.
- **Arm A (graph-aware):** pairs compiled from a theme tree built over the
  same corpus documents (the unique texts of the same train set, so the
  doc universe is identical by construction).

Eval sets are shared and untouched: the v5 eval (6,593 pairs) and the
university-campus heldout (2,200 pairs), ground-truth labeled by the
corpus compiler. The BM25 rows of gate 5 are training-independent (they
score the same eval with no model), so they are not re-run; the existing
rows stand as the shared baseline context.

## 3. Tree construction (Arm A's only new instrument)

1. Embed the unique corpus docs with the frozen base, raw mean-pooled and
   normalized, the same encoding the OOD bank build uses. Not the
   specialist's head projection: the head's representation would bake the
   current model's decision boundary into the labels it is trained on, a
   circularity the frozen base does not have.
2. Per training profile (three trees, no cross-profile merges), run
   agglomerative clustering on cosine distance with a strict per-level
   threshold ladder: 0.9 to form the finest clusters, then 0.75, then 0.6.
   Every level is kept as its own layer; the levels are the hierarchy the
   #75 loop would consume.
3. **Stop rule binding over loop cap:** the recursion stops when a level
   merges nothing. The ladder cap (three relaxations) is a bound, not a
   target; per the W6 verdict, merge-until-big is the trajectory that
   ended in one theme node from 287 joins, and the stop rule is what
   prevents it.
4. W6 guard, mechanical: the tree stats are reported (clusters per level,
   sizes). If any profile's finest level collapses to fewer clusters than
   the corpus has known themes, the tree is mis-calibrated for that
   profile and the abort is honest: record it, fall back to the coarser
   level that does not collapse, and disclose.
5. The identity axis stays orthogonal (binding Weft ruling): merge keys are
   document text only; no person, identity key, or unit attribute ever
   enters a merge decision or a pair label. This is what keeps the
   regenerate-minus-unit erasure receipts provable.
6. Linkage rule (complete vs average) is the one open choice; complete
   linkage is the default because it resists the single-blob trajectory
   the W6 verdict warns about. If both are cheap to run at build time,
   record both trees' stats and pick the one with the fewer
   single-document clusters, disclosed in the receipt.

## 4. Pair compilation (Arm A)

Matched to the stitched arm on scale and mix so the comparison is not a
dataset-size artifact (the Musgrave et al. caution from the prior-art note:
sophisticated sampling must beat the tuned baseline, not a starved one):

- **Total pairs:** subsample or compile to approximately the stitched
  count (145,883; exact match not required, within 5 percent, disclosed).
- **Positive rate:** sampled to the stitched eval positive rate's
  neighborhood (roughly 0.2), disclosed exactly.
- **Positives:** document pairs co-clustered at the finest level,
  sampled across clusters, spanning both identity conditions (overlapping
  and disjoint identity axes) to mirror the stitched set's mix.
- **Easy negatives:** random cross-cluster pairs at the finest level.
- **Hard negatives (the point of the arm):** sibling pairs, documents from
  clusters that share a parent one level up, the tree-adjacency class the
  idea capture identified as the compliance-near-requirement recipe. With
  the similarity floor the prior-art note requires: a sibling pair is
  only labeled negative if its doc-doc cosine sits below the parent
  level's merge threshold; a pair similar enough that the tree itself
  would have merged it is a probable false negative and is dropped, not
  labeled. The dropped count is reported, not hidden.
- Labels are binary, same format as the stitched set. Depth-graded labels
  (same branch at depth 2, different at depth 3) stay out of this A/B:
  the prior-art note found no primary comparison for graded depth labels,
  so they are a #75 question the A/B does not pre-commit.

Label-circularity disclosure, binding: Arm A's training labels are
tree-derived, and the tree is derived from the corpus the eval also draws
from. Training-pair labels are only ever a means; the verdict is read
entirely off the shared ground-truth eval and heldout sets, which the
tree never sees. That statement goes in the receipt.

## 5. The run

One Kaggle kernel, GPU, both arms sequentially, zero API spend (the tree
builds from the committed train jsonl's unique texts; no teacher calls).

- Recipe: the W5-v5 recipe with one disclosed deviation: **10 epochs per
  arm, not 20.** The v5 run took 6.7 hours for 20 epochs on 2x Tesla T4;
  two 20-epoch arms exceed the session cap. Ten epochs per arm is a
  comparison recipe; both arms get it identically, and the verdict is an
  arm-vs-arm claim, never an arm-vs-v5-release claim. The stitched arm's
  10-epoch number is also recorded, which measures the epoch budget's own
  effect.
- Seed 20261130 for training, sampling, and tree build; the tree build
  (k-means-free, deterministic agglomerative) and the pair sampling are
  seeded and committed as receipts.
- Outputs: per-arm training ledger entries, per-arm gate evaluation
  receipts, the tree receipts (thresholds, levels, cluster stats, dropped
  false-negative candidates), one A/B verdict receipt
  (`results/weft-graphaware-vs-stitched-ab.json`).

## 6. Metrics and the decision rule

Per arm, on the shared instruments:

| Instrument | v5 floor (stitched, 20 epochs) | role |
|---|---|---|
| Gate 1 within-coverage F1 | 0.9564 | non-regression |
| Gate 2 heldout raw F1 | 0.8160 | **primary outcome** |
| Strata bucket F1 | 0.9145 | secondary outcome |
| Compliance bucket F1 | 0.9167 | secondary outcome |
| Gate 6 false-link rate | 0.0 | non-regression |
| Mid-band negative mass (negatives scoring in [0.45, 0.55)) | the v5 geometry | structural diagnostic, reported not gated |

The decision rule, fixed before the run:

- **Graph-aware wins** if Arm A beats Arm B (10-epoch vs 10-epoch, same
  seed) on gate 2 by at least 0.01, or on the strata bucket by at least
  0.01, while gate 1 regresses by no more than 0.005 and gate 6 stays at
  0.0. Then the hierarchy lane (#75) opens, built on this tree recipe.
- **Otherwise stitched stays**, #75 is closed as "graph-aware dataset did
  not win" with all receipts, and the honest-framing rule applies: the
  negative result is published as a measured verdict, not buried.
- Deltas under 0.01 are within single-seed noise at this sample size; one
  run per arm is the budget, so no smaller delta is claimed as a win in
  either direction, and the note says so.

## 7. Out of scope, by ruling

- No LLM theme judge (idea capture section 3: the tree is the judge at
  this stage).
- No depth-graded labels, no hierarchy consumption, no union-find seam
  changes: all gated behind a graph-aware win.
- No re-run of the BM25 rows or the erasure receipts (untouched by
  training data).
- No claim about the 20-epoch release recipe from a 10-epoch arm.

## 8. What this spec deliberately does not decide

- The linkage rule (section 3.6) is chosen by the recorded tree stats at
  build time, not now.
- The similarity floor's exact value (the parent threshold itself) is
  fixed by the tree, not tuned after seeing eval numbers; if the dropped
  false-negative count exceeds 20 percent of sibling candidates for any
  profile, that is a tree-quality signal and is reported, not patched by
  moving the floor.
