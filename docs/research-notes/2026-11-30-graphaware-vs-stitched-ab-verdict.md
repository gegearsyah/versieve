# Graph-aware vs stitched A/B verdict: the tree-compiled pairs lose on every instrument (2026-11-30)

The honest headline up front: the graph-aware pair compilation
(Arm A, issue #75) does not beat the stitched compilation (Arm B). It loses on
every instrument, by margins an order of magnitude above the pre-fixed 0.01
noise bar. The stitched compilation stays the lane default, the theme-hierarchy
loop stays closed by this verdict, and #75 closes as a measured negative. The
binding spec is `2026-11-29-graph-aware-vs-stitched-ab-spec.md`; the receipt is
`results/weft-graphaware-vs-stitched-ab.json`.

## 1. What ran

One Kaggle kernel (`weft-ab-graphaware-vs-stitched`), one machine (2 x Tesla
T4), both arms sequential, stitched before graph-aware so the baseline exists
if the session dies. Identical recipe both arms: frozen MiniLM-L6 base
(lr-base 0), heads only, 10 epochs, batch 16, AdamW lr 0.001, seed 20261130.
The 10-epoch budget is a disclosed deviation from the 20-epoch release recipe;
both arms get it identically, so the verdict is an arm-vs-arm claim and never
an arm-vs-release claim.

- Arm B, stitched: 145,883 pairs, runId `94da06d808d1e058...`, 3.15 h
- Arm A, graph-aware: 144,000 pairs (tree-compiled, 8,809 sibling hard
  negatives), runId `dba7257635f57ebb...`, 3.13 h

The v1 kernel attempt died in the trainer's evaluation step because the W1
harness static baseline needed its own model snapshot, which the kernel had
not downloaded; v2 added `minishlab/potion-base-32M` to the snapshot step and
ran clean end to end. The stitched arm in v2 reproduces the v5 profile at the
10-epoch budget (gate 1 0.9602, gate 2 0.8261, strata 0.9040, false links 0.0),
so the baseline arm is a faithful reference, not a broken one.

## 2. The numbers (shared instruments, identical threshold convention)

| Instrument | Stitched (Arm B) | Graph-aware (Arm A) | Delta (A minus B) |
|---|---|---|---|
| Gate 2, heldout raw F1 (primary) | 0.8261 | 0.6653 | -0.1608 |
| Strata-paraphrase bucket (secondary) | 0.9040 | 0.8101 | -0.0939 |
| Gate 1, within-coverage F1 | 0.9602 | 0.8399 | -0.1203 |
| Compliance-control bucket | 0.8421 | 0.6364 | -0.2057 |
| Gate 6, non-knowledge false-link rate | 0.0 | 0.2157 | +0.2157 |

The decision rule was fixed before the run: graph-aware wins only on a
+0.01 delta on gate 2 or the strata bucket, with gate 1 regressing no more
than 0.005 and gate 6 false links at 0.0. Every clause fails. One run per arm
is the budget, and the noise statement still matters: deltas this large are
not single-seed noise, so the negative verdict does not rest on a marginal
call.

## 3. What the score movements show (mechanically verified)

The per-pair-type rows in the two gate receipts tell a consistent story:

- The graph-aware arm scores near-topic negatives high: mean negative score
  on source-disjoint-near-topic rises from 0.3235 to 0.8697, on
  compliance-near-requirement from 0.1119 to 0.9187, on non-knowledge from
  0.0999 to 0.4470. Its gate 6 false-link rate is 0.2157 against 0.0 for
  stitched.
- It loses positive mass on paraphrase types: mean positive score on
  source-disjoint-same-theme falls from 0.8641 to 0.5795, on
  identity-disjoint-same-theme from 0.9371 to 0.8336.
- The mid-band diagnostic halves for graph-aware (0.4137 to 0.1972 negative
  share on eval), but not because negatives got pushed below 0.45: negatives
  under 0.50 fall from 4681 to 4566, so the band empties upward. The
  distribution collapsed toward high scores, it did not sharpen.
- The graph-aware strata sweep degenerates to a near-zero threshold with
  recall 1.0, reproducing the BM25 row exactly (f1 0.8101): the sweep found
  no usable cut between paraphrase positives and near-topic negatives.

## 4. Interpretation, claimed as interpretation

The pattern is consistent with the label-circularity disclosure the compile
receipt carried from the start: tree clusters are built by the frozen encoder,
so co-cluster positives are frozen-similarity positives, and training on them
teaches the linker to reproduce frozen-encoder similarity as the link rule.
The below-floor sibling negatives were the dose meant to carve the boundary,
and the dose was thin: the 0.75 similarity floor dropped about 98 percent of
sibling candidates per profile (the compile receipt recorded this as a
tree-quality signal, far above the spec 20 percent bar, and the spec forbids
moving the floor), leaving 8,809 pairs, about 7.6 percent of Arm A negatives.
The eval instruments are dominated by exactly the pairs this compilation
could not supply: paraphrase-similar, source-disjoint negatives.

That is a reading of measured score movements, not a measured cause, and no
claim about theme trees in general follows from this run. What does follow
mechanically: this tree recipe, under this floor, at this dose, loses to
stitched at equal recipe.

## 5. Disclosures carried into the record

- Operative tree linkage is average, a cli-override recorded in every tree
  receipt. The spec single-document rule would select complete linkage, but
  complete linkage bounds every within-parent pair at or above the parent
  merge threshold, so the similarity floor drops the whole sibling pool
  (measured hardPoolAvailable 0 on all three profiles). Average linkage
  bounds only the mean pairwise distance, which is why the pool exists at
  all. W6 guard passes on the average trees (235 / 226 / 272 finest
  clusters against 10 known themes per profile).
- Thresholds on the instruments are in-sample max-F1 sweeps, disclosed,
  identical for both arms.
- Single seed, one run per arm, per the spec budget.
- The W1-harness synthetic-estate gate is negative for both arms in this
  10-epoch environment (specialist f1 about 0.20 vs static baseline about
  0.998); it is identical for both arms and carries no weight in an
  arm-vs-arm verdict.
- All artifacts are committed: per-arm gate receipts
  (`results/weft-gate-eval-ab-{stitched,graphaware}.json`), the mid-band
  diagnostic, both ledger entries in `results/weft-specialist-training.json`
  with preserved runIds, the three tree receipts, and the compile receipt.
  Both model dirs sit on disk under `models/` (gitignored) and their digests
  match the ledger entries.

## 6. Consequences

Stitched stays. The theme-hierarchy loop stays closed by this verdict, and
any future tree-based compilation lane starts from this measured negative
rather than from hope: the floor-drop signal, not the tree, is the thing a
next attempt would have to change, and changing it is a founder decision, not
a patch this lane may make.
