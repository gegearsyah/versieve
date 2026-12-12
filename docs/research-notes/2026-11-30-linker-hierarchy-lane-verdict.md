# Linker-driven hierarchy verdict: the lane closes on two measured linkage rules (2026-11-30)

The honest headline up front: complete linkage, the second and last ruled
linkage rule, also fails the pre-ruled proceed gate. The operative clusters
are not threads on any profile, the mechanism is measured and the same on all
three profiles, and per the amendment's own consequence clause the lane
closes. What the receipts do support, and what could reopen the question
later, are recorded below. The gate receipts are
`results/weft-hierarchy-inputs-v5/*-hierarchy-complete.json` (all profiles,
complete linkage) and `*-hierarchy.json` (municipal, average linkage); the
saturation measurements come from the committed `*-pairs.npz` pools; the
spec is issue #80 with two in-run amendments.

## The decision numbers

Proceed gate (pre-ruled, amendment 2): thread-scale operative clusters with
materially higher purity, against the > 50 percent bar the spec set.

| Profile | Units | Same-theme pairs | Exact-1.0 scores | Level-0 max cluster | Operative purity range |
|---|---|---|---|---|---|
| hospital-network | 8,781 | 3,868,155 | 39.8 percent | 470 | 1.5 to 7.5 percent |
| municipal-office | 8,762 | 3,855,556 | 40.9 percent | 357 | 1.4 to 2.7 percent |
| regional-logistics | 8,673 | 3,772,486 | 25.4 percent | 356 | 1.2 to 5.0 percent |

Across all 30 operative theme rungs the purity range is 1.20 to 7.75 percent
against a gate of > 50 percent. The average-linkage arm measured the same
shape earlier (purity 1.13 to 2.68 percent, blobs absorbing most of each
theme at every rung). Complete linkage did what it was ruled to do, it broke
the saturated chains, and the result is bimodal rather than blob: most
clusters are size 2 to 3 with hundreds of singletons, but every profile
still carries one or more 356 to 470 unit clusters, and the pure small
clusters are too few and too impure to compile a thread-labeled training
set. Neither failure is a tuning miss; both are the score space.

## The mechanism, in one paragraph

The W5-v5 link score saturates inside themes: 25 to 41 percent of
same-theme pairs score exactly 1.0, 73 to 81 percent score >= 0.9, means
0.86 to 0.90, while cross-theme pairs sit near 0.38 (prototype slice). The
score space therefore encodes the theme boundary sharply and the thread
boundary not at all. Average linkage rides saturated chains into theme
blobs; complete linkage can only split them bimodally, because the
saturated mass gives every partition the same affinity in both directions.
The training distribution explains the saturation: 889 same-theme
different-incident negatives out of 145,883 stitched training pairs. The
linker was never taught the within-theme boundary, so no threshold ladder
can find it. The three closed tree arms measured the same wall from the
label side; this lane measured it from the score side.

## What the receipts do support

The blob behavior read differently is theme recovery: the linker merges
same-theme and never merges cross-theme. A two-level structure (units into
themes) is present in the measured scores on all profiles. Nothing in the
current product needs it (erasure is identity-indexed, per the theme-first
ruling), but if a theme-level knowledge map is ever wanted, this lane's
receipts are its evidence base and the agglomeration module is its
implementation.

## What could reopen the thread question

Not a third amendment on the same instrument: a third linkage rule would be
goalpost-moving, and two rules bracket the space (chain-riding and
chain-blocking both fail on the same saturation). The reopening condition
is a different instrument, a Weft v2 linker trained with the within-theme
hard negatives this lane just built (~3.8M scored pairs per profile,
committed). That question is captured with full context in
`2026-11-30-weft-v2-linker-research-handoff.md`; no v2 run is approved or
scheduled.

## Consequence

- The linker-grown thread hierarchy lane closes as a measured negative on
  two linkage rules, per the amendment's own fail clause. Issue #80 closes
  with this verdict.
- Stitched stays the compilation default and the Weft-assembled arm of the
  downstream benchmark; the hierarchy was a candidate upgrade to the
  assembly recipe, never a prerequisite.
- W5-v5 stands as released: its gates, its stitched-compiled dataset, and
  the erasure story are untouched by this verdict.
- The next lane is the product-level downstream benchmark on the Stack
  Exchange corpus ({Qwen, LFM3} x {Weft-assembled, random}), per the
  founder's sequencing ruling.

Method note: exhaustive within-theme coverage with a completeness gate (all
3.8M-pair pools observed exactly once), hash-verified W5-v5
(modelSha256 82594ec2), seed 20261130, descending ladder 0.95 to 0.6,
per-theme operative rungs selected by train-slice purity, pinned
lexicographic tie-break. All numbers above are mechanically computed from
the committed receipts, not transcribed from run logs.
