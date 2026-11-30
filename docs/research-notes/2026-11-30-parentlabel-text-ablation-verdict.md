# Parent-label text-space ablation verdict: the fix works, the arm still loses, the lane closes on three arms (2026-11-30)

The honest headline up front: the corrected third arm does not overturn the
A/B verdict. Rebuilding the parent-label arm with its mining geometry moved
from docKey strings to real document texts (everything else identical:
labels, seed, dose, recipe) collapses the over-linking mechanism the bug
created, which confirms the string-space diagnosis by intervention, but it
still fails all four clauses of the same fixed decision rule, and its gate-2
score regressed versus the string-space arm. Stitched stays the compilation
default. The receipt is
`results/weft-parentlabel-text-ablation-verdict.json`; the background is in
`2026-11-30-string-space-tree-bug.md`, and this run is that note's
recommendation item 2 executed, founder-approved as a local run.

## The decision table

| Clause | Stitched | AB3 (text mining) | Delta |
|---|---|---|---|
| Gate 2, heldout raw F1 (primary) | 0.8261 | 0.7016 | -0.1245 |
| Strata paraphrase bucket | 0.9040 | 0.8101 | -0.0939 |
| Gate 1, within coverage | 0.9602 | 0.8953 | -0.0650 |
| Gate 6, false links | 0.0 | 0.0784 | +0.0784 |

All four fail. Against the string-space arm (AB2), gate 2 moved 0.7393 to
0.7016 and gate 1 moved 0.9159 to 0.8953: the regression versus AB2 is real,
not noise (the 0.01 noise bar does not cover it).

## What the fix did, mechanically

The corrected hard dose is recorded in the compile receipts: text-cosine
mean 0.594 to 0.596 with p90 0.650 to 0.654, versus AB2's delivered
negatives which measured text mean 0.278, p90 0.419. Teaching the 0.55 to
0.65 text band moved every over-linking instrument in the predicted
direction:

| Instrument (mean negative score) | AB2 | AB3 | Stitched |
|---|---|---|---|
| Source-disjoint near-topic | 0.9566 | 0.8914 | 0.324 |
| Compliance near requirement | 0.9962 | 0.9118 | 0.112 |
| Private-unit cross | 0.920 | 0.5825 | 0.609 |
| Non-knowledge | 0.627 | 0.3646 | 0.100 |
| Gate 6 false-link rate | 0.4314 | 0.0784 | 0.0 |

Private-unit cross is now level with stitched. The gate-6 false-link rate
fell by a factor of five and a half. The theme-truth audit stayed clean
(positives 1.000, negatives 0.000 to 0.0001), so the labels were never the
problem in this arm.

## What the fix did not do, and why

The dose's own distribution explains the residue: sampled uniformly above
0.55, its center is 0.595, so the compliance band near 0.75 is reached only
by roughly the top 1.5 percent of the pool, and the compliance negative
mean stayed at 0.9118. The one unturned knob is concentrating the dose into
0.62 to 0.75, where the corpus holds about 185k cross-theme pairs per
profile.

The deeper result is the gate-2 regression: AB3 bought its gate-6
improvement with heldout positives. Text-hard negatives raised the decision
boundary, and the binding generalist gate went down, not up. After three
measured arms (original graph-aware, string-space parent-label,
text-space parent-label), the residual gap is no longer attributable to any
one fixable mechanism: label quality is measured clean in all arms, the
mining geometry is now correct, and the teacher-compiled set still wins the
binding gate by 0.125. The teacher's value localizes to pair selection as a
whole.

## Consequence

The tree lane closes on three measured arms under one fixed rule. Stitched
stays the compilation default, #75 stays a measured negative, and no
fourth arm is recommended: the remaining knob (band concentration) addresses
the compliance bucket, not the binding gate, and the gate-2 trajectory
across arms gives no reason to expect it to flip the verdict. The honest
sequencing consequence for the hierarchy lane: the theme hierarchy, if it
is ever built, builds from the linker trained on stitched pairs, and the
self-compiled-homework version of "in its own right" stays unmeasured and
unclaimed. The product-level downstream benchmark (generalist models on
Weft-assembled data versus randomly assembled data) is the next lane and
the one that carries the pitch.

Method note: one run per arm, seed 20261130, recipe identical by ledger
record to all prior arms (frozen base, heads only, 10 epochs, batch 16).
This arm ran locally on an RTX 4070 Laptop GPU (2.01 h wall, no external
spend); the stitched reference is the committed v2 kernel receipt, so the
comparison is cross-host and cross-hardware, disclosed in the receipt.
Thresholds are in-sample max-F1 sweeps, identical for all arms.

## Addendum (same day, after a founder-questioned review of the pair texts)

The founder challenged the "pair selection as a whole" reading above and
asked for the data shapes. The review found the sharper mechanism, and it
supersedes the vaguer reading.

The exam's ground truth operates one level below the theme. Mechanical
counts: every one of the 10 corpus themes carries exactly 10 same-theme
near-topic negatives on the heldout instrument (100 total), and the stitched
training set carries 889 same-theme negatives (463 near-topic, 99 compliance,
266 non-knowledge, 61 private-unit-cross), while the AB3 set carries 1, an
accident of the municipal-office sampling (0.0001 of its negatives). The
three levels are: cross-theme pairs (negative, easy), same-theme
same-thread pairs (positive), and same-theme different-incident pairs
(negative, near-topic; two API-gateway-migration incident memos sharing
names and vocabulary are the canonical example). The tree's rule is
"same theme = positive", which collapses the second and third levels, so
its rule labels exam hard negatives positive by construction, and no
threshold, band, or dose inside the rule can produce a within-theme
negative.

Two fresh measurements close the mechanism. The 105 heldout positives that
stitched links and AB3 misses are not a threshold artifact: their frozen
cosine (mean 0.348) is identical to the kept positives (0.358), so the miss
is a ranking failure on the thread axis, not geometry. And the AB3 student's
scores track frozen cosine almost monotonically across the whole heldout
(negatives 0.197 below cosine 0.3 rising to 0.918 above 0.7; positives
similarly monotone), while the stitched student's scores do not (negatives
hold 0.265 to 0.443 across the same range): the tree student learned a
surface-similarity gate, the only surrogate recoverable from a label that
is not linearly present in the frozen geometry, while the stitched student
learned the relatedness relation the teacher curated. The teacher's
positives and its near-topic negatives are the two sides of one boundary
(the thread), drawn inside the theme; the tree's hardest negatives
(cross-theme, high cosine) sit on the opposite side of the theme line the
exam never probes as hard. The corrected verdict line: the tree compiler
is not a weaker version of the teacher compiler; it labels a different
predicate, one the frozen encoder cannot recover, so its student falls
back to similarity. Closing the gap requires a second label source inside
the theme (the teacher's judgment, or a trained linker as the judge), which
is a different rule, not a different sampling of this one. This is the
measured reason the theme hierarchy, if built, must grow from the linker
rather than from any encoder-side clustering.
