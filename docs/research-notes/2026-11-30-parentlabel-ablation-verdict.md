# Parent-label ablation verdict: the relabel recovers half the gap, the tree lane still loses (2026-11-30)

The honest headline up front: the founder-approved ablation of the graph-aware
arm (issue #75 follow-up) does not overturn the A/B verdict. Rebuilding the
tree-compiled pairs under the parent-rung label rule recovers about half the
gate-2 gap against the original graph-aware arm, which confirms the audit's
sibling-poison finding as a real, measured effect. It does not come close to
the stitched baseline: all four clauses of the same fixed decision rule fail,
and the gate 6 false-link rate worsens to 0.4314. The stitched compilation
stays the lane default, the theme-hierarchy loop stays closed, and the closure
now rests on two measured arms instead of one. The receipt is
`results/weft-parentlabel-ablation-verdict.json`; the ablation design and the
audit it answers are in
`2026-11-30-graphaware-postmortem-audit.md`.

> Correction, later the same day: the operational verdict recorded here
> stands, but the mechanistic interpretation does not. The "hard-negative
> ceiling at 0.61" and the cross-parent pool counts came from docId-string
> embeddings (a tree-builder bug), not document texts. In text space the
> ceiling does not exist: the corpus holds about 185k cross-theme pairs per
> profile in the eval's 0.62-0.75 band, and this arm's negatives landed at
> text cosine mean 0.278, never teaching the band the eval probes. See
> `2026-11-30-string-space-tree-bug.md`.


## 1. What ran

One Kaggle kernel (`weft-parent-label-ablation`), one machine (2 x Tesla T4),
one arm. Identical recipe to both v2 arms: frozen MiniLM-L6 base (lr-base 0),
heads only, 10 epochs, batch 16, AdamW lr 0.001, seed 20261130. The 10-epoch
budget is a disclosed deviation from the 20-epoch release recipe, identical
across all three arms being compared, so this verdict is an arm-vs-arm claim
and never an arm-vs-release claim.

- Parent-label arm: 144,000 pairs, 29,211 positives (20.28 percent, matching
  the stitched rate), runId `88b494c22b87e26e...`, 3.33 h
- The stitched baseline was not retrained: the weekly GPU budget no longer
  covers a second training run, and the v2 committed receipt is the
  reference. The recipe is identical by ledger record. This is a cross-host
  comparison (v2 kernel host versus this kernel, same instance type and
  image) and is disclosed as such.

The label rule under test: positives are same-parent pairs (any cosine, no
floor), easy negatives are cross-parent pairs below cosine 0.55, hard
negatives are cross-parent pairs at cosine 0.55 or above (19,132 per
profile), and the sibling pool is gone by construction. The post-compile
theme-truth audit measured the relabel clean: positives themeAgree 1.000,
cross-cluster negatives 0.000, near-topic hard negatives 0.000-0.002 on all
three profiles.

## 2. The numbers (shared instruments, identical threshold convention)

| Instrument | Stitched | Graph-aware (v2) | Parent-label (ablation) |
|---|---|---|---|
| Gate 2, heldout raw F1 (primary) | 0.8261 | 0.6653 | 0.7393 |
| Strata-paraphrase bucket (secondary) | 0.9040 | 0.8101 | 0.8101 |
| Gate 1, within-coverage F1 | 0.9602 | 0.8399 | 0.9159 |
| Compliance-control bucket | 0.8421 | 0.6364 | 0.5333 |
| Gate 6, non-knowledge false-link rate | 0.0 | 0.2157 | 0.4314 |

The decision rule is the same one fixed before the original A/B: the
parent-label arm wins only on a +0.01 delta on gate 2 or the strata bucket,
with gate 1 regressing no more than 0.005 and gate 6 false links at 0.0. Every
clause fails, by margins (gate 2 -0.0868, strata -0.0939, gate 1 -0.0443,
gate 6 +0.4314) that sit above the 0.01 single-seed noise bar. The recovery
over the original arm (gate 2 +0.0740, gate 1 +0.0760) also sits above it
and is real in the same sense.

## 3. What the score movements show (mechanically verified)

The per-pair-type rows in the three gate receipts tell a two-sided story:

- The poison removal worked where the poison was. Mean positive score on
  identity-disjoint-same-theme rises from 0.8336 (graph-aware) to 0.8875, on
  source-disjoint-same-theme from 0.5795 to 0.7113. Gate 1 and gate 2 recover
  accordingly. Same-theme positives are no longer taught against.
- The near-topic boundary got worse, not better. Mean negative score on
  source-disjoint-near-topic is 0.9566 (stitched 0.3235, graph-aware 0.8697),
  on compliance-near-requirement 0.9962 (stitched 0.1119, graph-aware 0.9187).
  Gate 6 false links more than double against the original arm. The
  compliance-control bucket falls below even the original graph-aware arm.
- The mid-band diagnostic drops (eval negative share 0.1913 versus stitched
  0.4137), and this time the negatives under 0.50 also rise (4743 versus
  4681): the easy-negative mass did sharpen. The pairs that moved are the
  hard ones, and they moved the wrong way.

## 4. Interpretation, claimed as interpretation

The audit's thesis was directionally right: same-theme sibling negatives were
real poison, and removing them recovered about half the gate-2 gap. The
remaining loss tracks a ceiling the tree cannot cross. Its hard negatives are
cross-parent pairs, so they are bounded by the frozen encoder's own geometry:
the mined band is 0.55 to about 0.61, because the encoder does not place
cross-theme pairs closer than that. The eval's near-topic negatives sit at
cosine about 0.64 and compliance-near-requirement at about 0.75, above the
mined band, in the region where the training distribution holds only
positives. The model links what lives in that gap, which is the measured 0.9566
and 0.9962. The stitched arm's teacher-labeled negatives include pairs at
exactly that geometry, so its boundary is taught where the eval probes it. A
tree compiled from the frozen encoder cannot manufacture cross-theme pairs
the encoder itself never produces; that is the structural difference between
the two label sources, and this run measured it.

That is a reading of measured score movements and committed compile receipts,
not a measured cause. What follows mechanically: the parent-rung label rule,
on this corpus, with this frozen encoder, at this recipe, loses to stitched
under the fixed rule, twice out of two label rules tried.

## 5. Disclosures carried into the record

- Cross-host comparison: stitched numbers come from the v2 kernel host; the
  parent-label numbers from this kernel. The stitched arm was not retrained
  (weekly GPU budget), and the recipe identity is by ledger record.
- Thresholds on the instruments are in-sample max-F1 sweeps, disclosed,
  identical for all arms.
- Single seed (20261130), one run per arm, per the spec budget.
- The mid-band diagnostic is reported, never gated.
- All artifacts are committed: the parent-label gate receipt
  (`results/weft-gate-eval-ab2-parentlabel.json`), the mid-band diagnostic,
  the ledger entry (`AB2-parentlabel-10ep`) in
  `results/weft-specialist-training.json` with preserved runId, the merged
  compile receipt and the three per-profile receipts. The model dir sits on
  disk under `models/weft-ab2-parentlabel` (gitignored) and its digests match
  both the ledger entry and the gate receipt.

## 6. Consequences

Stitched stays, and the theme-hierarchy loop stays closed with a second
measured arm behind the closure. The recommendation menu in the post-mortem
audit is now half-consumed: items 1 through 3 were taken together and lost,
so the remaining menu is item 4 (low-cosine same-parent positives to cover
the eval's paraphrase-hard geometry) and any future attempt must also solve
the hard-negative ceiling above, which no label rule on this tree reaches.
That is a founder decision if it is ever taken, not a patch this lane may
make.
