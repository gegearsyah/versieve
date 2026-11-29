# Graph-aware post-mortem audit: what the tree receipts actually say went wrong (2026-11-30)

This note is a post-mortem on the A/B verdict
(`2026-11-30-graphaware-vs-stitched-ab-verdict.md`). It corrects that note's
interpretation section with three measurements the verdict did not have, and
it ends with a recommendation menu for the founder. All numbers below are
mechanically computed from the committed receipts, the per-profile pair files,
the theme-truth corpus files, and the frozen-encoder embeddings (doc-doc
cosine recorded in every Arm A row; eval-instrument cosines computed fresh
with the same `raw_mean_pool` encoding as the tree build).

> Correction, later the same day: the "frozen-encoder embeddings" this note
> relies on are docId-string embeddings, not document-text embeddings, due to
> a bug in the tree builder. The sibling-cosine and pool measurements in
> sections 2 and 4 were taken in string space and are void as statements
> about document geometry. See
> `2026-11-30-string-space-tree-bug.md` for the corrected measurements and
> the corrected reading of both arms. The recommendation-menu item 4 killed
> in section 4 was killed on string-space numbers and is reopened by the
> corrected note.

## 1. The tree itself was not the problem

Per profile, the parent rung (0.75, average linkage) produces 10-11 clusters,
and against the corpus theme truth every one of them is 100 percent pure:
zero mixed-theme clusters on all three profiles, cluster sizes ~780 each
against 10 known themes of ~780 docs. The tree, built with no teacher calls,
recovered the theme partition exactly. The W6 blob fear did not materialize
at the parent rung on this corpus. Whatever went wrong, it was not theme
detection.

## 2. The eval task lives at cosine ~0.36; both arms' positives lived at ~0.93

Fresh-embedded cosine of the shared eval instruments, frozen encoder:

| Eval pair type | cos mean | share < 0.75 | share >= 0.89 |
|---|---|---|---|
| identity-disjoint-same-theme (positive) | 0.365 | 1.00 | 0.00 |
| source-disjoint-same-theme (positive) | 0.356 | 1.00 | 0.00 |
| source-disjoint-near-topic (negative) | 0.642 | 0.80 | 0.01 |
| compliance-near-requirement (negative) | 0.750 | 0.59 | 0.12 |
| identity-matched-theme-different (negative) | 0.274 | 1.00 | 0.00 |

The eval's positives are paraphrase-hard, low-similarity same-theme pairs. The
training sets were not: stitched training positives measure cos mean 0.931,
Arm A co-cluster positives 0.930 (p10 ~0.89 both arms). So the
"graph-aware taught a similarity surrogate" reading in the verdict note is
wrong as the differentiator: both arms taught high-similarity positives, and
the stitched arm still generalized down to 0.36-cosine positives. This
section corrects the verdict note's interpretation on that point.

## 3. The one material difference: sibling negatives contradict the ground truth

The two arms' training geometry is matched by construction (positive pool
~0.93 both, easy negatives 0.24-0.36 both, identity mix mirrored, scale within
1.3 percent). The audit isolates exactly one material difference, measured on
every row: Arm A contains 8,809 sibling pairs labeled negative whose two
sides share the same corpus theme (themeAgree 1.000 on all three profiles,
cos mean 0.732, range p10 0.709 to p90 0.748). The stitched set contains zero
same-theme negatives (themeAgree 0.000 on all its negatives). The eval
instruments define same-theme as positive. Arm A's sibling dose is not thin
supervision, it is inverted supervision: thousands of examples teaching that
same-theme pairs near cosine 0.73 are not links.

The observed failure pattern matches that poison exactly: same-theme
positive scores fall (source-disjoint-same-theme 0.864 to 0.580,
identity-disjoint-same-theme 0.937 to 0.834), mid-band pairs blur both ways,
near-topic negatives ride the ambiguity to a 0.2157 false-link rate, and the
strata sweep degenerates to a near-zero threshold because the model can no
longer order paraphrase positives against near-topic negatives.

The floor made this worse in a specific way: it kept the below-0.75 same-theme
pairs and labeled them negative, while dropping (never labeling) the
above-0.75 ones, which are also same-theme. Of all possible uses of the
sibling pool, the compilation kept exactly the wrong half.

Why one label contradiction is so destructive is interpretation, offered as
interpretation: the contradiction sits on the decision boundary the eval
probes hardest (mid-band, near paraphrase pairs), and boundary-region label
noise costs disproportionately. The clean test is the falsifiable ablation in
section 5.

## 4. The hard-negative pool the tree should have mined exists, and was untouched

Random same-parent vs cross-parent cosine, per profile: cross-parent pairs
measure mean 0.357-0.360, p90 ~0.48, p99 ~0.58; 2.2-2.4 percent of cross-parent
pairs sit at cosine >= 0.55 and would make genuine near-topic hard negatives
(different theme, similar surface), thousands per profile. Arm A's
cross-cluster negative pool measured p90 0.478: the compiler sampled the
body of the cross-parent distribution and never targeted its tail. The true
hard negatives (different-theme, high-similarity) were mechanically available
in the same embeddings the tree was built from, and the sibling mechanism
was used instead.

## 5. Recommendation menu (founder decision; the hierarchy loop stays closed until one is taken)

1. Relabel or drop siblings. Every one of the 8,809 sibling pairs is
   same-theme; at theme granularity the tree's own structure says they are
   links. Cheapest change, directly targets the measured poison.
2. Mine hard negatives from the cross-parent tail (cos >= 0.55), not from
   siblings. The pool exists (2.2-2.4 percent of cross-parent pairs), and it
   is the correct analogue of the eval's near-topic negatives.
3. Label at the parent rung. Parents were measured 100 percent theme-pure on
   this corpus: a same-parent/cross-parent label rule would have matched the
   teacher's theme truth nearly perfectly. The finest rung is sub-theme
   structure; it is exactly the wrong cut for link labels, and it remains
   interesting for the hierarchy product, not for this task.
4. Optional, applies to either arm: add low-cosine same-parent positives
   (they exist below the floor band) to cover the eval's paraphrase-hard
   geometry; both arms currently teach only high-similarity positives, and
   the stitched arm's own mid-band share (0.41) says the ambiguity is still
   there to be won.
5. The falsifiable ablation, one kernel, same recipe: rebuild Arm A with
   changes 1-3 and re-run against the same 10-epoch stitched baseline. If
   the sibling poison is the cause, the parent-rung relabeling should recover
   most of the gate-2 gap; if it does not, the tree lane deserves to stay
   closed. This costs one kernel run of GPU quota and needs a founder
   ruling, since #75 is closed as measured.

What not to change: the recipe (identical both arms by ruling), the ladder's
theme recovery (it worked), the frozen encoder (both arms share it), and the
published verdict, which stands: stitched stays the default until the
ablation above is run and wins under the same fixed 0.01 rule.

Method note: measurements came from the committed tree receipts (level
assignments), the per-profile pair files (docDocCosine and per-side themes
recorded in every Arm A row), the corpus theme-truth files joined by docId,
and the saved per-profile embedding matrices; the eval-instrument cosines
were computed fresh with the tree builder's own pooling. The audit scripts
are session scratch (results/tmp-kaggle/, gitignored) and the numbers above
are the record.
