# Why gates 3 and 4 were not met: the measured verdict — 2026-11-29

The founder asked whether the gate 3 and gate 4 shortfalls are a data problem,
a training problem, a model problem, or something else. This note answers with
measurements, not reasoning alone: `scripts/diagnose-weft-v5-gate34.py`
re-scored the v5 eval with the fp32 specialist, reproduced the conformal
sweep at the shipped seed, unpacked the OOD bank from the shipped int4
artifact, and compared coverage-eval and heldout documents in the base
embedding space. The receipt is
`results/weft-v5-gate34-diagnosis.json`; every number below is mechanically
computed from it or from the committed export and gate receipts.

## 1. Gate 3 verdict: a target-and-rule problem, plus one structural model property

### 1a. The 60 percent coverage target is unreachable by construction

The eval is 6,593 pairs with 1,314 positives: a 19.93 percent positive rate.
The conformal rule answers only above-threshold pairs (auto-merge); it never
answers "no link." So its coverage is bounded by the positive rate plus
whatever negatives the false-merge bound tolerates. Measured on the full eval:
the highest coverage with false-merge rate at or under 0.05 is **19.35
percent** (threshold 0.5012) — below even the positive rate, because the
bound already spends its budget at that point. A *perfect* model could not
reach 60 percent auto-merge coverage on this eval; 80 percent of the eval
pairs are negatives, and auto-merging negatives is a false merge by
definition. The gate as written measures a property the rule cannot have on
this data mix. That is a spec problem, not a quality problem.

The receipt also records what 60 percent coverage would cost under the
shipped rule: the threshold would have to drop to 0.0 (answer everything),
with a false-merge rate of 80.1 percent. There are no intermediate
thresholds to stop at.

### 1b. The same scores reach the aspiration under a two-sided rule

Recomputed from the same score vector, no retraining: auto-merge at the
false-merge-0.05 threshold (0.5012), auto-reject below 0.45, abstain in
between. Measured: 1,276 auto-merged (63 false merges, 4.9 percent), 3,001
auto-rejected (20 false rejects, 0.67 percent), 2,316 abstained. That
answers **64.9 percent** of pairs — above the 60 percent aspiration — with
the identical model and identical scores. This is a computed reading from
the receipt, not a shipped rule; it says the limiting factor is the
one-sided rule design, not the model.

### 1c. The one genuine model property in the mix

The head's scores are sharply three-clustered: 2,259 negatives at the
bottom (under 0.05), 1,038 positives at the top (over 0.95), and a dense
mid-band **piled on the 0.5 boundary** — 1,713 negatives in [0.45, 0.5),
542 more in [0.5, 0.55), and 107 positives stranded under 0.5. The mid-band
negatives are the compiler's theme-different negatives
(identity-disjoint-theme-different: 875 below plus 260 above the boundary;
identity-matched: 794 plus 243). These are the hard, theme-adjacent cases
the whole lane exists to separate, and the head is *uncertain* on them:
its confidence collapses exactly on the task's hard core. This is real and
it is the secondary reason coverage cannot grow — any threshold below the
boundary admits that block and the false-merge bound breaks.

It is also not new and not a training-volume problem: the W4 export measured
the same bimodal geometry and the same thin coverage (16 percent there,
certified at the same 0.5 boundary), on a corpus four times smaller. Doubling
data again would not move a score distribution that already has 145,883
training pairs of these same classes. The conformal-reproduction numbers in
the receipt (coverage 0.2202 at alpha 0.05, false merges 0.1033; 0.2921 and
0.3178 at alpha 0.10) match the export receipt to rounding, so the
instability at alpha 0.10 is visible in both: a slice of the negative block
scores within 0.0012 *above* the boundary, so the calibration and test
halves get wildly different false-merge rates depending on where that spike
lands. The certificate's binomial exchangeability assumption is strained by
this block structure; the bound is a calibration-draw guarantee, and the
test-half numbers are wide-noise point estimates, exactly as the W4 note
recorded.

### 1d. Gate 3 ruling

Not a data problem (the corpus has 145,883 pairs of exactly these classes),
not a training-recipe problem (the W4 recipe and seed produce the same
geometry), and the model is *good* at the property the gate really cares
about (max-F1 0.9337 on this eval at the usable level). It is, in order:
a **rule-spec problem** (one-sided auto-merge coverage cannot exceed the
positive rate; the two-sided reading reaches 64.9 percent with the same
model), then a **structural head-confidence property** on theme-adjacent
negatives that has been present since W4. Fix directions: ship the
two-sided rule (cheap, no retraining), and treat boundary-confidence on
theme-different negatives as its own measured seam if the abstain band
ever needs to shrink.

## 2. Gate 4 verdict: an instrument problem with three measured defects, not data or training

### 2a. Defect one: the statistic is not per-document

`ood_threshold_from_eval` in `scripts/export-weft-quantized.py` ravels the
(document x centroid) similarity *matrix*, so the shipped threshold (0.1338)
is the 5th percentile of all 10.19 million doc-centroid similarity entries,
and the reported "flag rate" (0.061 on the heldout) is the fraction of
*entries* below it — not the fraction of documents. The docstring says a
document passes when its similarity to the bank is at or above the
threshold; the code measures something else. Measured under the documented
per-document reading (max similarity per doc): **every** document in both
the coverage eval and the heldout passes — minimum doc-max similarity 0.304
versus the 0.1338 threshold; the per-document flag rate is 0.0 on both
sets. The doc-level tripwire as shipped is inert: it would never flag any
English document. No runtime consumer of the threshold exists in the repo
yet, so no shipped behavior is wrong today; the correction lands before the
seam reads it. The wording in the stage note, the v5 model card, the PR, and
the #59 comment said "flags 6.1 percent of documents"; that is corrected
here and in the card: the number is an entry-level distribution statistic.

### 2b. Defect two: the shipped bank is sign-quantized, not int8

`pack_ood_bank` computes `rint(centers / scales)` where the division result
is already in [-1, 1], then clips to ±127 — the clip can never engage, so
every packed entry is exactly -1, 0, or 1. Verified mechanically: 100
percent of the entries in the bank shipped inside the v5 int4 artifact are
in {-1, 0, 1}. The export calibrated the threshold against the true fp32
k-means centroids, but the artifact carries this collapsed copy; a consumer
scoring documents against the shipped bank measures against distorted
centroids. The measured consequence: against the shipped bank the coverage
eval's entry-level pass rate at the shipped threshold is **78.4 percent**,
not the calibrated 95; the entry 5th percentile moves from the calibrated
0.1338 to 0.062. The v4 artifact (pinned in the v1 release manifest) was
packed by the same function and carries the same defect; its file is not on
this disk to re-verify, so that last sentence is code-identity reasoning,
labeled as such. The export's *own* pass and flag numbers (95 and 6.1
percent) were computed against the true centroids, so they are internally
consistent; the bug is between the calibration and the artifact.

### 2c. Defect three (the real "why"): the frozen base carries no org-profile signal

The tripwire's design premise is that out-of-coverage documents look distant
in the frozen base's embedding space. Measured: heldout (university-campus)
documents sit at mean 0.5905 cosine to their nearest coverage document
(5th percentile 0.4430), while coverage documents sit at mean 0.6822 to
their nearest coverage neighbor (5th percentile 0.5248). The heldout cloud
is shifted, but its low tail sits well inside the coverage spread — the
frozen general-purpose base reads registrar-and-facilities prose and
logistics prose as the same kind of English. The entry-level distribution
shift the export measured (6.1 percent of entries below the calibrated
threshold versus 5.0 percent on coverage) is the same faint signal. The
profile shift is real, but it lives where the *head* operates: gate 2
measures it (heldout F1 0.8160 against within-coverage 0.9564). The
tripwire looks in the wrong layer, and no amount of corpus data or
retraining of the heads changes what the frozen base encodes.

### 2d. Gate 4 ruling

Not a data problem (the shift exists in the data; the head sees it), not a
training problem (the base is frozen by design and the heads are not what
the tripwire reads). It is an **instrument problem**: the per-document
semantics were never implemented (ravel defect), the shipped bank is a
distorted copy of the calibration bank (packing defect), and the design
itself watches a layer that carries almost no org-profile signal
(architecture defect). Fix directions, in order: repair `pack_ood_bank`
(multiply by 127 before rounding; re-export and re-pin the artifacts),
report the per-document flag rate alongside the entry-level statistic, and
route out-of-profile detection through the head's score-margin distribution
(the low-margin review hooks already recorded as the seam for exactly this),
which is the layer where the 0.8160-versus-0.9564 gap already lives.

## 3. The one-paragraph answer

Neither shortfall is a data or training problem, and neither is the model
failing at its job. Gate 3 asks a one-sided rule for a coverage number that
arithmetic forbids at a 19.9 percent positive rate (19.35 percent is the
measured ceiling at the 0.05 bound); the same scores answer 64.9 percent of
pairs under a two-sided rule, so the fix is rule design, not retraining.
The one model contribution is a real, structural, W4-inherited property:
score confidence collapses on theme-adjacent negatives, exactly the task's
hard core. Gate 4 fails because the tripwire instrument is broken three
independent ways — entry-level instead of per-document statistics, a
sign-quantized bank that disagrees with its own calibration, and a frozen
base whose geometry does not encode org profile — while the actual profile
signal measurably exists one layer up, at the head. Both fixes are
instrument work, and the two-sided abstain rule is the only one of them
that changes a gate number.

## 4. Founder ruling, 2026-11-29: gate 4 retires, gate 2 is the binding
generalist gate (option B prime)

The founder ruled after reading sections 1 through 3 and pushing one level
further than the diagnosis note's recommendation: Weft is visioned as a
generalist theme-linking product ("whether this knowledge makes sense, not
whether it trained with it"), eventually for use beyond company-internal
estates. The ruled reading of the measurements:

- The question "does this knowledge connect to that knowledge" is what the
  head answers, and gate 2 measures exactly that on knowledge the model was
  never trained on. Gate 2 (raw F1 on the never-trained profile, bar 0.75,
  stretch 0.90) is the binding generalist gate from this ruling forward.
- Gate 4 (the tripwire must flag out-of-coverage profiles) retires as a
  gate. The profile-detection mindset belongs to a specialist framing the
  product is not taking; the honest path to a stronger generalist number is
  data breadth, not detection machinery.
- The tripwire stays as a sanity check for genuinely foreign input only
  (another language, garbage, corrupted text), with its two defects fixed
  (issue #77 items 1 and 2); no confidence monitor is built.
- The instrument repairs that survive the ruling are issue #77 items 1
  through 3: the bank packing fix, the per-document statistics, and the
  two-sided abstain rule with its own certificate. Item 4 (the gate
  redefinition proposal) is resolved by this ruling.
- The measured caveats travel with the ruling: gate 2's evidence is one
  sibling profile (same generator, same language, same formats) at 0.8160,
  the stretch was not reached, and the corpus is synthetic; breadth claims
  grow only as more diverse profiles are added to the corpus.

Recorded as ruled, decidedBy founder, 2026-11-29. The hierarchy lane's
sequencing (2026-11-29-theme-hierarchy-idea-capture.md section 5) is
unchanged by this ruling: the graph-aware versus stitched A/B is the next
lane, and its spec now has a floor to beat: the stitched v5 numbers in the
stage note.

Addendum, same day, the founder's own framing of why the retired mindset
was never Weft's job: any "was the model trained with this kind of
document" rule belongs to a bigger downstream generalist model that is
genuinely trained on the data this product produces (the graph-grounded
standalone-knowledge training data Versieve's pipeline is the point of).
Weft links knowledge; it never detects, claims, or gates its own
trained-with-ness. That property lives one product layer downstream, in
the generalist that consumes the extracted corpus, and it is not work in
this repo's scope.
