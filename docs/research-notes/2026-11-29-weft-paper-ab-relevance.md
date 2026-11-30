# Weft paper vs the graph-aware/stitched A/B: is the A/B relevant to the paper? -- 2026-11-29

Question put to this note: the founder believes all development and testing is
done, and that the A/B in
`.claude/worktrees/corpus-v5/docs/research-notes/2026-11-29-graph-aware-vs-stitched-ab-handoff.md`
is not a relevant test for the Weft paper. Verdict below: **the founder is
correct on relevance, partially correct on "all testing is done"** -- one
paper-facing placeholder (the paraphrase-hard bucket) already has settled
numbers from the #59 lane that can fill it from committed ledgers, but that is
a filling task the paper already anticipated, not a dependency on the A/B.

## 1. What the A/B actually is (facts from #75 and the handoff)

- Issue #75 (`gh issue view 75 --repo gegearsyah/versieve`):
  "Theme-hierarchy lane: recursive agglomeration with level-stops and
  hard-negative mining, gated on the stitched-vs-graph-aware benchmark." The
  binding gate written into the issue: "Benchmark first: graph-aware versus
  stitched pair compilation, same corpus, same recipe, same gate suite, one
  Kaggle kernel run, zero API spend. **The hierarchy lane starts only if the
  graph-aware dataset beats the stitched one** against the v5 floor
  (within-coverage 0.9564, held-out 0.8160)."
- The handoff doc (section 1, lines 1-20) states the mission: "run both arms
  in one Kaggle kernel, produce the verdict receipt, and post the binary
  result on issue #75. Zero API spend, no release cut, no hierarchy build."
- The A/B spec
  (`.claude/worktrees/corpus-v5/docs/research-notes/2026-11-29-graph-aware-vs-stitched-ab-spec.md`,
  sections 1-2) frames the hypothesis: tree-adjacency hard negatives teach the
  head to separate theme-adjacent negatives (the mid-band geometry: 1,713
  negatives in [0.45, 0.5) per the gate-3/4 diagnosis). Arm B is the shipped
  stitched v5 train set untouched; Arm A recompiles pairs from a theme tree.
  The winner decides **which pair-compilation recipe a future hierarchy lane
  uses**, nothing else.
- Section 7 of the handoff forbids the A/B from touching `release/`, and its
  section 3 explicitly bans measuring anything about trained-with-ness. If the
  A/B loses, the outcome is "#75 closes as 'graph-aware dataset did not win,'
  published as a measured negative result" (handoff section 7.1).

So: the A/B measures **corpus/pair-compilation quality for a future
theme-hierarchy build**, not the Weft paper's claims.

## 2. What the paper actually claims (facts from the .tex)

`paper/versieve-weft-theme-linking-benchmark.tex` (main worktree) claims, all
anchored to ledgers:

1. Ruled theme-linking gate on the W1 synthetic estate: pooled-cosine 0.9989
   vs size-matched static baseline 0.9973 on `identity_disjoint` (abstract,
   sections 1 and 4) -- settled, ruled 2026-11-28, recorded `ruled-passed`
   (tex line 158).
2. LTT abstention certificate: threshold 0.5000 at alpha 0.05 and 0.10, 16.1
   percent coverage, test-half 0.0683 false merges (section 5) -- settled.
3. Identity as a measured probe property: H2 MLP above chance on all
   conditions including the fp32 control (section 6, Table h2) -- settled.
4. Honest limits: BM25 scores 1.0 on the gate bucket; the OOD tripwire is
   style-blind; transfer is partial (section 7) -- settled.
5. The claim audit over 40 traced claims (section 8) -- settled.

## 3. The three-way split the founder asked for

### (a) Facts the paper needs that are already settled

- The four #59 asks are delivered and closed out in the #59 completion comment
  (`gh issue view 59 --comments`, "The W5-v5 end-to-end lane is complete"):
  estate extension classes (679 pairs, six classes, three profiles), held-out
  university-campus profile, retrain on the extended corpus (145,883 pairs,
  seed 20261130, ledger entry 7), erasure receipts (six private-unit byte-diff
  receipts). PR #76 and
  `.claude/worktrees/corpus-v5/docs/research-notes/2026-11-29-w5-v5-stage-close.md`
  carry the detail.
- **The paraphrase-hard bucket the paper leaves as a placeholder is already
  measured.** Tex lines 165-172 reserve two visible placeholders and the
  comment says to fill them "only when the paraphrase-hard bucket lands in a
  committed results ledger". It has landed: the #59 completion comment reports
  gate 5 pass with "strata: link head **0.9145** vs BM25 **0.8101**;
  compliance: **0.9167** vs **0.3929**", which is exactly the
  learned-theme-linking-vs-lexical-overlap separation the placeholder awaits
  (BM25 collapses on compliance, stays partial on strata). The paper's limits
  section (tex line 222) says "a paraphrase-hard stratum is the follow-up that
  separates learned theme linking from vocabulary agreement" -- the follow-up
  exists and its numbers are in the #59 thread and the v5 results ledgers.
  This is filling work from settled data, not new testing.
- The optional head-retrain arm placeholder (tex lines 169-172) is explicitly
  optional per #59 ("This is a follow-up, not a release dependency") and is not
  the A/B either.

### (b) What the A/B was designed to decide

One binary question, gating a **future** lane (#75, the theme-hierarchy loop):
does a theme-tree-compiled pair set beat the stitched compiler set on the same
corpus, same recipe, same seed? Spec
`2026-11-29-graph-aware-vs-stitched-ab-spec.md` section 1 states the outcome
feeds the hierarchy lane's start/no-start; handoff section 7 post-run actions
are "comment the verdict on issue #75" and close or open #75 accordingly. The
memory record agrees: "hierarchy loop gated behind the A/B result"
(memory/theme-hierarchy-ab-spec-deferred-until-59-lands.md).

### (c) Does the paper depend on the A/B outcome?

**No.** The paper's benchmark is the W1 synthetic estate shootout plus the
W4-v4 shipped specialist artifacts (tex section 4: 240-doc estate, section 3:
v4 corpus 48,000/2,000 pairs). Not one experiment in the paper reads an A/B
number. The v5 numbers the paper could adopt live in the #59 lane, which
completed before the A/B spec was cut and is independent of its result. The
A/B retrains two heads on the v5 corpus for the #75 decision; its arms are not
the shipped release recipe, and the handoff itself bans claiming anything about
the 20-epoch release recipe from the 10-epoch A/B arms (section 7, last
bullet). The only scenario in which the A/B touches the paper: a future
hierarchy paper (the #75 lane), not this one.

## 4. The one correction to record

"All development and testing is done" holds for everything the paper claims
today, with one exception inside the paper itself: the two visible
`\todo` placeholders (tex lines 168 and 172). The paraphrase-hard one can and
should be filled from the settled #59 strata/compliance numbers and a committed
results ledger, which closes the paper's own promise that the bucket "will be
filled only when it lands in a committed results ledger." The head-retrain
placeholder is optional by #59's own scoping and can stay a stated-optional
limit. Neither needs the graph-aware/stitched A/B.

## 5. Bottom line

The A/B is a gate for the future theme-hierarchy lane (#75), built on corpus
compilation over the v5 estates. The Weft paper is a benchmark paper about the
specialist on the W1/W4 estate. Different instruments, different corpora, no
shared metric. The founder's relevance judgment is correct; the only
paper-side action outstanding is filling the paraphrase-hard placeholder from
the already-settled #59 measurements.

## 6. Sources

- Handoff: `.claude/worktrees/corpus-v5/docs/research-notes/2026-11-29-graph-aware-vs-stitched-ab-handoff.md`
- Spec: `.claude/worktrees/corpus-v5/docs/research-notes/2026-11-29-graph-aware-vs-stitched-ab-spec.md`
- Issue 59 (body and all 8 comments): https://github.com/gegearsyah/versieve/issues/59 via `gh issue view 59 --repo gegearsyah/versieve --comments`
- Issue 75 (body, zero comments): https://github.com/gegearsyah/versieve/issues/75 via `gh issue view 75 --repo gegearsyah/versieve --comments`
- Paper: `paper/versieve-weft-theme-linking-benchmark.tex` (main worktree)
- v5 stage close: `.claude/worktrees/corpus-v5/docs/research-notes/2026-11-29-w5-v5-stage-close.md`
