# Weft v2 linker research handoff: can a future linker recover the thread boundary? (2026-11-30)

This is a self-contained research brief for a deep-research agent investigating
a possible Weft v2 linker. It is written so the agent needs no prior session
context. Every claim is one of three things: a receipt on disk (path given), a
founder ruling (do not re-litigate), or a labeled open question. The research
goal, in the founder's framing: Weft v1 (W5-v5) saturates inside themes, so it
cannot grow a thread-level hierarchy; investigate possible updates for a Weft
v2 that could.

## Binding context (founder rulings)

- Product: Weft is the company brain. Knowledge unit = document/event, theme =
  knowledge, identity = erasure axis only. Gate 2 (heldout raw F1) is the
  binding generalist gate for any linker.
- Any v2 candidate is judged by the frozen four-clause win rule (ruled
  2026-11-30 for the hierarchy lane, same instruments): gate 2 heldout >
  0.8361 (stitched reference 0.8261 plus the 0.01 noise bar), gate 1 >=
  0.9502, strata >= 0.8940, gate 6 false links 0.0. A v2 that meets or beats
  W5-v5 on all four clauses is the entry ticket; thread recovery is the
  research target on top of it.
- Budget rules: zero paid API spend; local RTX 4070 Laptop GPU is the training
  host; Kaggle GPU quota refreshes 2026-12-05; Mistral API is pre-authorized
  but diagnostic-only, roughly $30 credit remains; LoRA is the likely
  fine-tuning shape for any base-model work.
- Artifact integrity: hash model.pt against the committed receipt
  modelSha256 before any run. The portable checkout's models directory once
  held a W4-v4 impostor; the true W5-v5 weights are sha256 82594ec2 (verified
  against three receipts). Score runs that contradict committed receipts are
  an impostor signal, not a finding.

## The instrument today (W5-v5 release linker)

- Architecture: MiniLM-L6 frozen base plus a link-logit MLP head, trained on
  teacher-compiled stitched pairs (145,883 pairs).
- Score: link score = 0.5*(sigmoid(link_logits(a,b)) +
  sigmoid(link_logits(b,a))), pooled from encode()["pooled"].
- Release receipt: `results/weft-v5-gate-evaluation.json` (modelSha256
  82594ec2, gate 1 within coverage 0.9564, gate 2 heldout raw F1 0.8160,
  strata-paraphrase link head 0.9145, gate 6 false-link rate 0.0). The
  stitched reference pair for the win rule (gate 2 0.8261) is the stitched v2
  kernel receipt; both are disclosed here because they are different
  instruments and a v2 spec must say which one it compares against.

## Measured facts a v2 must explain (all from committed receipts)

1. The score space separates themes cleanly but saturates inside them.
   Exhaustive same-theme scoring (the lane built it, ~3.8M pairs per
   profile, three profiles, `results/weft-hierarchy-inputs-v5/*-pairs.npz`):
   hospital 39.8 percent and municipal 40.9 percent of same-theme pairs score
   exactly 1.0 (regional 25.4 percent); same-theme means 0.90, 0.90, 0.86;
   73 to 81 percent of same-theme pairs score >= 0.9. Cross-theme pairs are
   far away (prototype slice mean 0.383). The theme line is sharp in the
   score space; the thread line is not.
2. The training distribution explains a large part of that saturation.
   The stitched training set holds 889 same-theme-different-incident
   negatives out of 145,883 pairs (0.6 percent: 463 near-topic, 99
   compliance, 266 non-knowledge, 61 private-unit-cross). The linker was
   never taught within-theme discrimination at scale. This is the single
   most actionable fact for a v2: the hard-negative pool now exists.
3. The tension a v2 must resolve: curated near-topic negatives score low
   (receipt-recorded source-disjoint-near-topic mean negative 0.3562 on the
   heldout instrument, 100 pairs) while 25 to 41 percent of arbitrary
   same-theme pairs score exactly 1.0. Two readings, both untested: either
   the teacher-curated negatives sample a narrow slice of the thread
   boundary the linker did learn, or the heldout instrument is
   unrepresentative of the same-theme population. Which population is real
   decides whether v2 is a retraining problem (reading A) or an instrument
   problem (reading B). This is the opening research question.
4. The saturation killed two linkage rules, measured. Under exhaustive
   coverage, average linkage chains whole themes into blobs (operative
   purity 1.13 to 2.68 percent); complete linkage produces bimodal
   clusters (most size 2 to 3, but max 356 to 470 units) with operative
   purity 1.20 to 7.75 percent across 30 theme rungs, versus the pre-ruled
   proceed gate of > 50 percent. Receipts:
   `results/weft-hierarchy-inputs-v5/*-hierarchy-complete.json` (all three
   profiles) and `*-hierarchy.json` (municipal, average linkage). Verdict
   note: `2026-11-30-linker-hierarchy-lane-verdict.md`.
5. Prototype slice geometry (real W5-v5, hash-verified, throwaway branch
   208c9fb): same-thread positives mean 0.919, same-theme-different-incident
   pairs mean 0.729 and bimodal, cross-theme 0.383. The near-topic mode
   overlapping the positives is the raw material of the blob problem.

## What a v2 already has that v1 never had

- The exhaustive same-theme score pool: ~3.8M linker-scored pairs per
  profile with thread ground truth via union-find threads
  (`*-pairs.npz`, `*-threads.json`, `*-units.json`). This is exactly the
  within-theme hard-negative goldmine the stitched set lacked. Dose design
  from this pool is a sampling problem, not a generation problem.
- A measured warning about dose design: the AB3 arm (tree lane) shows that
  adding text-hard negatives can buy gate-6 improvements with a gate-2
  regression (0.7393 to 0.7016 across AB2 to AB3), so a v2 hard-negative
  dose must be balanced against the binding gate, not dumped in.
- The similarity-gate signature as a measured failure mode: a student whose
  scores track frozen cosine monotonically has learned surface similarity,
  not the thread relation (AB3 addendum,
  `2026-11-30-parentlabel-text-ablation-verdict.md`). A v2 must be checked
  against this signature, not just the gate numbers.

## Research questions, in priority order

1. Where does the saturation come from? Candidate causes: training
   distribution (fact 2), head capacity, loss shape on saturated positives,
   sigmoid clipping of large logits. Cheap diagnostics that need no
   training: pre-sigmoid logit histograms on the exhaustive pool, per-stratum
   score histograms, the fraction of exact-1.0 pairs that are also
   same-thread (if most exact-1.0 pairs are genuine same-thread positives,
   saturation is partly correct behavior, not pure error).
2. Reading A versus reading B on fact 3: sample the exhaustive pool around
   the curated negatives' texts and measure whether the boundary is narrow
   but sharp or absent. This decides the v2 thesis.
3. If reading A: design a v2 training dose from the exhaustive pool
   (hard-negative fraction, stratum balance, dose caps) that meets the frozen
   four-clause rule, then ask the hierarchy question again with the existing
   agglomeration module (it is built, tested, and committed:
   `scripts/build-weft-linker-hierarchy.py` plus the inputs runner
   `scripts/prepare-weft-hierarchy-inputs.py`; both linkage rules are one
   flag away).
4. If reading B: the heldout instrument needs a same-theme hard-negative
   bucket drawn from the exhaustive population, which changes every gate
   comparison ever recorded; that is a founder decision, not an agent one.
5. Architecture questions only after 1 to 4: is a scalar symmetric pair
   score the right instrument for thread membership at all, or does the
   thread relation want a different head (contrastive within-theme,
   multi-label thread assignment)? No measurement exists either way; do not
   let this question preempt the cheap diagnostics.

## Prior negative results to respect (do not re-propose)

- Three tree arms lost under the same frozen rule (graph-aware 0.6653,
  parent-label string-space 0.7393, parent-label text-space 0.7016 on gate
  2, versus stitched 0.8261). The mechanism is measured: the tree predicate
  collapses same-thread and same-theme-different-incident, which the exam
  probes as its hard axis. Any v2-adjacent label rule that cannot produce a
  within-theme negative is dead on arrival.
- Neighborhood prefilters (top-K cosine plus BM25, K=50) cover only ~10
  percent of same-thread positives on this corpus: it is deliberately
  paraphrase-hard, positives are theme peers, not near neighbors. Candidate
  generation must be exhaustive within theme (it costs minutes on the local
  GPU, ~600k pairs per 5 seconds).
- Agglomerative clustering in frozen-encoder text space cannot recover the
  theme partition (string-space bug history,
  `2026-11-30-string-space-tree-bug.md`); encoder-side clustering is not a
  v2 route. The thread relation is only recoverable from a trained linker
  or the teacher, both of which are pair instruments.

## Artifact index

- Release gate receipt: `results/weft-v5-gate-evaluation.json`
- Exhaustive pools and hierarchy receipts: `results/weft-hierarchy-inputs-v5/`
- Agglomeration module and tests: `scripts/build-weft-linker-hierarchy.py`,
  `test/weft-linker-hierarchy.test.js`
- Inputs runner: `scripts/prepare-weft-hierarchy-inputs.py`
- Lane verdict: `docs/research-notes/2026-11-30-linker-hierarchy-lane-verdict.md`
- Tree-lane history: `2026-11-30-parentlabel-text-ablation-verdict.md`,
  `2026-11-30-string-space-tree-bug.md`,
  `2026-11-30-graphaware-vs-stitched-ab-verdict.md`
- Prototype slice: throwaway branch 208c9fb
- Spec and amendments: GitHub issue #80 (closing with the measured verdict)
- Stitched training set: `results/weft-training-pairs-fullscale-live-v5/`
  (train.jsonl.gz contiguous blocks: regional 0 to 48,639; hospital 48,640
  to 97,241; municipal 97,242 to 145,882; university-campus held out)

Status: research capture. No v2 training run is approved or scheduled; the
downstream benchmark lane (Stack Exchange corpus, Qwen and LFM3) proceeds on
stitched data regardless, per the founder's sequencing.
