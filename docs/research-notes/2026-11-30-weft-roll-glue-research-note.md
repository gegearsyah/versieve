# Weft roll-glue research: does connective text between linked units make the corpus easier to learn (2026-11-30)

The honest headline up front: the literature proves the half Weft already
does, grouping related content into one training sequence, but no prior work
anywhere tests the founder's new half, short connective text inserted between
chunks so the corpus reads as a roll. The idea is therefore testable and novel,
not settled. The measured effect sizes for adjacent levers (grouping, ordering,
rationale augmentation) are single-digit percent, so the honest prior is a
small positive or a zero, and the strongest mechanism is not readability at
all, it is restated relations (the same paraphrase redundancy the corpus is
already deliberately paraphrase-hard about). A three-arm experiment on the
existing #83 instrument decides it for roughly the cost of one more LoRA arm.

This note grounds the idea from issue #82's comment thread. It is a research
capture: no glue arm is approved or scheduled, and the downstream benchmark
lane proceeds on stitched data per the founder's sequencing.

## The idea, in the founder's framing

Weft currently groups and orders units: within a theme the complete-linkage
components become documents, units inside a component follow createdAt order,
and each unit is joined as a `## theme / type` headered fragment
(`scripts/build-weft-se-assembly.py`). The new vision adds a small amount of
connective text at the seams between adjacent units so the sequence reads like
a continuous roll, the way training corpora read when they are genuine
continuous prose rather than stitched fragments. Two founder rules shape it:

1. Glue only at genuine seams. Units that were already contiguous in the
   same section (a long paragraph split into units) already read as a roll
   and get no glue. In the Stack Exchange corpus nearly every boundary is a
   seam, because units are single question or answer fragments from
   different threads.
2. Glue is judged on the overall chunk texts, never on the header. The
   `## theme / type` header is not the point and must not become the point;
   the glue generator reads the two adjacent unit texts and states the
   relation the content carries. The header may not even be shown to the
   generator.

## What the literature does establish

Each strand is verified against its source, not recalled from memory.

1. Grouping related content into one training sequence helps, with the
   largest measured effect of any adjacent lever. In-context pretraining
   (Shi et al. 2023, arXiv:2310.10638) packs related documents into the same
   context instead of unrelated ones and reports +8 percent in-context
   learning, +15 percent reading comprehension, +16 percent faithfulness to
   prior context, +9 percent retrieval augmentation. This is Weft's existing
   thesis, measured. The roll-glue question is strictly the next variable:
   given the same grouping, does discursive connection add anything beyond
   adjacency?
2. Ordering as an efficiency lever is real but single-digit. Curriculum
   ordering (Zhang et al. 2025, arXiv:2506.11300) cuts training steps 18 to
   45 percent with sustained gains up to 3.5 percent across 200 models; a
   two-phase data recipe (Feng et al. 2024, arXiv:2412.15285) beats random
   ordering by 3.4 percent; text simplification plus ordering in
   data-constrained pretraining (Roque and Velasco 2025,
   arXiv:2509.24356) helps and interacts with model scale. Nothing here
   promises a large effect, and strategies do not always generalize.
3. Readability per se is a weak lever, and this is the strongest argument
   against a naive version of the hypothesis. MLMs pretrained on
   word-order-shuffled text still perform well downstream (Sinha et al.
   2021, arXiv:2104.06644): local syntactic coherence is not what teaches
   models, distributional co-occurrence of related content in the same
   context is. If glue only makes the text read nicely, the prior is near
   zero. The hypothesis should be reframed accordingly, in section
   "Mechanisms".
4. Explanatory synthetic text has strong positive evidence at small scale,
   with a quality condition. Textbook-style synthetic data carried phi-1, a
   1.3B model, to 50.6 percent HumanEval (Gunasekar et al. 2023,
   arXiv:2306.11644; Li et al. 2023, arXiv:2309.05463), and TinyStories
   (Eldan and Li 2023, arXiv:2305.07759) shows tightly constrained synthetic
   text lowers the scale needed for fluency. Rationale-augmented training is
   the closest cousin of glue: rationales as extra supervision let a 770M
   T5 beat a few-shot 540B PaLM with less data (Hsieh et al. 2023,
   arXiv:2305.02301), and mined implicit rationales added 3.9 percent across
   seven reasoning benchmarks (Jiang et al. 2024, arXiv:2410.01044). But the
   evidence is mixed at the margin: in the clinical setting, adding more raw
   reports beat adding rationales, and low-resource gains were inconsistent
   (Metzner et al. 2025, arXiv:2507.21302). Glue quality and dose matter;
   poorly grounded explanation dilutes.
5. Small unique corpora tolerate a few epochs, not more. Repeating data for
   up to four epochs is nearly free, after which the value of extra compute
   decays to zero (Muennighoff et al. 2023, arXiv:2305.16264). A company
   brain is exactly this regime. Glue is a way to spend the same facts in
   more surface forms, which is one of the few levers that helps in it.

## The gap

arXiv searches over discourse coherence, connective or transitional text
insertion between documents, and sentence-ordering effects on training
return no paper that tests inserted connective text between chunks of a
training corpus as a corpus-assembly intervention. The nearest neighbors
change the objective rather than the corpus (CONPONO, Iter et al. 2020,
arXiv:2005.10389, a discourse-aware pretraining objective) or the packing
(Shi et al. above). The roll-glue idea is unclaimed territory. That is
either an opportunity or a warning that the effect is too small to publish;
the receipts will tell which.

## Mechanisms, ranked by literature support

H1, restated relations (best support). Glue restates the relation between
adjacent units in new words. Each fact's relation to its neighbors then
appears in multiple surface forms, which is paraphrase redundancy, the same
property the corpus is deliberately built hard on. Support: strand 4
(rationales as supervision) and strand 5 (surface variation as the small
data lever).

H2, attention bridge (moderate support). Connectives reduce the abrupt
topic jump at seams, letting the model carry state across boundaries it can
also use at inference. Support: Shi et al.'s +16 percent faithfulness to
prior context is the same direction, though their variable was packing, not
connectives.

H3, coherence null (the honest null). At fixed grouping, adjacency already
carries the signal and glue is stylistic. Support: Sinha et al. (coherence
is a weak lever) and the clinical rationale result at the margin. If H3 is
true, a glue arm measures within noise of the weft arm.

## Constraints the design must respect

1. Erasure. Glue absorbs content from both adjacent units, so it can fuse
   two identities into one span. Under the amnesiac corpus mechanism, glue
   must be stored, indexed and erased as a unit seam (it dies with the
   unit), never regenerated on demand, and never span units owned by
   different identities (the same reason private-unit-cross negatives
   exist in the stitched set).
2. Determinism. LLM-generated glue is non-deterministic. The corpus
   contract is deterministic regeneration, so glue must be generate once,
   store, hash, and treat the stored text as data. The receipt carries the
   glue hashes, never the text.
3. No false relations. Glue may only restate relations supported by the two
   unit texts. A hallucinated connective is a false fact injected into the
   training corpus, which is strictly worse than no glue. The generator
   prompt must forbid new claims, and a sampled audit belongs in the
   receipt.
4. License. Stack Exchange unit text is CC BY-SA; glue derived from it is
   derivative and stays under the never-commit rule the SE corpus already
   carries.
5. Gates. The current assembly gates pin the three arms to an identical
   unit multiset, per-document unit-count sequence and total chars. A glue
   arm keeps the unit multiset but not total chars, so the shape gate needs
   a ruled amendment for the fourth arm, or the comparison is run as
   matched-token pairs (section below).
6. Budget. Glue generation is corpus construction, not a diagnostic, and
   the issue's budget rules cap paid API spend. Mistral API use for glue
   generation is a founder decision; a local generation pass on the RTX
   4070 (Qwen class) is the zero-spend alternative and keeps everything
   on-instrument.

## Weft's role changes: judge becomes component

Without glue the linker only shapes ordering, so a wrong score costs a
misplaced neighbor, which is noise. With glue the linker's score decides
where synthetic text asserting a relation gets written, so a false link
becomes a fabricated bridge between two different knowledges, stated in
fluent prose, inside the training corpus. Error severity changes kind, and
gate 6 (false links 0.0) starts to matter for corpus content, not just the
gate receipt.

Seam selection also inherits the #82 saturation directly: 25 to 41 percent
of arbitrary same-theme pairs score exactly 1.0, so no score threshold can
rank which same-theme seams deserve glue. Score-based seam selection inside
themes is therefore not possible at current Weft capability, and the design
demotes the linker to a coarse gate instead:

- the linker only nominates candidate seams, strictly inside
  complete-linkage components (every cross pair cleared the threshold; the
  hierarchy verdict receipts show these are mostly size 2 to 3, small and
  verified), never theme-wide score ranking while saturation stands;
- the glue generator is the fine judge: it reads both adjacent unit texts
  and may only restate a relation both texts support, or return no glue.
  The no-glue rate is a first-class receipt stat.

The paraphrase and surface-component asymmetry is not hypothetical, it is
measured on this corpus in both directions. Same knowledge in different
surface form scores low (paraphrase-hard positives: top-K cosine plus BM25
prefilters covered only about 10 percent of same-thread positives), and
different knowledge sharing surface components can score exactly 1.0 (the
similarity-gate signature from the AB3 addendum, and the blob problem in
the exhaustive pools). The score space conflates knowledge relation with
surface form both ways, which is the reason the glue arm must be
content-judged rather than score-judged.

## Proposed experiment (fits the #83 instrument, local budget)

Arms, all from the same train-side unit multiset and the same weft grouping
and order:

- A, weft: the current assembly, unchanged (the baseline the lane already
  runs).
- B, weft-roll: identical to A plus one to two sentences of glue at
  component-internal seams (complete-linkage components only, no
  theme-wide score ranking). Glue is drafted once by a base local instruct
  model (never the fine-tuned student; a single stored pass alongside the
  original units is the pattern that avoids model collapse, Shumailov et
  al. 2023, arXiv:2305.17493), conditioned on both adjacent unit texts only
  (headers withheld), must restate a relation both texts support or return
  no glue, and is stored and hashed with the no-glue rate reported. The
  linker then verifies each kept draft: the glue is scored against both
  endpoint units and dropped if it fails to stay related to either. The
  linker cannot be the generator itself (frozen MiniLM-L6 is a 22M
  parameter bidirectional encoder with a link head, no decoder; that is an
  architecture-class mismatch, not a size problem), but judging relatedness
  of a draft against its two endpoints is exactly its measured capability,
  so the division of labor is: the linker nominates and verifies, the
  generator drafts.
- C, weft-filler: identical to A plus length-matched neutral filler text at
  the same seams (repeated boilerplate with no content). This separates
  "more tokens" from "connective content"; without it a B-over-A win is
  uninterpretable.

Two checks answer the founder's header concern directly:

- Header-only glue control: a small sub-arm where glue is conditioned on
  the headers alone. If content-grounded glue does not beat header-only
  glue, the glue is riding metadata, which is exactly the similarity-gate
  failure signature the AB3 addendum warns about.
- Header-ablated eval: score the heldout QA with headers stripped from
  context where applicable, so a win cannot be header piggybacking.

Training and evaluation: Qwen and LFM3 small models, LoRA on the local GPU,
same steps and budget per arm, the 1854 heldout thread QA pairs as the
binding instrument (gate 2 heldout raw F1 stays the linker gate and is
unaffected). Dose: cap glue at roughly one sentence per seam in the first
pass; the clinical rationale result says more glue is not automatically
better.

Decision rule, pre-ruled: roll-glue is adopted into the assembly only if B
beats A beyond the noise bar on the heldout QA instrument and B beats C
(token-count control). If B beats A but not C, the gain was token count,
not connection, and the honest conclusion is "a bigger budget helps,
glue does not".

## Devil's advocate

- The strongest counter is H3 with the Sinha result: models are
  embarrassingly insensitive to local coherence, so the null is a live
  outcome, not a strawman.
- The second counter is contamination risk: glue sits at exactly the
  identity seams the erasure mechanism is built to control, and a glue
  arm adds a new surface for leaks. If the erasure proof does not pass
  with glue present, the arm dies regardless of QA numbers.
- The third counter is evaluation circularity: the heldout QA asks about
  threads, and glue restates thread relations, so a B win could be
  "glue teaches the test" rather than "glue teaches the knowledge". The
  header controls above do not fully close this; the erasure-proof plus
  a false-relation audit are the mitigation.

## Prediction, stated honestly

Grouping is proven, glue is not. From the adjacent levers the expected effect
is 0 to low single digits on heldout QA, with H1 (paraphrase redundancy of
relations) the most likely positive mechanism and H3 the most likely null.
The idea is worth one cheap arm precisely because the corpus instrument to
test it already exists, the marginal cost is one generation pass plus one
LoRA run, and either answer is a receipt worth having.

## Sources

- Shi et al. 2023, In-context pretraining: language modeling beyond document
  boundaries, arXiv:2310.10638
- Zhang et al. 2025, Beyond random sampling: efficient language model
  pretraining via curriculum learning, arXiv:2506.11300
- Feng et al. 2024, Maximize your data's potential: two-phase pretraining,
  arXiv:2412.15285
- Roque and Velasco 2025, Beyond repetition: text simplification and
  curriculum learning for data-constrained pretraining, arXiv:2509.24356
- Sinha et al. 2021, Masked language modeling and the distributional
  hypothesis: order word matters pre-training for little, arXiv:2104.06644
- Gunasekar et al. 2023, Textbooks are all you need, arXiv:2306.11644
- Li et al. 2023, Textbooks are all you need II: phi-1.5, arXiv:2309.05463
- Eldan and Li 2023, TinyStories, arXiv:2305.07759
- Hsieh et al. 2023, Distilling step-by-step, arXiv:2305.02301
- Jiang et al. 2024, RATIONALYST, arXiv:2410.01044
- Metzner et al. 2025, Can human clinical rationales improve the performance
  and explainability of clinical text classification models, arXiv:2507.21302
- Muennighoff et al. 2023, Scaling data-constrained language models,
  arXiv:2305.16264
- Iter et al. 2020, Pretraining with contrastive sentence objectives improves
  discourse performance, arXiv:2005.10389

AI disclosure: this research note was compiled with AI-assisted research
tools; every source above was fetched and verified from arXiv during the
run on 2026-11-30.
