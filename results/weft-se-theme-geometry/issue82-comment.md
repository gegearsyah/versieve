## Session synthesis 2026-12-02: the organization tree, first theme-geometry receipts, and the generative-learning question

Recorded from the founder session spanning #82/#84 so the research lane and any future run inherit it. Founder rulings are marked; the rest is analysis recorded for the research agent. The founder can amend.

### 1. Tree reframing (founder ruling; supersedes the entailment tree as the near-term target)

- The tree the product needs first is the **organization tree**: undirected grouping of themes and documents for lookup. The entailment tree of the 2026-12-02 amendment (direction, support structure) is deferred, not dead; it is a refinement above this floor.
- Founder reasoning: human thinking is hierarchical, not a streamline. Hierarchy is mathematically faster lookup because each level removes choices: branching factor b, depth d, n = b^d items, lookup O(d) instead of O(n); each step discards (b-1)/b of the corpus untouched. The streamline (flat corpus) is O(n) forever.
- One structure, three jobs: (a) retrieval index for the company brain (a query walks, each level prunes); (b) training-data serialization scaffold (documents ordered and connected along branches expose the relations to the model instead of leaving it to infer them); (c) ring curriculum (a ring is distance measured in this tree: same node 0, ancestor 1, sibling 2). The graded-ring curriculum of the amendment falls out of this tree.
- Consequence: the organization tree is content-discovered (Claim 2's premise) and validated against the measured co-occurrence skeleton below. The #80 lane's linkage rulings (complete linkage yes, average-linkage blobs no) are the builder's prior.

### 2. Theme-geometry receipts (the amendment's deliverables 1 and 2, measured)

Receipt: `results/weft-se-theme-geometry/receipt.json`. Full skeleton: `results/weft-se-theme-geometry/cooccurrence-edges.json`. Script: `scripts/measure-weft-se-theme-geometry.py` (fail-closed, self-tested, byte-identical determinism rerun). Tag names and counts only; no SE text.

- **Cross-tag thread span (deliverable 1): 0 of 11,424 threads** carry more than one unit theme; 0 mismatches over 74,406 units. It is 0 by construction (units inherit the question's single assigned theme), so the literal deliverable measures nothing on SE. The blind spot is between threads, and it is large:
- **Tag-wall blind-spot ceiling**: 81.31% of questions (9,289/11,424) had their compiled theme chosen from multiple raw tags (mean 2.71 tags/question; recorded theme rule: least frequent supported tag with at least 30 questions). Of 64,412,871 cross-theme question pairs, **21.35% (13,753,017) share at least one raw tag** (exact unique; 24.15% multiplicity-counted). Those are pairs the binary partition labels different while the borrowed taxonomy itself says related. Consequence for the v2 linker diet: roughly a fifth of different-theme negatives are false negatives under the borrowed taxonomy too, which is a measured motivation for the ring curriculum.
- **Tag co-occurrence skeleton (deliverable 2)**: 465 raw tags, 7,348 co-occurrence edges (top: automated-testing+selenium-webdriver on 1,190 questions; java+selenium-webdriver 856). Induced on the 146 compiled themes: 5,220 edges, every theme averaging ~36 partner tags. This is the empirical hierarchy in borrowed-taxonomy form that a discovered tree gets validated against. Deliverable 3 (graded ring densities) waits for a hierarchy to exist.

### 3. The generative-learning question (founder homework; analysis below)

Founder question: fed this type of structured training data, will models behave like the hierarchy (prune while thinking), or keep thinking the way they always did?

- **Mechanism floor**: a transformer cannot prune inside a forward pass. Attention is flat and parallel over the window, always. No training data changes that machine; the model will never do O(log n) tree-walking inside its computation.
- **What structure plausibly shapes**: (a) learned relatedness geometry aligning with the tree, so retrieval-like behavior follows the tree even though each pass is flat; (b) externalized structure in generation (chain-of-thought shows models can learn to emit a walk, pruning across decoding steps); (c) efficiency at fixed token dose (structure reduces contradiction and fragmentation).
- **Known failure mode: the similarity shortcut.** Models absorb surface organization easily but often pass relatedness by surface resemblance and break on tree-related-but-zero-shared-content cases (the dark/rain/laundry shape). Published anchors (textbook-data results, curriculum learning in the small-model regime, hard-negative contrastive learning) support plausibility, but none isolates organization on fragment corpora with controls.
- **The homework is already operationalized by this issue's own instruments**: deliverable 3 (ring densities measured on the model's own learned relatedness) is the internalization probe (tree-matched geometry vs similarity-collapsed geometry), and Claim 2's organized-vs-broken control at fixed dose is the causal test. If it holds, the honest claim is not "the model prunes like a brain" but "the model trained on our corpus knows where everything lives" (founder framing: the company brain).
- Before any of this goes public: one verified citation pass (textbook-data line, curriculum-learning results, hard-negative literature, similarity-shortcut and transitive-reasoning failures). No numbers about our own models are measured for this axis; this section is design, not result.

### 4. Data sufficiency (the #84 corpora, assessed against this issue)

- The #84 corpora fully serve the Claim 1 lane: cheap gates (purity above 34.6%, held-out gate F1 above 0.6922, smaller confident-false-edge tail), then the weft-only ~14h downstream rerun under the reusable controls, with the same-unit-multiset condition met.
- Deliverables 1 and 2 are answered above from that data. The hierarchy is build work, not data work: no new corpus acquisition is required for the organization tree lane.
- Directional assets recorded for the deferred entailment floor: the Enron EDRM compile preserves Thread-Index reply lineage (parent = value minus final 5 bytes), so support-direction labels are derivable from data already on disk; SE Posts.xml carries PostTypeId/ParentId/AcceptedAnswerId, already surfacing as unit parentKey, a support proxy. Not needed now; not lost.

### 5. Research list (what remains before claims)

1. Build the organization tree from content over the SE corpus; validate against the measured skeleton. Open check: whether the #80 hierarchy scripts accept a co-occurrence skeleton input or need a small adapter.
2. Design the retrieval-speedup receipt: held-out questions, tree-walk retrieval vs flat scan, depth and accuracy measured. Currently undesigned.
3. Deliverable 3 ring densities, once a tree exists: measured on the corpus and on the trained model's own relatedness geometry (the internalization probe of section 3).
4. Claim 2 experiment spec (organization-vs-assembly control, ground-truth-free theme scoring), pre-registered as its own comment before any run, per the sequencing discipline.
5. Verified literature pass for section 3's anchors.

Sequencing unchanged: the #83 six-run batch (lfm3 pass in flight) completes before any v2 GPU work; v2's cheap gates come before any downstream rerun; the v2 linker training fires on the founder's go when the GPU frees.
