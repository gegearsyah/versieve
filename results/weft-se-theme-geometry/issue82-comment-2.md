## Verified literature pass for the session synthesis (2026-12-02): nine legs, three open seams, design amendments

Closes research-list item 5 of the session synthesis comment above. Full note with every verified citation, verdict, and dropped entry: `docs/research-notes/2026-12-02-weft-structured-data-and-organization-tree-literature-verdicts.md`.

Method: nine web-research passes; every citation verified by fetching the paper page or indexed abstract; nothing cited from memory; unverifiable entries dropped and named. Verdicts rest on abstracts and fetched pages unless the note flags a pending full-text read.

### Leg verdicts

1. **Related-document co-localization in training: supported, with confounds.** In-Context Pretraining (arXiv:2310.10638) reports +8% in-context learning / +15% reading comprehension from reordering pretraining so related documents share context; ordering is entangled with a retrieval pipeline and no matched-dose ablation exists. SPLiCe (AAAI 2025) and packing/shuffle studies agree directionally.
2. **Textbook-data as precedent for structure: overstated publicly.** phi-1's own 350M ablation: filtering bought ~5.5 points, synthetic textbooks ~2.4; no textbook-vs-web ablation at 1.3B; phi-2 is confounded with distillation and 200x tokens. No verified paper in this line isolates organization as the causal variable.
3. **Graph/hierarchy-serialized training text: suggestive, not established.** Every clean graph win is architecture fusion (ERNIE, GreaseLM); data-only wins are confounded (K-BERT) or weakest-class (SEMA 2026 shared task); WKLM (ICLR 2020, +2.7 F1 zero-shot fact completion) is the cleanest data-level result but substitutes mentions, not relations.
4. **Curriculum: contested, recipe-dependent.** BabyLM 2023: "largely unsuccessful." At 1.5B/30B tokens, ascending order helps under constant LR and the advantage collapses under standard LR decay (arXiv:2511.18903). Gains concentrate early.
5. **Graded negatives: solid with conditions.** ANCE shows hard >> random; RocketQA is the cautionary precedent (raw hard negatives collapsed MRR 33.32 -> 26.03 because ~70% were false positives); Robinson et al.: graded beats maximal hardness. False-negative filtering is load-bearing.
6. **Similarity shortcut vs structure: a tendency with a located switch.** Geerts et al. (arXiv:2506.04289): in-weights training forms true relational structure; in-context learners fall back to match-and-copy unless the data forces relational generalization. Off-the-shelf encoders provably lack clean hierarchy (NeurIPS 2024, Poincare retraining needed).
7. **Human memory: hierarchy is a real organizer, not a log-time index.** Hierarchical grouping predicts ~1.9x better recall (Naim et al. 2019); the strict tree did not survive (typicality effects; Casey & Heath 1983 found hierarchical categories slower); modern accounts are weighted-network navigation.
8. **GraphRAG vs vector RAG: complementary, with caveats.** Graph traversal wins multi-hop/comparison/temporal (~5-20 points on those subsets, Han et al. 2025); vector wins single-hop facts; complementarity is real (13.6% of questions only graph solved, 11.6% only RAG). Costs are 10-80x; a 2025 unbiased re-evaluation shows early margins were inflated by LLM-judge bias; a measured retrieval-generation gap warns that retrieval metrics overstate downstream gains.
9. **CAG and KV-prefix caching: economics favorable, keys literal.** Preloading beats retrieval only while the corpus fits effective context (the WWW '25 existence proof lost at ~85k tokens); chunk-KV systems buy 2-9x latency but still retrieve; prefix-reuse economics are strongly favorable (reads 0.1x; one write + nine reads = 2.15x vs 10x uncached, OpenAI's own numbers) and every published system keys the cache on literal strings, blocks, or sessions.

### The three open seams (each confirmed unpublished; each served by the same organization tree)

- **SEAM 1**: semantic organization of training documents at fixed dose/architecture/compute is isolated by no verified paper (legs 1-3).
- **SEAM 2**: cache-unit selection for CAG is unmeasured; the nearest work treats order sensitivity as a robustness problem, not a design variable (leg 9's CAG half).
- **SEAM 3**: the cache key is never a semantic/knowledge unit; hierarchy-aware prefix construction is unpublished; and within graph-RAG itself, edges built from knowledge judgment or hierarchy (vs co-occurrence/OpenIE) are untested (legs 7 and 9).

### Design amendments (full statements AM1-AM8 in the research note)

- The Claim 2 experiment is confirmed non-redundant (AM1).
- Ring curriculum: graded rings, never maximal hardness, false-negative filtering load-bearing; our measured 21.35% tag-sharing cross-theme pairs are mid-ring relateds, not negatives (AM2); the hardest ring must be tree-related-but-surface-disjoint pairs, the forcing function per Geerts et al. (AM3).
- Deliverable 3 probes internal geometry, not only behavior (AM4).
- Pitch language: the O(log n) claim belongs to the engineered index, not to brains; the cognitive claim stays "hierarchical organization aids recall" (~1.9x, Naim et al.); curriculum claims must be recipe-qualified (AM5).
- Judged-edge graphs are the untested variable of the graph-RAG literature; whether curated edges beat co-occurrence edges is our claim to test (AM6).
- The cache unit is the theme branch: a branch serialized as a stable shared prefix makes queries into that theme ride published prefix-reuse economics; literal-keyed systems cannot construct that prefix (AM7).
- Any Weft retrieval benchmark uses task-accuracy metrics, never LLM-judge win rates; the GraphRAG inflation result is the reason (AM8).

### Citation rules before anything public

phi-1 is not precedent for organization; "Neural Data Curricula" does not exist (dropped); 2026 preprints and the SEMA shared-task write-up stay flagged unrefereed; In-Context Pretraining and Geerts et al. need full-text reads before paper-grade use; GraphRAG headline numbers are LLM-judge win rates, never task accuracy.
