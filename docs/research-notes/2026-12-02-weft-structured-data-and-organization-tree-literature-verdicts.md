# Weft structured-data and organization-tree literature verdicts (2026-12-02)

Verified literature pass behind the #82 session synthesis (organization tree reframing, generative-learning thesis, judged-graph architecture). Six research legs run 2026-12-02, three more (GraphRAG / CAG / KV-prefix caching) added the same day for the judged-graph lane. This note closes research-list item 5 of the #82 synthesis comment.

Method: each leg was a web-research pass that must verify every citation by fetching the paper page or indexed abstract; nothing is cited from memory; anything unverifiable was dropped and named as dropped. Verdicts below rest on abstracts and fetched pages unless noted; full-text reads are flagged as pending where they matter.

## Leg 1. Document ordering and organization in pretraining

Verdict: SUPPORTED, with confounds. Related-document co-localization measurably helps; no clean fixed-dose isolation exists.

- Shi et al., "In-Context Pretraining: Language Modeling Beyond Document Boundaries," 2023 (rev. 2024). arXiv:2310.10638. Reorders pretraining so related documents share a context window (ANN + graph traversal). Reports +8% in-context learning, +15% reading comprehension, +9% retrieval augmentation. Strongest published precedent for organization-as-variable; ordering entangled with a retrieval pipeline, no matched-token-dose ablation in the abstract. FULL-TEXT READ PENDING before paper-grade use.
- Staniszewski et al., "Structured Packing in LLM Training Improves Long Context Utilization" (SPLiCe), AAAI 2025. arXiv:2312.17296. Retrieval-grouped packing helps long-context tasks at 3B-13B; gains long-context-specific, partly from short fine-tuning.
- Pouransari et al., "Dataset Decomposition: Faster LLM Training with Variable Sequence Length Curriculum," NeurIPS 2024. arXiv:2405.13226. Document-level curriculum (length axis) let a 1B model reach target accuracy up to 6x faster. Curriculum-as-efficiency at our scale, but the varied axis is length, not relatedness.
- Chen et al., "Refining Packing and Shuffling Strategies for Enhanced Performance in Generative Language Models," 2024. arXiv:2408.09621 (ACL ARR, not peer reviewed). Packing/shuffle choices change final perplexity; modest scale, perplexity only.
- Xie et al., "Data Selection for Language Models via Importance Resampling" (DSIR), NeurIPS 2023. arXiv:2302.03169. Selection by target-distribution match beats random/heuristic baselines by 2-2.5% GLUE. Supports the quality axis, not organization.
- DROPPED: "Neural Data Curricula" could not be verified to exist (arXiv search returned zero). Do not cite.

## Leg 2. Textbook-data shape vs volume

Verdict: the public framing is OVERSTATED. Filtering/dedup dominates; no verified paper isolates organization or relational structure as the causal variable in this line.

- Gunasekar et al., "Textbooks Are All You Need" (phi-1), 2023. arXiv:2306.11644. The paper's own 350M ablation: unfiltered web 12.19%, filtered web 17.68%, filtered + synthetic textbooks 20.12% HumanEval. Filtering bought ~5.5 points, textbooks ~2.4. No textbook-vs-web ablation at 1.3B; headline includes exercise finetuning; Python-only; decontamination approximate.
- Li et al., "Textbooks Are All You Need II" (phi-1.5), 2023. arXiv:2309.05463. Same recipe in natural language; claims parity with 5x-larger models on selected tasks; no structure/ordering ablation.
- phi-2: Microsoft Research blog (Javaheripi & Bubeck, 2023-12-12), not a paper. Gains confounded with distillation and 200x more tokens.
- Eldan & Li, "TinyStories," 2023. arXiv:2305.07759. Sub-10M models produce coherent stories in a restricted vocabulary domain. Shows tiny models can learn a narrow regular genre; not organization-vs-volume on natural corpora.
- Gudibande et al., "The False Promise of Imitating Proprietary LLMs," 2023. arXiv:2305.15717. Imitators matched style, closed little capability gap. The canonical caution that surface gains can be teacher-derived mimicry, directly relevant to the similarity-shortcut risk.
- Lee et al., "Deduplicating Training Data Makes Language Models Better," ACL 2022. arXiv:2107.06499. Dedup cut verbatim generation ~10x at equal-or-better accuracy. A large share of "data quality" is deduplication.
- Ben Allal et al., "SmolLM2," 2025. arXiv:2502.02737. Staged curated mixtures matter at small scale; 11T tokens; no organization ablation.

## Leg 3. Graph/hierarchy-serialized training data

Verdict: SUGGESTIVE, NOT ESTABLISHED. Every clean graph win in the record is architecture fusion; data-only wins are each confounded. Categories are separated as (a) architecture fusion, (b) data/objective change, (c) inference-time retrieval; we only care about (b).

- (a) Zhang et al., "ERNIE," ACL 2019. arXiv:1905.07129. Entity embeddings fused via a K-Encoder; FewRel +3.4 F1; GLUE roughly flat. Cannot isolate data.
- (b) Liu et al., "K-BERT," AAAI 2020. arXiv:1909.07606. Triples injected as text plus visible-matrix masking; beats BERT on twelve tasks (finance/law/medicine). Suggestive but confounded with masking machinery and in-domain corpora; no factual-recall probe.
- (b) Yao et al., "KG-BERT," 2019 preprint (no peer-reviewed venue found). arXiv:1909.03193. Triples-as-text into unmodified BERT; SOTA on KG completion. Task is KG completion, not LM factual recall.
- (b) Xiong et al., "Pretrained Encyclopedia" (WKLM), ICLR 2020. arXiv:1912.09637. Cleanest fixed-architecture data-level result: entity-mention substitution during pretraining gives +2.7 F1 average zero-shot fact completion. But it substitutes mentions, not serialized relations.
- (a) Zhang et al., "GreaseLM," ICLR 2022. arXiv:2201.08860. GNN-LM fusion beats 8x-larger models on CommonsenseQA/OpenbookQA/MedQA. Architecture; not citable for our lane.
- (b) Canal Esteve et al., "SEMA at LLMs4OL 2026 Task Taxonomy," Open Conference Proceedings 11, 2026. DOI 10.52825/ocp.v11i.3659. Continued pretraining of a fixed Llama 3.2-3B on serialized Turtle ontologies; relative F1 +28.7%/+26.2% on taxonomy discovery. Closest hierarchy-serialization evidence; shared-task write-up, weakest evidence class, no recall metric.

## Leg 4. Curriculum learning and graded/hard negatives

Verdict (A) curriculum: CONTESTED, recipe-dependent. Verdict (B) graded negatives: SOLID, with load-bearing conditions.

- Bengio et al., "Curriculum Learning," ICML 2009. The framing paper: ordering changes the optimization path, not the objective; small experiments only.
- Hacohen & Weinshall, "On The Power of Curriculum Learning in Training Deep Networks," ICML 2019. arXiv:1904.03626. Gains concentrate early ("most of the power of CL lies at the beginning"); no LLM-scale test.
- Warstadt et al., "Findings of the BabyLM Challenge," CoNLL 2023. arXiv:2504.08165. Fixed-budget pretraining; curriculum attempts "largely unsuccessful, though some showed modest improvements." The clearest negative result.
- Luo et al., "How Learning Rate Decay Wastes Your Best Data in Curriculum-Based LLM Pretraining," 2025. arXiv:2511.18903. At 1.5B/30B tokens, quality-ascending order beats shuffling under constant LR; the advantage diminishes under standard LR decay; gentler decay + checkpoint averaging recovers ~1.64%. Real but recipe-dependent.
- Xiong et al., "ANCE," 2020. arXiv:2007.00808. ANN-mined hard negatives clearly beat random and BM25 negatives on MARCO and TREC DL.
- Qu et al., "RocketQA," NAACL 2021. arXiv:2010.08191. THE CAUTION: raw top-retrieved hard negatives collapsed MSMARCO MRR 33.32 to 26.03 because ~70% were actually positives; cross-encoder denoising restored and exceeded (36.38). False-negative filtering is load-bearing.
- Gao et al., "SimCSE," EMNLP 2021. arXiv:2104.08821. Contradiction pairs as hard negatives: 84.9 to 86.2 STS average; adding neutral pairs gave 85.3. Hardness not monotonically better.
- Robinson et al., "Contrastive Learning with Hard Negative Samples," ICLR 2021. arXiv:2010.04592. Hardness as a tunable parameter; too-hard unlabeled negatives hurt; with true labels performance rose with hardness. Graded beats maximal.

## Leg 5. Similarity shortcuts vs structure in LLMs

Verdict: a TENDENCY with a located switch. Training regime and induced representational geometry decide, not scale. Off-the-shelf models do not encode clean hierarchy by default.

- Geerts et al., "Relational reasoning and inductive bias in transformers and large language models," 2025 (v3 2026). arXiv:2506.04289. In-weights learning forms linear relational embeddings supporting transitive inference; in-context learners generalize transitively only when training data forces it, otherwise match-and-copy. The switch is the training regime. FULL-TEXT READ PENDING.
- Russin et al., "Geometric and algebraic inference in humans and neural networks," 2026 preprint. arXiv:2611.00387. Correction to the failure-mode framing: geometric/similarity strategy is one of two legitimate strategies (for familiar relations), algebraic for novel ones. Similarity is not simply a bug. UNREFEREED.
- He et al., "Language Models as Hierarchy Encoders," NeurIPS 2024. arXiv:2401.11374. Off-the-shelf encoders fail latent hierarchy; hyperbolic (Poincare) retraining with centripetal losses fixes transitive inference, subsumption, cross-hierarchy transfer. Ordinary pretraining does not produce clean taxonomy; structure must be forced.
- Lovon-Melgarejo et al., "Probing Pretrained Language Models with Hierarchy Properties," ECIR 2024. arXiv:2312.09670. Lexico-semantic association and genuine taxonomic hierarchy are partly dissociable in PLMs; hierarchy-property injection transfers only moderately.
- Hernandez et al., "Linearity of Relation Decoding in Transformer Language Models," ICLR 2024. arXiv:2308.09124. Many relations decode via single linear maps; some accurately-predicted relations are not linearly encoded. Internal structure is real but uneven.
- McCoy et al., "Right for the Wrong Reasons," ACL 2019. arXiv:1902.01007. The canonical lexical-overlap shortcut result (BERT-era, NLI).

## Leg 6. Hierarchical organization in human memory

Verdict: hierarchy is a genuine, powerful ORGANIZER of memory; the strict tree with logarithmic lookup did not survive. Do not claim log-time brain retrieval.

- Collins & Quillian, "Retrieval time from semantic memory," JVLVB 8(2), 1969. DOI 10.1016/S0022-5371(69)80069-1. Sentence-verification time tracked hierarchical link count. The distance-cost effect survived; the strict single-inheritance tree did not. (Paywalled original; verified via secondary sources.)
- Collins & Loftus, "A spreading-activation theory of semantic processing," Psychological Review 82(6), 1975. DOI 10.1037/0033-295X.82.6.407. Rigid hierarchy replaced by a weighted network with spreading activation. This refinement became standard.
- Casey & Heath, "Categorization reaction time, category structure, and category size," Memory & Cognition 11(3), 1983. DOI 10.3758/BF03196969. Direct counter-evidence: hierarchical categories produced LONGER verification RTs than nonhierarchical ones; no category-size effect.
- Naim, Katkov, Recanatesi & Tsodyks, "Emergence of hierarchical organization in memory for random material," Scientific Reports 9, 2019. DOI 10.1038/s41598-019-46908-z. Across ~900 free-recall sessions, stronger hierarchical grouping predicted better recall (r = 0.62; ~30 vs ~57 words, about 1.9x). The strongest pro-hierarchy result, and it is an encoding/organization advantage, not a lookup-time claim.
- Beckage, Steyvers & Butts, "Route choice in individuals: semantic network navigation," Proc CogSci 34, 2012. Human semantic search resembles near-optimal navigation on a weighted network (minimum path taken 22% of the time). Graph navigation, not tree pruning.
- Kumar, "Semantic memory: A review," Psychonomic Bulletin & Review 28, 2020/2021. DOI 10.3758/s13423-020-01792-x. Modern consensus: spreading activation / random walks on weighted association networks; no log-time hierarchy anywhere in the modern account.

## Legs 7-9. Judged-graph lane (GraphRAG, CAG, KV-prefix caching)

### Leg 8. Cache-Augmented Generation

Verdict: preloading beats retrieval only while the corpus fits effective context (tens of thousands of tokens empirically); chunk-cache systems buy 2-9x latency at near-parity accuracy but still retrieve; ABSENCE FINDING: no verified paper treats corpus organization (topic/branch grouping, hierarchical preload) as an experimental variable for cache efficiency — the cache-unit selection question is open.

- Chan et al., "Don't Do RAG: When Cache-Augmented Generation is All You Need for Knowledge Tasks," WWW '25 short paper, 2024 (v2 2025). arXiv:2412.15605. CAG beat sparse/dense RAG on HotPotQA-small (0.7951 vs 0.7676/0.7576 BERTScore, Llama 3.1 8B) but LOST at HotPotQA-large (0.7407 vs 0.7535). Corpora were tiny (21k-85k tokens); generation time grew with preload (0.85s to 2.26s); authors themselves call CAG "impractical for significantly larger datasets." An existence proof, not a scalability result.
- Li et al., "Retrieval Augmented Generation or Long-Context LLMs? A Comprehensive Study and Hybrid Approach," EMNLP 2024 industry. arXiv:2407.16833. Full preloading "consistently outperforms RAG" on accuracy across three LLMs, but RAG's cost remains "a distinct advantage"; Self-Route routes per query by cost. The accuracy/cost counterweight, cleanly measured.
- Lu et al., "TurboRAG," 2024. arXiv:2410.07590. Offline precomputed per-chunk KV caches, retrieved for prefill: TTFT cut up to 9.4x (avg 8.6x), comparable accuracy after mask/position fixes and finetuning. Cache units are retrieval chunks — cache-accelerated RAG, not retrieval-free CAG.
- Yao et al., "CacheBlend," 2024 (v3 2025). arXiv:2405.16444. Non-prefix chunk-cache reuse with selective recomputation: 2.2-3.3x lower TTFT, 2.8-5x throughput at unchanged quality. Strongest systems result; same caveat (chunks still retrieved).
- Xie et al., "SemPIC: Learning Semantic Position-Independent KV Caches," 2026 preprint. arXiv:2607.28069. Trains an offline LoRA "Writer" to compile per-document KV caches; motivated by the fact that changing document order/history defeats prefix caching. Confirms order sensitivity is real, but treats ordering as a robustness problem, not a corpus-organization variable. UNREFEREED.
- Agrawal & Kumar, "Enhancing CAG with Adaptive Contextual Compression," 2025. arXiv:2505.08261. Compression + retrieve-only-when-cache-insufficient hybrid; abstract reports no numbers. Position paper until full-text check.

Untested (the open seam): cache-unit SELECTION for CAG — what belongs in the cache, chosen how. No verified paper groups the preloaded corpus by topic branch or measures hierarchy-aware preload. Nearest neighbors study chunk fusion (not selection), order robustness (SemPIC), or pretraining co-localization (Shi et al., leg 1).

### Leg 9. KV-cache prefix reuse economics

Verdict: the economics are well established and strongly favorable to stable shared prefixes; every published system keys the cache on LITERAL strings, blocks, or sessions. ABSENCE FINDING: no verified work makes a topic branch or document cluster the cache key; hierarchy/topic-aware prefix construction is unpublished.

- vLLM Automatic Prefix Caching (project design docs). https://docs.vllm.ai/en/latest/design/prefix_caching.html. Block-hash prefix reuse (parent hash + token IDs); only full blocks match, so reuse stops at block boundaries. Benefit framed as skipping recomputation, outputs unchanged.
- Zheng et al., "SGLang / RadixAttention," 2023. arXiv:2312.07104. Radix-tree KV cache manager with LRU eviction and cache-aware scheduling; up to 6.4x higher throughput. The canonical proof prefix reuse pays; the tree is keyed on literal token sequences, not meaning.
- Anthropic Prompt Caching (API docs, 2026). https://platform.claude.com/docs/en/build-with-claude/prompt-caching. Exact-prefix matching, strict order (tools, then system, then messages); reads 0.1x base input, writes 1.25x-2x, TTL 5-60 minutes, per-model minima 512-4096 tokens. Hit rate is a function of literal prefix stability; reordering content after a change point invalidates everything after it.
- OpenAI Prompt Caching (API docs, 2026). https://developers.openai.com/api/docs/guides/prompt-caching. Prefix-based, 1,024-token minimum; reads 0.1x, writes 1.25x-2.5x; quantified example: one write plus nine reads costs 2.15x versus 10x uncached. The cleanest published statement of the amortization math.
- Agrawal et al., "Sarathi-Serve," 2024. arXiv:2403.02310. Chunked prefill; 2.6x-5.6x serving capacity. Establishes why prefill is the cost worth amortizing (compute-saturating, high latency vs cheap decode).
- Yao et al., "CacheBlend," 2024. arXiv:2405.16444. (Also leg 8.) Loosens the literal-prefix constraint via selective recomputation, but the reuse unit remains an exact text chunk.
- Srivatsa et al., "Preble," 2024. arXiv:2407.00023. Request placement/scheduling co-optimizing KV reuse vs load balance: 1.5x-14.5x lower average latency. Closest published evidence that cross-request ordering changes cache economics; optimizes shared prompt prefixes, not document clusters.

Untested (the third open seam): the cache unit as a semantic/knowledge unit. A theme branch serialized as a shared, stable prefix would make every query into that theme a cache hit at 0.1x prefill cost; the graph supplies exactly the stable, meaningful prefix that literal-prefix systems cannot construct for themselves. Unpublished.

### Leg 7. GraphRAG vs vector retrieval

Verdict: graph traversal is measurably better for multi-hop relation chains, comparison, and temporal questions (~5-20 points on those subsets) and vector retrieval is equal or better for single-hop facts and detail. Build costs are substantial (10-60x construction time, 25-80x query tokens for Microsoft GraphRAG), a strong 2025 negative result shows evaluation bias inflated early claims, and ABSENCE FINDING: every verified paper derives graph edges from entity co-occurrence, OpenIE, or LLM extraction. None tests edges built from knowledge judgment or hierarchy. Whether curated semantic relations beat co-occurrence graphs is unmeasured.

- Edge et al., "From Local to Global: A Graph RAG Approach to Query-Focused Summarization" (Microsoft GraphRAG), 2024. arXiv:2404.16130. LLM-built entity graph plus community summaries; on ~1M-token corpora it beat vector RAG on comprehensiveness/diversity for global sensemaking; vector RAG won directness; the question set was explicitly built to avoid specific facts; indexing took 281 minutes per 1M-token corpus. Numbers are LLM-judge win rates, not task accuracy.
- Gutierrez et al., "HippoRAG," NeurIPS 2024. arXiv:2405.14831. Personalized PageRank over an OpenIE graph: 2WikiMultiHopQA R@5 89.5 vs 68.2 for ColBERTv2, but only +3 on MuSiQue and trails on HotpotQA. Graph traversal helps relation chains, not everything; edges are co-occurrence, not judgment.
- Han et al., "RAG vs. GraphRAG: A Systematic Evaluation and Key Insights," 2025. arXiv:2502.11371. The best direct comparison: plain RAG wins single-hop (NQ F1 64.78 vs 63.01/61.03); graph wins temporal (53.34 vs 30.70) and comparison (64.02 vs 57.59); complementarity is real (13.6% of questions only graph solved, 11.6% only RAG); token-matched RAG closed the overall gap but still lost on temporal/comparison, so the edge is structure, not context volume. Costs: construction 7,702s vs 135s, retrieval 14,434s vs 1,724s.
- Zeng et al., "How Significant Are the Real Performance Gains? An Unbiased Evaluation Framework for GraphRAG," 2025. arXiv:2506.06331. The strongest negative result: under position-swapped, length-matched, repeated judging, LightRAG's 66.70% win over NaiveRAG fell to 39.06%; Microsoft GraphRAG used 326,200 tokens per question vs 4,213 for NaiveRAG. Evaluation bias inflated graph-RAG claims; the method is not worthless, the margins were.
- Chen et al., "Is GraphRAG Needed?," GEM 2026. aclanthology.org/2026.gem-main.40. Measured "retrieval-generation gap": better retrieval scores do not proportionally improve answers, so retrieval metrics overstate advanced methods. Context engineering cut token use 19-53%.
- DROPPED: GraphRAG-Bench (arXiv:2506.02404) — abstract claims a nine-method evaluation with no extractable graph-vs-vector numbers.

## Synthesis and design amendments

Component claims, after verification:

1. Co-localizing related documents in training helps: supported (In-Context Pretraining, SPLiCe), confounds noted.
2. Quality/dedup/filtering buys efficiency: strongly supported (and dominates the textbook story).
3. Graph/hierarchy-serialized text alone improves knowledge behavior: suggestive only; every clean win is architecture fusion; the data-only hole is real.
4. Curriculum as a reliable win: contested; helps early and in low-resource regimes; recipe-dependent at 1.5B.
5. Graded negatives beat binary/easy negatives: solid, PROVIDED false negatives are filtered (RocketQA collapse is the cautionary precedent; our measured 21.35% tag-sharing cross-theme pairs are exactly that pollution).
6. Models take similarity shortcuts unless training forces relational generalization: supported as a tendency; the switch is the training regime and induced geometry, not scale; off-the-shelf models provably lack clean hierarchy.
7. Human memory is hierarchically organized and recalls better for it: supported (~1.9x); human retrieval as logarithmic tree pruning: NOT supported.
8. Graph traversal retrieval beats vector retrieval on multi-hop, comparison, and temporal questions (~5-20 points on those subsets); vector retrieval is equal or better on single-hop facts; graph and vector are complementary, not substitutes; early GraphRAG margins were inflated by evaluation bias (Zeng et al.), and build/query costs are 10-80x.
9. CAG/preloading beats retrieval only while the corpus fits effective context (tens of thousands of tokens empirically); chunk-KV-cache systems buy 2-9x latency at near-parity accuracy but still retrieve their cache units.
10. KV prefix-reuse economics are strongly favorable to stable shared prefixes (reads 0.1x; one write plus nine reads costs 2.15x vs 10x uncached) and every published system keys the cache on literal strings, blocks, or sessions.

The three open seams (each confirmed as unpublished, each served by the same organization tree):

- SEAM 1. Semantic organization of documents in training at fixed dose/architecture/compute: no verified paper isolates it (legs 1-3).
- SEAM 2. Cache-unit selection for CAG: no verified paper treats corpus organization as a variable for cache efficiency; the nearest work treats order sensitivity as a robustness problem (leg 8).
- SEAM 3. The cache key as a semantic/knowledge unit: no verified work makes a topic branch or document cluster the cache key; hierarchy-aware prefix construction is unpublished (leg 9). Plus, within the graph-RAG literature itself, edges built from knowledge judgment or hierarchy (vs co-occurrence/OpenIE) are unmeasured (leg 7).

Design amendments carried into the #82 plan:

- AM1. Claim 2's experiment (semantic organization, fixed dose, fixed architecture, controls, general downstream measure) is non-redundant; no verified paper runs it cleanly.
- AM2. Ring curriculum constraints: graded rings, never maximal hardness, false-negative filtering load-bearing; tag-sharing cross-theme pairs (21.35% measured) are mid-ring relateds, not negatives.
- AM3. Forcing function: the curriculum's hardest ring must be tree-related-but-surface-disjoint pairs (the dark/rain/laundry shape), per Geerts et al.; surface similarity cannot fake tree distance.
- AM4. Deliverable 3 probes internal geometry (representation-space tree-distance structure), not only behavior; probes and behavior dissociate in both directions.
- AM5. Pitch language: the O(log n) pruning claim belongs to the engineered index (where it is simply true), not to brains; the cognitive claim stays "hierarchical organization aids recall" with the Naim receipt. Curriculum claims must be recipe-qualified.
- AM6. Judged-edge graphs are the untested variable of the graph-RAG literature: every verified paper builds edges from co-occurrence/OpenIE/LLM extraction, none from theme/knowledge judgment; whether curated edges beat co-occurrence edges is our claim to test, and the RocketQA/AM2 discipline applies to edge ratification too.
- AM7. The cache unit is the theme branch: serialize a branch as a stable shared prefix and queries into that theme ride published prefix-reuse economics (0.1x reads); literal-keyed systems cannot construct this prefix for themselves. The organization tree makes literal-prefix caching fire on a knowledge corpus.
- AM8. Graph-RAG claims in public must carry the cost and bias caveats: 10-80x build/query costs (Han et al., Zeng et al.), LLM-judge win-rate inflation, and the retrieval-generation gap (Chen et al.). This aligns with the standing rule that LLM-judge passes are diagnostics only and gates stay binding: any Weft retrieval benchmark must use task-accuracy metrics, not judge win rates.

Citation rules before anything public: phi-1 is not precedent for organization; "Neural Data Curricula" does not exist; the 2026 preprints (Russin et al., SemPIC) and the 2026 shared-task write-up (SEMA) stay flagged unrefereed; In-Context Pretraining and Geerts et al. need full-text reads before paper-grade citation; GraphRAG's headline numbers are LLM-judge win rates, never task accuracy.
