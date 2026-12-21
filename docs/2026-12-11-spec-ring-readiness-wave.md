# Spec: ring readiness wave (ring order against plain packing, strong baselines, larger-budget answers, a document corpus, paper rescope)

Date: 2026-12-11. Follows the readiness review of `paper/versieve-knowledge-as-a-ring.tex`. Related issues: #96 (paper sync and claim audit), #98 (answer accuracy, done at three passages), #100 (structure-link closure on CUAD, decision rule adopted below).

## Problem Statement

The paper says that storing related units as concentric rings is what makes an opening unit and its closing counterpart reachable from each other. Its own tables show most of that gain coming from packing related units into one static document, with the ring order adding little that is isolated:

- On Stack Exchange with gold clusters, random order inside the packed document scores 0.8867 against 0.9145 for centre-pivot.
- For prefix-cache hit rate, chronological packing scores 5.18% against 5.16% for the ring.
- On Ubuntu IRC, chronological thread order ties the ring at 0.980.

These comparisons all use gold clusters or a cache workload. No run compares ring order against chronological and random packing on the automatically compiled clusters that produce the headline numbers (92.49% Stack Exchange, 25.68% Ubuntu IRC).

A reviewer also finds that:

- The baselines are BM25, frozen cosine and semantic chunking, with no re-ranker and no pseudo-relevance feedback.
- Answer accuracy is measured at three passages only.
- The one plain-document test (510 SEC contracts) is negative, 15.7% against 28.5% for flat cosine, while the introduction frames the method as general organizational knowledge.
- The abstract leads with withdrawal timings that flat BM25 matches or beats.

## Solution

Run four measurements and rescope the paper to what they show.

1. **Ring order against plain packing on automatic clusters.** Take the clusters the automatic compiler produces and vary only their internal order: centre-pivot ring, pivot-first fold, chronological and random. Retrieve with the same walk. Report on Stack Exchange and Ubuntu IRC.
2. **Stronger baselines.** Add BM25 with RM3 pseudo-relevance feedback and a zero-shot cross-encoder re-ranker to the MuSiQue open-pool benchmark. Add the same cross-encoder as a counterpart-retrieval baseline on Stack Exchange and Ubuntu IRC. Report the recall@5 numbers the open-pool receipt already holds.
3. **Answer accuracy at a larger budget.** Repeat the frozen-reader answer run at five passages on both arms.
4. **A document corpus with real links.** Python Enhancement Proposals, linked by the supersession and requirement links declared in their own headers. Compare ring compilation with provenance links against flat cosine, BM25 and plain clustering.
5. **Paper rescope.** Rewrite the abstract, introduction and conclusion to the measured claims, add the baselines and new results to the tables, fix the citations, extend the claim audit and compile the PDF.

## Decision rule

From issue #100, applied to the new evidence:

- **Ring earns its order.** Ring order beats chronological and random packing on automatic clusters in step 1. The paper keeps the ring as the headline and states the size of the order effect.
- **Packing is the gain.** Ring order ties or trails chronological packing. The paper presents static cluster packing with the dual-substrate judge as the generalist claim and states the ring order as a thread structure, as #100 rules.
- **Unclear.** The two corpora disagree. Both results are reported and the paper claims the ring only for the corpus where it holds.

The result is reported as measured in every case.

## User Stories

1. As a paper author, I want ring order compared against chronological and random packing on the automatic clusters, so that the paper states what the mirror layout adds beyond grouping.
2. As a paper author, I want the same clusters, the same unit multiset and the same walk used in every arm of that comparison, so that only the order differs.
3. As a reviewer, I want the comparison run on Stack Exchange and Ubuntu IRC, so that the answer is not read off one corpus.
4. As a reviewer, I want BM25 with pseudo-relevance feedback on the MuSiQue open pool, so that the ring walk is measured against the standard zero-training expansion method.
5. As a reviewer, I want a zero-shot cross-encoder re-ranker on the same candidates, so that the ring walk is measured against the usual re-ranking baseline.
6. As a reviewer, I want the cross-encoder on Stack Exchange and Ubuntu IRC counterpart retrieval, so that the counterpart tables have a trained re-ranker row.
7. As a reviewer, I want every baseline arm named with its model, its candidate pool and its budget in the receipt, so that arms are comparable.
8. As a reviewer, I want recall@5 and per-hop support recall reported beside all-hops-at-10, so that the numbers can be bridged to published MuSiQue results.
9. As a reviewer, I want the open-pool metric defined in one sentence, so that it is not mistaken for a published benchmark number.
10. As a reviewer, I want answer accuracy at five passages on both arms, so that four-hop questions can hold all their supporting passages.
11. As a founder, I want the five-passage run to use the same reader, the same prompt and the same decoding as the three-passage run, so that the only change is the budget.
12. As a founder, I want paired confidence intervals per hop count on the new run, so that a null stays a null.
13. As a founder, I want every score in the new runs verified against its receipt by the claim audit before it enters the paper, so that no number is typed by hand.
14. As a founder, I want a document corpus where the links are declared by the documents themselves, so that the plain-document question is tested without scraping.
15. As a founder, I want the PEP corpus built by a deterministic script with a receipt holding source hashes, so that the corpus can be rebuilt.
16. As a founder, I want the PEP comparison to reuse the arms of issue #100 (flat, BM25, plain clustering, strict only, strict plus links), so that the two document corpora read in one table.
17. As a founder, I want the PEP result reported whether or not the ring wins, so that the paper stays honest.
18. As a founder, I want no evaluation corpus added to any training set, so that generalism is measured only on unseen data.
19. As a founder, I want the abstract shortened to the primary claim and a few numbers, so that it can be read.
20. As a founder, I want decision history and repository archaeology removed from the prose, so that the paper reads as a standing paper.
21. As a founder, I want the Qur'an named as the origin of the ring idea in the introduction, related work and conclusion, so that the source is stated, not argued against.
22. As a founder, I want no em-dashes and no banned hype words, so that the claim audit sweep passes.
23. As a founder, I want the citation corrections from the review applied and every new reference opened once before it is added, so that no reference is fabricated.
24. As a founder, I want the PDF to compile with no undefined references, so that the manuscript is submission-ready.

## Implementation Decisions

**Ring order against plain packing (step 1).**

- The layout option goes into the automatic closure benchmark, the script that produces the paper's counterpart numbers, as a repeatable list of layouts. No new script.
- Order builders already exist in the retrieval benchmark (ring, chronological, similarity, random with a seed, pivot moved to an edge). They are moved to one shared helper so that both benchmarks use the same functions. The JavaScript ring engine is not changed.
- Arms on automatic clusters: centre-pivot ring (the current arm), pivot-first fold, chronological (by unit timestamp, ties by identifier), random (three seeds).
- The walk is identical across arms: seed, then the remaining units of the same packed cluster in stored order up to k, padded from the dense ranking. For the ring arm that is the mirror-latch walk. A multiset assert guards that every arm holds the same units.
- The prefix-cache comparison on automatic clusters already exists through the order-ablation document builder and the cache benchmark's extra-ring input; it is not rebuilt.
- Output goes to a new results folder with a receipt and a short report. The current receipts stay untouched.

**Baselines (step 2).**

- Two arms are added to the MuSiQue open-pool benchmark as additional proposers: BM25 with RM3 (the expansion logic already written in JavaScript for the app retrieval probe is ported), and a cross-encoder re-ranker applied to the union candidate pool.
- Re-ranker model: the small public MS MARCO cross-encoder on a six-layer MiniLM backbone by default, so that it runs on CPU. A larger multilingual re-ranker may be added on a fixed-seed sample if time allows. The model file is placed in the local model cache before the run, because the benchmarks run offline.
- The counterpart-retrieval cross-encoder baseline for Stack Exchange and Ubuntu IRC is a separate small script that reads the same corpus, question and gold inputs as the closure benchmark and writes its own receipt, so that it does not touch the closure benchmark.
- Recall@5 and per-hop support recall are already computed by the open-pool benchmark and held in its receipt; the report table is extended to print them. No rerun of the six existing proposers.
- HippoRAG 2 is not run: it needs LLM extraction at indexing, which this paper excludes by design. The paper says so.

**Answer accuracy (step 3).**

- The existing answer benchmark is run at five passages on both arms over the full answerable question set, on CPU, greedy decoding, fixed seed and the prompt from the three-passage run.
- A short smoke run fixes the time estimate. If the full run exceeds a working day on CPU, a fixed-seed sample stratified by hop count is used and stated.

**PEP corpus (step 4).**

- Source: the public PEP repository. Units are PEP sections. Links come only from PEP headers: superseded-by, supersedes and requires. No pull-request scraping, no API keys.
- Query types: from a section of a superseded PEP, retrieve a section of the superseding PEP; and the reverse. Gold pairs are the header-declared links.
- Arms and measures follow issue #100: flat cosine, BM25, plain clustering, strict-only closure, closure with provenance links; over-merge, top-4 retrieval and build cost.
- The structure-link benchmark is generalized to take the corpus as a command-line choice with a loader per corpus (contracts, PEPs), replacing its fixed input constants.
- The corpus builder records source commit, file hashes and link counts in a receipt.

**Paper rescope (step 5, after steps 1 to 4).**

- Claims are rewritten by the decision rule above. The abstract is cut to the primary claim and its main numbers. The introduction no longer frames the method as general organizational knowledge beyond what the corpora show, and the contracts result is stated in the scope boundaries.
- Withdrawal numbers are presented next to the flat BM25 row that withdraws faster with equal leakage, so that the lifecycle table reads as "rings keep the link structure and cache reuse while staying verbatim".
- Decision history is removed: earlier-specialist rows, diet-row bookkeeping, and in-flight notes. Each boundary is stated once where the claim is made.
- The Qur'an is named as the origin of the ring idea in introduction, related work and conclusion. The symmetry probes stay reported as null and scoped to their measures.
- Citation fixes: Ubuntu corpus author name, HippoRAG 2 venue, late chunking title and venue check, TurboRAG venue check, LFM3 cited by its model card, HippoRAG 1 added, computational chiasmus detection and Prompt Cache added, the SIGIR 2026 document-position reproduction added. Any unconfirmed reference (van Dolder on Sura 2, Mirsattarov) is added only after its page is opened.
- Every new number is registered in the claim audit with its receipt and tokens; the audit must pass with all claims verified.

## Testing Decisions

- A good test checks external behaviour: what a receipt holds, what a retrieval returns, that arms hold the same unit multiset. It does not test private helpers.
- Step 1: each layout arm returns exactly the seed's cluster units up to k, the multiset assert passes for every arm, and random layouts reproduce under a fixed seed. Prior art: the existing ring index and fold tests under the Node test runner, and the Python ring retrieval test.
- Step 2: RM3 on a hand-built three-document index returns the expanded ranking expected by hand; the cross-encoder arm returns a permutation of the candidate pool; the receipt holds candidate counts and timings for each arm. Prior art: the gates dictionary and all-gates-passed pattern in the open-pool benchmark.
- Step 3: the smoke receipt has equal question counts per arm, token counts per context, and no CUDA initialisation. Prior art: issue #98's smoke rule.
- Step 4: the corpus builder asserts that every declared link points at two PEPs present in the corpus, and that unit count equals sections parsed; the benchmark asserts multiset conservation per arm. Prior art: the CUAD benchmark's asserts.
- Step 5: the claim audit exits zero with every claim verified and zero banned literals; the manuscript compiles with no undefined citations. Prior art: the existing claim audit and the CI paper-numbers check.

## Out of Scope

- Training any Weft model on MuSiQue, PEPs, Stack Exchange evaluation questions or any other evaluation corpus.
- Running HippoRAG or HippoRAG 2, which need LLM extraction at indexing.
- Testing other model architectures (state-space, linear attention). The LFM3 result is already measured and reported.
- Multi-pivot rings, hypergraphs and typed role pairs. These are a later paper.
- GraphRAG or summary-tree rebuilds beyond what the lifecycle table already holds.
- Changes to the ring engine's withdrawal behaviour.

## Further Notes

- The four measurements are independent and run in parallel on disjoint scripts and output folders. The paper edits wait for all four.
- The benchmark scripts run offline and on CPU. The workstation's GPU is not needed.
- The prefix-cache and order-ablation receipts are not tracked by git; the claim audit depends on them being on local disk.
- There is no glossary or ADR directory in this repo. The terms used here are the paper's terms: unit, ring, pivot, twin shell, counterpart, proposer, dual-substrate judge, mirror-latch walk, receipt.
