# Is the ring a generalist? Scan on pivot meaning, datasets and evidence

Date: 2026-12-09. Request: the founder asked whether the ring holds value on documents that are not questions, which datasets fit that scenario, and whether the current corpora lean toward question threads because of the MeMo discussion. The private "Compliance Research" folder was not read, per ruling.

Method: five parallel Haiku agents, each on one strand, each allowed to report only sources it opened. Strands: (1) what a centre is in prior systems, (2) public non-thread datasets, (3) published evidence for structure over flat retrieval, (4) a devil's advocate reading of the paper and the formal statement, (5) low-overlap pair types in ordinary documents. I re-checked the engine and bench code myself for the claims marked "code". Sources were opened by the agents and not re-opened by me.

## 1. Verdict

**The skew is real, and it sits in the engine's second rule, not only in the benchmarks. The pivot itself is not the problem.**

- **The middle point keeps a meaning on any document.** The pivot is the passage with the highest summed relatedness to the rest of its group. On a folder of compliance explanations it is the passage that best represents one topic. That idea is standard: extractive summarization picks its sentences the same way (LexRank, degree centrality, arxiv.org/abs/1109.2128, abstract only). Every prior system has a centre of some kind (Section 2).
- **The two ends and the second rule do not carry over.** The ring is stored between an opening unit and a closing unit. The rule that admits a low-overlap pair needs either an opening-plus-closing pair or a reply chain. On documents with no questions and no reply chains every passage is "neither", so that rule never fires and the ring falls back to two-threshold complete linkage (code: `classifyDiscourseRole`, `src/weft-v2-ring-engine.js` line 318; the rule at lines 896 to 897 and 1021). The paper's own table shows this fallback: complete linkage scores 0.050, 0.048 and 0.055 on the three document estates, below average linkage on two of them (Table `tab:hierarchy`).
- **No ring has been built on a non-thread corpus.** The paper reports ring assembly and the lifecycle only on Stack Exchange (66,959 units) and Estates documents (paper lines 319 and 328).
- **What is already generalist:** the pair scorer (the graph judge), which the paper reports on Estates, Enron and SWE-bench without parameter changes, and the erasure property, which depends on verbatim storage and not on document type.

## 2. What stands in for the centre and the pair in prior systems

| System | Centre | How chosen | Source |
|---|---|---|---|
| RAPTOR | A generated summary of a cluster, stored as a parent node | Clustering of chunk vectors, repeated per level | arxiv.org/abs/2401.18059 |
| GraphRAG | A community and its summary | Leiden partition of the entity graph | arxiv.org/abs/2404.16130 |
| HippoRAG, HippoRAG 2 | No central passage; ranking by graph walk from the query | Entities and phrases, seeded by the query | arxiv.org/abs/2405.14831, 2502.14802 |
| LexRank | Highest-centrality sentence | Summed similarity to the other sentences | arxiv.org/abs/1109.2128 |
| LlamaIndex auto-merging and parent retrieval | The parent chunk, made by the parser | Document structure | developers.llamaindex.ai |
| Late chunking | The whole document behind every chunk | Document structure | arxiv.org/abs/2409.04701 |

No source stores passages in a mirrored order around a member passage. RAPTOR is the closest in shape (cluster, one representative, retrieval through it) and LexRank is the closest in how the centre is chosen. No source gives an analogue of question-and-answer complementarity for ordinary documents; the nearest mechanisms are sibling chunks under one parent, document order, and explicit links.

## 3. The smallest change that makes the rule general

The engine already accepts a set of provenance-linked pairs and admits low-overlap pairs that are linked directly or through the witness (bench script `scripts/run-weft-pivot-closure-bench.py`, parameter `provenance_pairs`, lines 400 and 592 to 602). On forums the links are replies. On ordinary documents the same slot can carry "same document" or "same section" links. That needs no new rule, only a feed of pairs from the document structure.

Candidate pair types on ordinary documents, with the sources that define them:

| Pair type | Annotated by | Scorable without new labelling |
|---|---|---|
| Issue and fix | SWE-bench (issue to pull request, checked by tests) | yes |
| Claim and evidence | FEVER, SciFact | yes |
| Question and evidence passage in a long report | DocFinQA, FinanceBench | yes, by evidence location |
| Rule and exception | CUAD has both clause types, no link between them | no |
| Requirement and procedure | nothing found | no |

Issue and fix is the closest generalisation of question and answer for a company: one side states a need in words, the other satisfies it with little shared wording.

## 4. Datasets for the real scenario

| Dataset | Documents | Structure usable as ground truth | Licence | Source |
|---|---|---|---|---|
| CUAD | 510 commercial contracts | 41 clause categories with character spans | CC BY 4.0 | arxiv.org/abs/2103.06268 |
| ContractNLI | 607 NDAs | Evidence spans per hypothesis, pages apart | CC BY 4.0 | arxiv.org/abs/2110.01799 |
| LEDGAR | 80,000 contract provisions | One provision label each | CC BY 4.0 (to confirm) | huggingface.co/datasets/coastalcph/lex_glue |
| SWE-bench | 12 repositories with issues | Issue to pull request, test patch | MIT | arxiv.org/abs/2310.06770 |
| DocFinQA | 801 annual filings | Questions with an evidence chunk | to confirm (MIT or CC BY-NC-SA) | arxiv.org/abs/2401.06915 |
| FinanceBench | 361 filings | Questions with evidence text and page | CC BY-NC 4.0, 150 cases public | arxiv.org/abs/2311.11944 |
| GovReport | 19,463 government reports | Summaries only | not stated | huggingface.co/datasets/ccdv/govreport-summarization |

Recommended order:

1. **Estates v5, already on disk.** No new corpus. Re-run the closure with three settings: strict rule only, strict rule plus same-document links, and average linkage. This is the cheapest falsifier of "the ring adds nothing off-thread".
2. **CUAD.** Real negotiated documents with clause labels, so grouping quality can be scored against clause category and same-contract membership without human labelling.
3. **SWE-bench.** Already used in the paper for the judge; gives the issue-and-fix pair with an executable check.

Not suitable: NarrativeQA and GovReport (answers or summaries only, no structure), DocFinQA as a multi-document test (it is single-filing).

## 5. What the literature says about structure over flat retrieval

- **Gains are small on factual lookup.** RAPTOR gains 0.8 points from content clustering over contiguous chunks in its own ablation. HippoRAG 2 reports that earlier structure methods fall below strong embeddings on fact questions (Natural Questions F1 46.9 and 50.7 against 61.9). An independent benchmark reports BM25 above the best graph method on true-or-false questions (arxiv.org/abs/2506.02404).
- **Gains appear on multi-step questions.** HippoRAG 2 reports +5.0 and +13.9 recall@5 on MuSiQue and 2WikiMultiHopQA over a strong embedding model.
- **Cost is the usual objection.** One evaluation reports GraphRAG construction at 57 times the cost of plain retrieval and 44.87 seconds per query against 0.02 for RAPTOR (arxiv.org/abs/2502.11371).

Consequence for this paper: a generalist claim must be shown against a flat baseline that uses the same encoder, at a matched context budget, with answer accuracy and not recall alone. The answer bench in issue #98 is that design.

## 6. Answer to the MeMo question

Partly. MeMo and hierarchical memories are not about question threads; they store knowledge in model weights. The thread vocabulary comes from the benchmark corpus: Stack Exchange was ruled the primary public corpus on 2026-11-30, with tags as themes and reply chains as threads. The design talk then took "question and answer" as the model of a counterpart pair, and the second rule was written around it. So the corpora and the rule were pulled toward threads together, and the pull came from the corpus choice, with the MeMo discussion reinforcing it.

## 7. The measurement that decides it

On Estates v5, then CUAD, with one encoder and no training:

| Arm | Rule |
|---|---|
| Flat | Cosine top-k, no grouping |
| Plain clustering | Average linkage |
| Strict only | Rule (L) |
| Strict plus structure links | Rules (L) and (W) with same-document links |

Report grouping quality against the labelled structure (themes on Estates, clause category and contract on CUAD), the share of low-overlap pairs admitted, and answer accuracy at a matched budget where a question set exists. The ring is generalist if the fourth arm beats the second and third. If it does not, the contribution is the pair scorer and the erasure property, and the ring order is a forum feature.

CPU is enough for the first step: it re-scores pairs already on disk. The GPU stays reserved for issue #89.

## 8. Not verified

- Source URLs were opened by the agents, not by me. LexRank was read at abstract level only.
- NarrativeQA's identifier is 1712.07040; the strand was given 1712.01340 by mistake.
- Licences for LEDGAR, DocFinQA and GovReport are unresolved.
- Whether Estates passages receive opening or closing roles from the role classifier was not checked; the Estates table row in the paper suggests they do not help.
- Whether the paper's closure row was produced with a clearance margin of 0.06 and maximum size 28, or 0.08 and 24. The script has both calls and the receipt records neither (noted in files 6 and 7 in this folder).
