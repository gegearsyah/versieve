# Knowledge as a Ring: simulated review summary (2026-12-08)

Five reviewer reports were written by Haiku agents, each working alone from the paper text: `1-journal-fit.md`, `2-methodology.md`, `3-domain-literature.md`, `4-practical-impact.md`, `5-devils-advocate.md`. Four gave a verdict; all four were major revision. The devil's advocate seat gives no verdict.

This is a simulated review, not a real one. The reviewers read the paper source and some receipts. They did not view the figures or rerun any experiment. The orchestrator checked five of their claims against the paper; those are marked "checked".

## Objections raised by more than one reviewer

1. **No answer-level result.** The paper reports whether passages are retrieved, never whether a final answer is correct. The only answer scores in the paper show 0.0% exact match. Raised by the journal-fit reviewer (its one critical issue) and by the devil's advocate.
2. **The "ground-truth ceiling" wording is wrong.** Checked. Line 367 says the automatic arm goes "beyond the ground-truth ceiling (91.4% Stack Exchange, 98.0% Ubuntu IRC)". The table shows the automatic Stack Exchange arm at 0.9249 against 0.914 for the reference row, and the automatic Ubuntu arm at 0.2568 against 0.980. The 98.0% belongs to the reference row, not the automatic arm. Raised by the methodology reviewer and the devil's advocate; see also the gold-ceiling note.
3. **The fine-tuning claim is too broad.** The abstract says supervised pairwise fine-tuning "consistently trails its own frozen encoder" on unseen corpora. The domain reviewer says the paper's own SWE-bench figure (0.8522) contradicts "consistently", and the external literature reviewed earlier shows the opposite for large-scale training. Raised by the domain reviewer and the devil's advocate.
4. **The literary probe statistic is weak.** The p = 0.029 is uncorrected across nine tests, and the domain reviewer adds that the comparison baseline cuts every link by construction. Raised by the journal-fit and domain reviewers.
5. **Deletion prior work is understated or missing.** The introduction implies deletion is not addressed elsewhere, while other systems document it, and five works named in the earlier scan are absent from the bibliography. Raised by the domain reviewer and the devil's advocate; matches the adoption scan.
6. **No beneficiary or cost bearer is named.** The paper does not say who gains and who carries the curation and retraining cost. Raised by the practical-impact reviewer and the devil's advocate.
7. **Ubuntu IRC rests on 296 queries.** No confidence intervals are given for Tables 2, 3 and 8, and two arms differ by about 11 questions. Raised by the methodology and journal-fit reviewers.

## Objections raised by one reviewer, checked by the orchestrator

8. **The deletion table favours RAPTOR on four measures.** Checked. In the lifecycle table (lines 348 to 354), RAPTOR with leaf deletion scores higher than the ring on cache hit rate (15.34% against 5.19%), recall at four results (0.3529 against 0.3137), withdrawal time (0.16 ms against 0.62 ms) and cache survival (99.89% against 99.33%). The ring's 0.62 ms is printed in bold although 0.16 ms is faster. Raised by the practical-impact and devil's advocate reviewers.
9. **The leakage column mixes measures.** Checked. The same column holds text-leak rates for three rows and a bits-per-token gap for the LoRA row (line 352). Raised by the practical-impact reviewer.
10. **The storage recommendation outruns the LoRA table.** Checked. The paper recommends centre-pivot storage with a folded view (line 488). Centre-pivot scores below flat packing on both models (0.2206 against 0.2254, and 0.2213 against 0.2288). The edge-pivot gain on Qwen is 0.2266 against 0.2254, with no significance test. The fourth arm is still training in #89. Raised by the practical-impact reviewer.
11. **The 1.88% false-merge rate may come from the shared guard.** Checked in part. The paper reports the same pooled figure, 1.88%, for both closure methods (line 294), which suggests the shared lexical guard produces it. The reviewer's per-corpus figure of 18.4% on Estates was not checked.

## Objections raised by one reviewer, not checked

12. **Retrieval budgets differ between arms** in the Stack Exchange table (methodology).
13. **The "zero tuning" constants have no stated origin** (methodology).
14. **The "every number verified" claim covers 45 claims**, while the reviewer counts about 59 numbers in the abstract and roughly 480 table cells (journal-fit).
15. **The limitations section leaves a pair-count mismatch unresolved**, 363,147 against 288,147 (journal-fit).
16. **The RAPTOR row presents the authors' own leaf-deletion measurements and an estimated token count as RAPTOR's behaviour** (domain). The table does print "248,377 est.".
17. **HippoRAG 2 is compared on indexing cost only**, although its ranking mechanism is the closest to the ring walk (domain).
18. **Timing units differ** from deletion reported elsewhere in seconds per share of a corpus (practical-impact).
19. **The cache survival figure comes from a simulated cache**, not a serving stack (practical-impact).
20. **The 24.52 MB file is the encoder only**, and no artifact is published (practical-impact).
21. **The MuSiQue gain may come from a larger budget and a removal step**, not ring geometry (devil's advocate). No measurement was offered.
22. **Ring order ties chronological packing at 0.980 on Ubuntu IRC** (devil's advocate). The orchestrator found no chronological-packing row in that table; the 0.980 row is the reference row.

## Strengths the reviewers reported

- 48 receipts pinned by hash behind the printed numbers.
- Negative results are reported, including the arms that lose.
- The erasure measurement on summary trees has no prior benchmark.

## Suggested order of work before arXiv

1. Correct line 367 and relabel the reference row (small text change).
2. Narrow the fine-tuning claim to small encoders on modest single-domain pair sets.
3. Add the deletion prior work to the introduction, prior-art table and bibliography.
4. State one primary claim, and say plainly that the paper measures retrieval, not answers, until an answer-level result exists.
5. Split the leakage column and remove the bold from 0.62 ms.
6. Hold the centre-pivot recommendation until the fourth LoRA arm in #89 reports. **Resolved 2026-12-09, negatively:** `lfm3-ring-edge` scored 0.2230 against flat 0.2288 (Holm p = 0.002), and the Qwen edge-pivot edge over flat is not significant (p = 0.83). No ring arm beats flat linker packing on either backbone. The paper was edited the same day: the storage recommendation now rests on retrieval alone, and all "surpassing flat linker" claims carry the paired statistics. See `7-revision-99-formalism.md` Sections 6.3 and 6.4. On 2026-12-10 the founder ruled the closed-book training comparison out of scope: Table 11 and its paragraph were cut, and the negative result is kept as one limitations sentence.

## New run: Stack Exchange ring method on MuSiQue

The zero-training ring method from the Stack Exchange table was run on all 2,417 MuSiQue development questions over the 21,100-passage open pool, on CPU with the same small encoder as ordinary retrieval. Receipt: `results/weft-public-multihop-bench/receipt-musique-pivot-ring-q2417.json` (393 seconds, 2 threads, no GPU, no training on MuSiQue).

| Method | All passages in top 5 | All passages in top 10 | Supporting passages in top 5 | Supporting passages in top 10 |
|---|---|---|---|---|
| Ordinary cosine retrieval | 11.3% | 17.3% | 45.5% | 52.8% |
| Stack Exchange ring method, adapted | 4.4% | 11.7% | 36.5% | 45.7% |
| Ring walk (existing receipt, same encoder) | 17.4% | 27.6% | not in this run | not in this run |

Reading: the Stack Exchange method does not transfer to MuSiQue as adapted. It scores below ordinary retrieval at both budgets, while the ring walk already scores above it. The adaptation pinned each ring to the query text, because MuSiQue has no question units inside the corpus, and set the time and author terms to zero. The receipt carries no confidence intervals, so treat the sizes of the gaps as provisional. This result does not go into the paper; it records that the two tables measure different methods.

## Result added 2026-12-09: 400-question MuSiQue answer run (issue #98)

Same design as the 40-question smoke, now 400 questions (134 two-hop, 133 three-hop, 133 four-hop), one encoder, one reader (Qwen2.5-1.5B-Instruct, greedy), context budget k=3, CPU, no training on the evaluation data. Receipt: `results/weft-public-multihop-bench/receipt-musique-answer-q400.json`. The run was interrupted twice by low memory and resumed from saved answers; the final pass answered the last 87 questions in 1,542 seconds.

| Arm | Exact match | Token F1 | Answer in context | Mean context tokens |
|---|---|---|---|---|
| No context | 2.3% | 8.3% | 0% | 0 |
| Flat top-3 | 9.8% | 17.1% | 33.3% | 405 |
| Ring walk top-3 | 12.5% | 19.4% | 35.3% | 421 |

Paired ring minus flat: exact match +2.75 points, 95% interval -0.25 to +5.75, one-sided p = 0.041 (24 better, 13 worse, 363 tied); F1 +2.34 points, interval -0.54 to +5.34, p = 0.057.

Reading: the ring walk beats flat retrieval at a matched budget, and the effect is in the same direction as the 40-question smoke. The evidence is borderline, not settled: the intervals include a small negative, F1 misses the 0.05 line, and the ring arm used about 4% more context tokens. The claim the paper can carry is "a consistent positive effect on multi-hop questions at a matched budget", with the interval stated, not "significant improvement".

## Result added 2026-12-10: full 2,417-question MuSiQue answer run (issue #98)

The full development set, same design as the 400-question run. The run was stopped twice by low memory and resumed from saved answers; the 400 earlier answers were reused and came out identical. Receipt: `results/weft-public-multihop-bench/receipt-musique-answer-q2417.json`; per-hop breakdown: `results/weft-public-multihop-bench/per-hop-musique-answer-q2417.json`.

| Arm | Exact match | Token F1 | Answer in context | Mean context tokens |
|---|---|---|---|---|
| No context | 1.8% | 7.2% | 0% | 0 |
| Flat top-3 | 10.6% | 18.4% | 34.0% | 400 |
| Ring walk top-3 | 13.5% | 21.1% | 39.5% | 421 |

Paired ring minus flat over all questions: exact match +2.94 points, 95% interval +1.74 to +4.18 (149 better, 78 worse); F1 +2.65 points, interval +1.45 to +3.86.

| Hops | Questions | Exact match flat | Exact match ring | Difference | 95% interval |
|---|---|---|---|---|---|
| 2 | 1,252 | 12.1% | 18.3% | +6.23 | +4.23 to +8.15 |
| 3 | 760 | 10.1% | 10.1% | 0.00 | -1.84 to +1.84 |
| 4 | 405 | 6.7% | 4.9% | -1.73 | -3.70 to +0.25 |

Reading: the whole gain sits on two-hop questions. Three-hop questions are unchanged and four-hop questions lean the other way without reaching significance. Three passages cannot hold all four supporting passages of a four-hop question, and no larger budget was run. The pooled gain is lifted by the two-hop share of the sample; the 400-question run used equal shares per hop, which is why it showed a smaller gain with an interval crossing zero.

Effect on the review: item 1 (no answer-level result) now has an answer-level measurement, and it supports only a two-hop claim. The paper says that in the abstract, the contributions list, Section 7, the scope boundaries and the conclusion. The claim audit gained entry `KAAR-46` and passes 46 of 46.

## Result added 2026-12-09: contracts without threads (issue #100)

Same-contract links in the provenance slot, 510 CUAD contracts, 22,914 passages, one encoder (all-MiniLM-L6-v2), 2,139 queries on held-out contracts, CPU. Receipt: `results/weft-structure-link-closure-bench/receipt.json`.

| Arm | Recall@4 of same-category passages | Mean cluster size | Largest size |
|---|---|---|---|
| Flat cosine | 28.5% | not grouped | not grouped |
| BM25 | 36.3% | not grouped | not grouped |
| Average linkage | 39.0% | 31.1 | 306 |
| Strict rule only (defaults) | 15.7% | 3.9 | 24 |
| Strict rule plus links (defaults) | 15.7% | 3.9 | 24 |

Reading: the links changed three merges and no retrieved set. Paired difference between the last two arms: 0.000 with an interval of 0.000 to 0.000. The second rule did nothing measurable on contracts. Three limits on the comparison: the two ring arms filled three slots after the seed was removed against four for the other arms; the cosine between contract passages is high (median best-neighbour score 0.79, 3.9% of passages are exact duplicates), so the default thresholds admit almost nothing and a higher set gave 25.1% for both ring arms; and the ring arms scored with an index built from clusters the strict rule made, not from clusters the second rule was meant to admit. This result does not go into the paper as support for the ring on documents.

Diagnosis, same day (receipt: `results/weft-structure-link-closure-bench/diagnosis.json`, twelve engine calls, settings changed one at a time):

| Change from the defaults | Passages that changed group when links were added | Recall@4 with links |
|---|---|---|
| None | 94 | 15.7% |
| Look-alike check switched off | 4,039 | 15.2% (15.8% without links) |
| Size cap raised to 128 | 207 | 14.5% |
| Central-passage bar lowered to 0.45 | 228 | 15.7% |
| Trigger and central bar lowered | 255 | 15.7% |
| All four relaxed | 13,237 | 12.0% (14.6% without links) |

Reading: the look-alike check is what holds the links back at the shipped settings. Released, the links join passages of one contract and recall falls. Only 22 of 510 contracts hold a passage related at 0.56 or more to every other passage of that contract, so the rule's central passage is rare in contracts. Two limits: the diagnosis counts groups at 4,674 for the default strict rule against 2,867 in the first run for the same recall (15.7%), a difference I have not traced; and the ring arms still filled three slots against four.

## Result added 2026-12-10: origin of the closure constants and scope on documents

Both were open questions the founder could not answer, so they were answered from the repository (`7-revision-99-formalism.md` Sections 6.6 and 6.7).

- Origin of the constants: the printed values are those of the Ubuntu IRC run of the closure benchmark and equal the engine's defaults for the three thresholds. No search over them is recorded. They are not one configuration used everywhere; an earlier receipt records per-corpus values ($0.55$ and $0.25$ on Stack Exchange, $0.65$ and $0.35$ on Ubuntu IRC). The paper says this after Definition 1.
- Scope on documents: every retrieval gain in the paper is measured on question and reply-thread corpora or on pools queried by multi-hop questions. The contracts run (issue #100) is now in the paper as boundary (6): the closure rule scored below flat cosine there and the second admission rule changed no retrieved set.

The same pass applied the remaining text fixes from the review summary order of work: deletion prior work and citations, the narrowed fine-tuning claim, the split leakage column with bold removed from the ring row, and a stated primary claim.

## Limits

- The reports were written by one model family at a low cost tier, so their agreement is not evidence of independent error.
- Counts of numbers and cells in items 14 and 15 come from one reviewer's own count.
- The review skill's formal checker scripts, provenance record and author letter were not run.
