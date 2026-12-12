# Revision assessment for issue #99: is the formal statement worth adding?

Mode: paper revision, run against the five simulated review reports in this folder. Status: T1 to T5 and the listing were applied to `paper/versieve-knowledge-as-a-ring.tex` (T1 to T4 and the listing on 2026-12-09, T5 on 2026-12-10). The six-panel pipeline figure was drawn and visually checked on 2026-12-10. See the revision log in Section 6.

## 1. Verdict

**Add the formal statement, the pipeline figure and the code listing now. Do not hold them for a deeper upgrade.**

- **Worth doing.** The upgrade answers four of the review's objections directly (Section 3) and gives the paper the one thing a reader currently cannot get: a statement of the rule that can be compared with standard clustering in one line.
- **Possible now.** The paper is 18 pages and goes to arXiv first, so no page limit binds (Section 2).
- **The deeper upgrade is not worth waiting for.** A second grouping level above rings is not implemented. The earlier attempt at a hierarchy (issue #80) closed on two measured failures, and the open question it left (issue #82) needs a new instrument and a research run. Holding the paper for it would delay a change that costs about one page of work.

## 2. Feasibility (checked)

| Question | Finding | Where checked |
|---|---|---|
| Page budget | 18 pages now. Estimate for the upgrade: about one page in total (text about 0.6 page, one full-width figure about 0.35 page, listing about 0.1 page). | `versieve-knowledge-as-a-ring.pdf`, 18 pages |
| Page limit | None binding. The paper uses the MLSys template with the `accepted` option and is ruled standalone and arXiv-first. | `versieve-knowledge-as-a-ring.tex` line 24 |
| Equations | Allowed. `amsmath` and `amssymb` are already loaded. | lines 7 and 8 |
| Algorithm and listing packages | `algorithm.sty` and `algorithmic.sty` are in the paper folder but not loaded. The proposal uses an enumerated list and `verbatim`, so no package change is needed. | folder listing |
| Current content | Zero displayed equations, zero definitions, zero algorithm boxes, zero code listings. | Section 1 of the proposal file |
| Constants match the receipts | The thresholds printed in the proposal (0.60, 0.56, 0.34) are the defaults of the script that produced the paper's ring row. The receipt itself does not record them, so the match rests on the script defaults. The clearance margin and maximum size are not settled: the script calls the closure with 0.06 and 28 in one place and 0.08 and 24 in another, and the paper prints neither. | `scripts/run-weft-pivot-closure-bench.py` lines 401 to 406, 1257 to 1258, 1859 to 1860 |

## 3. Why it matters for reviewers

| Review item | Does the upgrade answer it? | How |
|---|---|---|
| Item 13: the "zero tuning" constants have no stated origin | Partly. It makes each constant visible and gives it a symbol, so one origin sentence per constant becomes possible. The origin itself is not in the proposal and must come from the authors. | Definition 1 |
| Item 21: the gain may come from a larger budget and a removal step, not ring geometry | Partly. Definition 3 states the retrieval rule and the budget exactly, so a reader can see what is compared. It does not settle the objection; a measurement must do that. | Definition 3 |
| Item 12: retrieval budgets differ between arms | Partly, for the same reason. | Definition 3 |
| Item 10: the storage recommendation outruns the LoRA table | No. This needs the fourth LoRA arm from issue #89. | not addressed |
| Items 2, 3, 5, 6, 7 and the other single-reviewer items | No. These are wording, citation, confidence-interval and framing changes that the formal statement does not touch. | not addressed |

The strongest reason is not on the review list. A reader who wants to know what is new currently has to reconstruct the rule from a paragraph. With the one-line contrast (rule (W) in the proposal), the claim "a pair that does not match is still grouped when both sides match one shared unit" can be read, checked and argued against.

Norm check, from general knowledge and not re-fetched in this run: the three closest prior systems (RAPTOR, HippoRAG and GraphRAG) all present their method with a step-by-step figure and a formal description. A paper that presents a new retrieval structure without either asks more of its reader than those papers do.

## 4. Proposed patch (not applied)

Five targets, in file order. Each cites the line it replaces or follows.

| Target | Line | Operation | Proposed text |
|---|---|---|---|
| T1 | 291 | Insert before the paragraph "From strict-latch cliques" | Problem setup, Definition 1 (closure rules (L) and (W)), and the one-line contrast. Source: Section 2 of `6-method-formalism-proposal.md` |
| T2 | 319 | Replace the first two sentences ("Within each cluster $U$ ... as $A$-$B$-$X$-$B'$-$A'$ ... within $1{,}024$-token packed documents") | Definition 2 (concentric ring) and the fold equation. The existing numbers and the receipt reference after those sentences stay |
| T3 | 366 | Insert after the first sentence of "Pivot-witnessed counterpart retrieval" | Definition 3 (mirror-latch walk) |
| T4 | 331 | Insert after the "Surgical withdrawal" bullet | Proposition 1 (withdrawal) with its proof sketch, and one sentence stating that closure is evaluated once and not re-run across rings after a withdrawal |
| T5 | after T1 | New sentence, needs author input | One clause per constant on where it came from, or a statement that it was fixed once on one corpus |
| Figure | after Figure `fig:arch` (line 68) | New full-width figure | Six panels as specified in Section 4 of the proposal file. Requires one new drawing function |
| Listing | after T4 | New `verbatim` block | The six-line listing in Section 5 of the proposal file |

## 5. Three facts the patch would state that the paper does not say now

1. Closure is evaluated once. After a withdrawal, the surviving units of an affected ring stay in one ring and the admission rule is not re-checked.
2. The admission witness and the stored pivot are chosen by different rules and are usually, but not always, the same unit.
3. A pair with no score counts as zero, which is why the plain latch rule alone is not enough.

These are properties of the engine, read from `src/weft-v2-ring-engine.js`. Stating them is safer than leaving a reviewer to find them.

## 6. Revision log

| Target | Status | Note |
|---|---|---|
| T1 | Applied 2026-12-09 | Setup paragraph, Definition 1 with rules (L)/(w1)-(w3) inserted before "From strict-latch cliques". The (W) align was restructured (three one-line tests, quantifiers in prose) because the original single align overflowed the column by 356pt. The redundant standalone contrast equation was dropped into prose for the same reason. Constants printed as the bench values $\mu{=}0.06$, $N{=}28$ tied to the cited pivot-closure receipt, not the engine defaults 0.08/24. |
| T2 | Applied 2026-12-09 | Definition 2 (concentric ring, Equation eq:ring) replaces the first sentences of "Lossless serialization"; the fold is now Equation eq:fold. Existing numbers and receipts kept. |
| T3 | Applied 2026-12-09 | Definition 3 (mirror-latch walk) inserted after the first sentence of the retrieval paragraph. In the same edit the wrong "Beyond the ground-truth ceiling" sentence (review item 2) was corrected: the paper now states the reference ceiling per corpus and that the automatic arm passes it on Stack Exchange ($92.49\%$) and remains below it on Ubuntu IRC ($25.68\%$). |
| T4 | Applied 2026-12-09 | Proposition 1 (withdrawal) with proof sketch, the closure-evaluated-once sentence, and the verbatim listing inserted after the lifecycle bullets. Listing wrapped to 9pt/42 columns; the two-column layout rejected longer lines. |
| T5 | Applied 2026-12-10 from repository evidence | The founder did not know the origin, so it was traced in the scripts and receipts (Section 6.6). The sentence now says the printed constants are those of the Ubuntu IRC run, equal the engine defaults for the three thresholds, were not searched for these runs, and are not one configuration used everywhere. |
| Figure | Drawn 2026-12-10 | `draw_pipeline_figure` in `scripts/draw-weft-v2-figures.py` writes `fig_kaar_pipeline.pdf`; the paper includes it as Figure 2 (`fig:pipeline`) after the architecture figure. See Section 6.5. |
| Listing | Applied with T4 | Not executed as written; signatures match the public engine functions. |

Compile check after all edits: `pdflatex` twice, 19 pages, zero errors, one 0.72pt overfull (invisible), no undefined references. Paper grew from 18 to 19 pages.

## 6.1 External audit of the inserted formalism (2026-12-09), adjudicated

An external audit of Sections 6 to 7 found one real defect and a list of suspected typos. Each was checked against the source (`versieve-knowledge-as-a-ring.tex`, `src/weft-v2-ring-engine.js`, `scripts/draw-weft-v2-figures.py`):

1. **Mirror off-by-one in Definition 2 when $w$ is present: CONFIRMED, and it is engine behavior, not a paper typo.** `compileConcentricRingOrder` places the unpaired unit at index 1 (`[anchorA, ...odd, ...]`, engine line 1114) and `RingKnowledgeIndex` defines the mirror as `n - 1 - pos` (line 1477). With $w$ present, $\pi$ sends $u_k$ to $u'_{k+1}$, $w$ to $u'_1$, and $X$ to $u_m$. The audit's suggested fix (move $w$ to the center) would describe an engine that does not exist and would break faith with the receipts, so the paper instead now states the shift explicitly: twin shells are equidistant from $X$ by construction, and $\pi$ aligns with the twins only when no unpaired unit exists. A one-line note that the fold skips out-of-range positions was also added. If the founder wants $\pi$ to align with twins in even-length rings, that is an engine change plus a rerun of every retrieval receipt, not a paper edit.
2. **Suspected Eq. 1 typos ((wl)/(w1), coMP, Cyrillic к, missing \\notin, min without backslash): all NOT CONFIRMED.** The source reads `(w1)`, `\textsc{comp}`, `$n\notin M$ with $\ell(m,n)<\kappa$`, and `\min(\tau_p,\tau_c)`; the audit read a text extraction of the PDF, where small caps and math extract garbled.
3. **Suspected Unicode arrow/≤ glyphs rendering blank (Abstract, Sections 5/7, Tables 5/7/10): NOT CONFIRMED in source.** No Unicode arrows exist in the .tex; all 58 arrows are math-mode `\to` and render correctly. The gaps are extraction artifacts between adjacent table cells and numbers.
4. **"Owen2.5-1.5B", "1fm3", "0(1)", "น:134" in figures/tables: NOT CONFIRMED in source.** The .tex and `draw-weft-v2-figures.py` contain only `Qwen2.5-1.5B`, `lfm3`/`LFM3-1.7B`, and `O(1)`. A visual check of the compiled PDF pages 7 to 9 was run separately to rule out font-rendering defects (result recorded below).
5. **Missing closing parenthesis in the Abstract: NOT CONFIRMED.** Parenthesis counts balance on both abstract lines (21/21 and 6/6).
6. **"unitMultiset Equal" space, stray "naive", "[ [X,...]" double bracket: NOT CONFIRMED.** The source reads `\texttt{unitMultisetEqual}`; "naive frozen cosine" is legitimate prose mid-paragraph; the double-bracket phrase was already removed by the T2 edit (the audit read the pre-edit PDF).
7. **Table 5 missing "[" on Enron CIs, Table 7 "005", Table 8 duplicate header: NOT CONFIRMED.** All Enron CIs carry brackets; the only "005" substrings are inside "+0.1005"; the second "Index or Baseline" row is the required header of the second panel of `tab:retrieval`, whose columns mean different things (Any/Best/Author-Disjoint vs Closing-Fix/Complete/Low-Overlap) and must stay.

Recompile after the Definition 2 fix: 19 pages, zero errors, no undefined references, the same single 0.72pt overfull.

## 6.2 Visual check of the compiled PDF (2026-12-09)

A visual inspection agent rendered the compiled PDF (19-page build) and adjudicated the five claims that greps could not settle:

1. Arrows and $\le$ render correctly (U+2192 in CMSY10, visible at 12x zoom). `pdftotext` drops the math-font arrow because it has no ToUnicode map, which explains every "blank arrow" reading in the audit. No parenthesis is missing in the abstract.
2. Figure 3 panel (b) reads "O(1)" (capital O) and its x-axis tick labels are "u:134", "u:2681", "u:11403", "t:3502", "t:12459", "t:15627" in DejaVuSans. No Thai codepoints exist anywhere in pages 7 to 10. Both figure-glyph claims were extraction artifacts.
3. "Qwen2.5-1.5B" and "LFM3-1.7B" spellings are correct everywhere in the text layer. The "1fm3" reading comes from the monospace receipt path `results/weft-se-bench-sqa/lfm3-ring-center/...`, where the typewriter lowercase l is a bare stroke indistinguishable from a digit 1 at reading size. Not a defect.
4. **Figure 5 panel (b) callout/legend overlap: confirmed real.** The teal callout at axes-fraction (0.98, 0.96) ran into the two-column legend's right half and its first line was mostly obscured. The audit's ylim-135 suggestion would not have helped: both elements are axes-fraction anchored, so the fix was to move the callout to (0.98, 0.80) and raise the panel ylim from 128 to 150 for bar headroom (`draw_openpool_lifecycle_figure` in `scripts/draw-weft-v2-figures.py`); only `fig_kaar_openpool_lifecycle.pdf` was regenerated from the pinned receipts and the paper recompiled. A follow-up visual check of the rebuilt page 10 confirms the fix: the callout sits below the legend with a clear gap, both its lines fully legible, and clear of the bars and value labels (clearance to the "97"/"99" labels is tight, about 1 to 2 pt, but nothing overlaps).

## 6.3 Tenth LoRA arm landed; training-order claim corrected (2026-12-09)

The fourth ring-ordered LoRA arm (\texttt{lfm3-ring-edge}, receipt 2026-12-09 12:14) completed the $2 \times 5$ grid, and `results/weft-v2-ring-lora-stats/receipt.json` was regenerated with all ten arms (no pending arms). Verdict from the paired tests (1,854 questions, permutation plus 10,000-resample bootstrap, Holm across all within-model contrasts):

- Edge-pivot vs flat linker: Qwen2.5-1.5B $+0.0012$, CI $[-0.0016, +0.0041]$, $p = 0.83$ (tie); LFM3-1.7B $-0.0058$, CI $[-0.0081, -0.0036]$, $p = 0.002$ (significant loss). No ring arm beats flat packing on either backbone.
- Edge vs center: significant on Qwen ($+0.0059$, $p = 0.002$), null on LFM3 ($+0.0018$, $p = 0.54$).
- Linker curation vs theme/random controls: significant on both models ($p_{\mathrm{Holm}} = 0.0006$), untouched.

This resolves review item 10 negatively. Six passages were edited the same day (abstract, contributions bullet, Section 7 LoRA paragraph, Table 11 caption and LFM3 row, limitations item 4, conclusion): every "surpassing flat linker" claim is replaced by the paired result, the centre-pivot storage recommendation now rests on retrieval alone, and the fold's value for in-context readers is stated as untested. Recompile after the edits: 19 pages, zero errors, the same single 0.72pt overfull.

## 6.4 Training lane cut from the paper (2026-12-10)

Founder ruling: the paper serves readers who already run a large model, so the closed-book LoRA training comparison is out of scope. Comparable papers keep one lane each (MeMo trains knowledge into weights and has no retrieval index or deletion answer; RAPTOR, HippoRAG and GraphRAG are retrieval only for a frozen reader).

What was removed from `versieve-knowledge-as-a-ring.tex`: Table 11 (`tab:lora`), the "Matched-budget LoRA and the causal folding duality" paragraph, the closed-book LoRA sentence in the abstract, the LoRA clause in the fourth contributions bullet (retitled "Concentric retrieval and encoder-agnostic open-pool ring walking"), the "and LoRA" in the Section 7 title, and the ring-order training clause in the conclusion.

What stays: the memorization probe, which is erasure evidence and not a training claim ($+0.4419$\,bpt, $11{,}898.9$ to $14{,}269.6$\,s GPU retrain, $0.0\%$ weight preservation; lifecycle bullet, lifecycle table row, abstract, prior-art table row).

The negative result is now recorded in one limitations sentence with its paired statistics and the stats receipt. The claim audit entry `KAAR-45` gained the `lfm3-ring-edge` receipt and token `0.223034`, so the `0.2230` in that sentence is traced. Audit after the cut: 45 of 45 claims pass, zero banned literals. Recompile: 19 pages, zero errors, the same single 0.72pt overfull.

Cost of the cut: the six-arm curation result (linker-curated data beats theme and random controls, Holm $p = 0.0006$) is no longer in the paper; it remains on disk in the receipts.

## 6.5 Six-panel pipeline figure (2026-12-10)

`draw_pipeline_figure` in `scripts/draw-weft-v2-figures.py` draws six panels left to right: verbatim units, pair proposal by shared anchors and dense scores, the pair score $s$ and trap penalty $\ell$, admission by the latch rule against a rejected trap pair and admission through a witness $X$, the ring with its mirror map and causal fold, and a withdrawal that rebuilds one ring. It is the only figure in the script that reads no receipt; it prints no number, and the caption says so. It is wired into `generate_all`, so the normal runner regenerates it.

In the paper it is Figure 2 (`fig:pipeline`), placed after the architecture figure and cited in the introduction; its caption points to Definition 1, Definition 2 and Proposition 1, which received the labels `def:ring` and `prop:withdrawal` for that purpose. Figure numbers after it moved up by one, and the paper's own references follow the labels.

A visual inspection of the rendered page was run five times. The first render had real defects: panel titles and captions crossing panel borders, arrows straddling the borders, the mirror arcs drawn in the wrong place, and two tiles with the wrong role colour. Each was fixed and re-checked. The last render is clean on text crossing borders, text overlapping lines, boxes or other text, and clipped glyphs.

## 6.6 Origin of the closure constants (2026-12-10)

The founder could not say where the constants came from, so the origin was traced in the repository.

- The printed set ($0.6$, $0.56$, $0.34$, margin $0.06$, cap $28$, trap $0.15$) is passed by the Ubuntu IRC section of `scripts/run-weft-pivot-closure-bench.py` (lines 1228 to 1258). The pivot-closure receipt does not record them.
- The three thresholds equal the defaults of `src/weft-v2-ring-engine.js`. The engine's margin and cap defaults are $0.08$ and $24$, and the benchmark's wrapper uses the same.
- No search over these values is recorded. The bench script has no sweep code, and the only receipt with a per-corpus sweep (`results/weft-v2-ring-closure-hierarchy/receipt.json`) belongs to the closed hierarchy lane and tuned different parameters to different values.
- The constants are not uniform across experiments. `run-weft-ring-retrieval-bench.py` calls its Stack Exchange values (pivot $0.55$, latch $0.25$) "tuned ... from Step 3" and uses pivot $0.65$, latch $0.35$ on Ubuntu IRC; the receipt records both pairs. The Estates section of the pivot-closure bench rescales pair scores and passes another set. The Stack Exchange section of that script calls no closure function in its own body, so which cluster set it uses was not traced.
- The MuSiQue open-pool walk does not use these constants at all; it is a separate mechanism whose thresholds are derived from the data.

What the paper now says (after Definition 1): the constants are those of the Ubuntu IRC run, are the engine's defaults for the three thresholds, were not searched, are not one calibrated configuration, and the two per-corpus pairs from the earlier receipt are printed. The earlier sentence "the receipts cited below pin every number" was removed because the pivot-closure receipt does not record the constants.

## 6.7 Remaining review fixes applied in one pass (2026-12-10)

- Deletion prior work: five works added to the bibliography and the text (arXiv 2405.20446, 2410.15267, 2606.18497, 2512.06200, 2602.15553), with a new paragraph in the introduction and a new row in the prior-art table (now fifteen families). The Lightfoot row states its corpus size and deletion time in seconds. Bibliographic data was taken from the arXiv API and the three abstracts were reopened.
- Fine-tuning claim narrowed in the abstract, contribution 1, the prior-art table and boundary (1): small encoders fine-tuned on single-domain pair sets.
- Lifecycle table: the LoRA memorization figure moved to its own column headed "Retained (bpt)"; the ring row is no longer bold on measures where another row is faster; bold now marks the best value per column, and the caption says so.
- Primary claim stated in a new paragraph after "Scope of claims".
- Scope on documents: new boundary (6) reports that the retrieval gains are measured on question and reply-thread corpora and on multi-hop question pools, and that on 510 contracts the closure rule scores below flat cosine and the second admission rule changed no retrieved set.
- Abstract wording changed from "Every number in this paper" to "Every number measured in this paper's own runs", because Lightfoot's figures are quoted.
- Audit: new entry `KAAR-47`; 47 of 47 pass, zero banned literals. Recompile: 17 pages, zero errors, no undefined references, the same single 0.72pt overfull.
- Table size fix found by a visual check: the fifteenth row made the prior-art table taller than the text block. Because full-width floats are placed in order, that one table pushed all ten tables to pages 15 to 20 (a 20-page build) and ran past the bottom margin. The table is now set in the style's 7pt size (its 9pt sizes `\small` and `\footnotesize` are identical), the tables are back beside the text that cites them, and a pixel check of all 17 rendered pages shows no ink outside the margins.

## 7. Not done in this revision

- No confidence intervals were added to the Stack Exchange and Ubuntu IRC retrieval table (review item 7).
- No beneficiary or cost bearer is named (review item 6).
- The paper says Lightfoot's figures in seconds; it does not convert its own timings to seconds per share of a corpus (review item 18).
- The abstract was not reviewed for sentences the new text would contradict.
- The pre-existing small-caps-italic font substitution warnings in the log were not chased; they are cosmetic and predate the edit.
