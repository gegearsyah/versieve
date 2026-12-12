# Peer Review Report

## Manuscript Information
- **Title**: Knowledge as a Ring: Concentric Representation and Retrieval
- **Review Date**: 2026-12-08
- **Review Round**: Round 1

## Reviewer Information

### Reviewer Role
Peer Reviewer 3 (Perspective)

### Reviewer Identity
Enterprise search and data-protection practitioner deploying local retrieval under retention and erasure obligations.

### Review Focus
Whether deletion, cache and packaging claims use units a deploying organisation budgets in, and whether the paper names who operates, reads and is erased.

## Overall Assessment

### Recommendation
- [x] **Major Revision**

### Confidence Score
4

### Calibration Status
`NOT_CALIBRATED`

### Summary Assessment
The paper compiles clusters into concentric rings and evaluates retrieval, deletion lifecycle and closed-book LoRA. The valuable result for operations is the combination: byte-identical survivors, no generated prose, and millisecond withdrawal on CPU. The lifecycle table prices three rival architectures on one workload. The weaknesses are units and provenance. The 0.62 ms figure is per withdrawal event, not per unit, and the 2.3e7x speedup compares one event with a corpus retrain, inflating it about 286x. The 99.33 percent cache survival is a 64-character block simulation. The leakage column mixes probes. No cost bearer is named. The 24.52 MB file is one encoder, not the install.

## Criterion-Bound Judgements

| Dimension | Criterion source | Judgement | Evidence anchors | Rationale | Uncertainty or scope limit | Decision bearing? |
|---|---|---|---|---|---|---|
| Significance and Impact | R3 remit | PARTLY_MEETS | table: Table 2, Weft row | Erasure cost is real; adoption costs are absent | One 8 GB workstation | yes |
| Practical Feasibility | R3 remit | PARTLY_MEETS | text: line 264 "single $24,522,422$-byte ($24.52$\,MB) client artifact" | Model file is not an install | No install attempted | yes |
| Evidence Sufficiency | R3 remit | PARTLY_MEETS | table: Table 2, Warm KV Surv. column | Proxy named as a serving measurement | No SGLang run checked | yes |
| Stakeholder Consideration | R3 remit | DOES_NOT_MEET | text: lines 87-88 "inside a $<30$\,MB zero-database client engine" | No stakeholder or cost bearer named | none identified | yes |
| Originality, Rigor, Writing, Literature | not R3 remit | NOT_ASSESSED | n/a | Reviewers 1 and 2 | n/a | no |

## Strengths

### S1: Boundaries disclosed against interest
**Evidence Anchor**: text: §7 "the current local diet file holds $288{,}147$ rows" against 363,147 in the receipt.

### S2: Numbers trace to pinned receipts
The stated audit script exists and its coverage is declared.
**Evidence Anchor**: text: §7 "The audit verifies $45$ numerical claims against their JSON receipts on disk"

### S3: Rival architectures measured, not asserted
Summary-tree leaf deletion is run and shown to retain withdrawn strings.
**Evidence Anchor**: text: §5 "retains withdrawn rare identifiers and $5$-grams inside surviving parent roll-up summaries"

## Weaknesses

### W1: Deletion timings are not comparable units
**Problem**: Lines 76 and 329-331 present 0.62 ms as per-unit withdrawal against a 178.0 ms full rebuild; line 333 derives 2.3e7x over retraining (11,898.9 to 14,269.6 s). The receipt shows 0.623 ms is a mean per withdrawal event, removing 6 to 183 units, with a 2.538 ms maximum trial. A full retrain against a full rebuild is about 8.0e4x.
**Evidence Anchor**: text: line 76 "withdrawing a record executes in sub-millisecond surgical time"
**Why it matters**: Teams size capacity per record and per tail.
**Suggestion**: Report per-record and per-rebuild cost plus break-even N* (about 286), and normalise Lightfoot's 14 s per 10 percent the same way.
**Severity**: Major
**Confidence**: 5 (deployment measurement)

### W2: Cache survival is a character-block simulation
**Problem**: Lines 76, 331 and 521 report 99.33 percent RadixAttention KV-block survival. The receipt runs CPU-only, sets blockChars 64, and counts 64-character block identities in a simulated 8,192-block cache. Character blocks do not align with tokenizer boundaries, so this does not bound token-level KV reuse.
**Evidence Anchor**: table: Table 2 (tab:lifecycle), Warm KV Surv. column, Weft row 99.33% / 99.32%; caption states strictly CPU-only
**Why it matters**: Platform teams will read it as an SGLang measurement.
**Suggestion**: Run one real cache, or rename it a prefix-block proxy and report token-level survival.
**Severity**: Major
**Confidence**: 5 (serving)

### W3: The leakage column mixes probes
**Problem**: The Ghost Leak column holds string-presence rates for five families and a bpt gap for LoRA. Flat retrieval also scores 0.0 percent because deletion drops rows, so 0.0 only proves the code path removed bytes. No probe asks whether a query still surfaces the withdrawn unit.
**Evidence Anchor**: table: Table 2 (tab:lifecycle), Ghost Leak column, rows 0.0% / 0.0%, 83.3% / 100.0%, $+0.4419$\,bpt gap
**Why it matters**: 0.0 percent reads as a guarantee over retrieval behaviour.
**Suggestion**: Name the probe per row, split the bpt column, and add a query-side exposure probe.
**Severity**: Major
**Confidence**: 4 (retention engineering)

### W4: No stakeholder or cost bearer is named
**Problem**: The scope paragraph at lines 87-88 and Section 7 at 512-516 name no deploying organisation, end reader, or data subject. Curation labour (line 486) is unquantified. Retrain cost is wall-clock on one 8 GB RTX 4070 (lines 333, 513) with no monetary or operator cost and no bearer. Ring compile throughput is unreported.
**Evidence Anchor**: text: lines 87-88 "This paper contributes the measured combination of dual-substrate zero-training graph judging"
**Why it matters**: Adoption is decided by whoever pays for curation, retraining and on-call.
**Suggestion**: Add a cost and responsibility paragraph naming all three parties, with compile, storage, withdrawal, retrain and operator hours.
**Severity**: Major
**Confidence**: 4 (records-retention operations)

### W5: 24.52 MB is not the install, and no artifact is published
**Problem**: Line 264 describes one ONNX encoder, which lines 88 and 521 call a client engine. In package.json onnxruntime-node is only an optionalDependency, and the authors' scan reports 1.31.1 unpacks to 307,626,018 bytes. Line 516 publishes an audit script and receipts, not a model. The repository encoder directory holds only receipt.json.
**Evidence Anchor**: text: line 264 "running completely embedded in Node.js with zero Neo4j"
**Why it matters**: A 30 MB cap excluding a 307 MB runtime cannot be evaluated.
**Suggestion**: Report install size, cold start and RAM; publish a tagged release with the ONNX hash (c9523ecb...) and an install command.
**Severity**: Major
**Confidence**: 5 (packaging)

### W6: The storage recommendation is contradicted by Table 5
**Problem**: Line 488 motivates storing center-pivot rings from the LoRA duality, but center pivot trails flat on both backbones: 0.2206 vs 0.2254 and 0.2213 vs 0.2288. Each completed arm is a single seed without intervals, and trained arms use center documents, so the fold is never tested. Pending arms are in flight, not missing; the completed rows are the problem.
**Evidence Anchor**: table: Table 5 (tab:lora), Ring-Center vs Weft, Qwen 0.2206 vs 0.2254, LFM3 0.2213 vs 0.2288
**Why it matters**: Storage layout is a one-way decision, and the cited margin is negative on both models.
**Suggestion**: Ground storage in the retrieval evidence (0.9145 vs 0.8682), train a center-plus-fold arm, and add paired intervals.
**Severity**: Major
**Confidence**: 3 (LoRA evaluation)

## Detailed Comments

### Title & Abstract
The 0.0 percent and 99.33 percent claims carry no probe qualifier.

### Introduction
Lines 87-88 scope by prior art only; deployment needs scope by obligation and cost.

### Results
Table 2 needs a probe column; Table 5 needs intervals. I did not audit the LOCO or canary design.

### Conclusion
It restates 2.3e7x without Section 7's caveats.

## Questions for Authors
1. What are the timings per withdrawn record and per rebuild, and when does a rebuild become cheaper?
2. Which serving stack produced 99.33 percent, and what is token-level survival if the character block is a proxy?
3. What is total install footprint including the runtime, and where is the artifact published?
4. Who curates, operates and pays, and what does the data subject receive?

## Minor Issues
- Table 2 puts a rate and a bpt gap in one column.
- "Sub-millisecond" holds for the mean, not the 2.538 ms trial.

## Cross-Disciplinary Reading Recommendations
- NIST SP 800-88 Rev. 1, for sanitization verification vocabulary retention officers already use.

~~~yaml suggested-references
- title: "NIST Special Publication 800-88 Revision 1: Guidelines for Media Sanitization"
  authors: ["Kissel, R.", "Regenscheid, A.", "Scholl, M.", "Stine, K."]
  year: "2014"
  doi: null
  arxiv_id: null
~~~
