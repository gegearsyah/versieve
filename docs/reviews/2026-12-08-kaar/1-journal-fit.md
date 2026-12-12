# Peer Review Report

**Title**: Knowledge as a Ring: Concentric Representation and Retrieval
**Date**: 2026-12-08 | **Round**: 1

## Reviewer Information

**Role**: Journal-Fit Reviewer
**Identity**: Senior editor and retrieval-systems scholar, editorial experience at top IR and systems-for-ML venues.
**Focus**: Whether the paper offers one evaluable claim set, whether its headline evidence is a task outcome or a retrieval proxy, and whether the verification sentence matches audit coverage.

## Overall Assessment

**Recommendation**: Major Revision
**Confidence**: 4
**Calibration Status**: `NOT_CALIBRATED`

### Summary Assessment
The paper stores corpus units as concentric ring documents around a high-centrality pivot, proposes candidates with a frozen encoder, and judges links with a zero-training entity and anchor graph. It reports counterpart recall over semantic chunking and BM25, sub-millisecond withdrawal with warm KV-cache survival, and LoRA arms that prefer one ring ordering. The systems work is real and the receipt discipline is unusual for a single-author draft. As a claim set the paper is not yet evaluable: the abstract stacks recall, latency, cache survival and LoRA scores without a primary claim, every retrieval number is a proxy, and the verification sentence covers far less than it asserts. The core idea survives; I would support a revision that states one falsifiable claim, adds one task-level result, and scopes the audit honestly.

---

## Criterion-Bound Judgements

| Dimension | Criterion source | Judgement | Evidence anchor | Rationale | Uncertainty | Decision bearing |
|---|---|---|---|---|---|---|
| Originality | this review's fit configuration | MEETS | `table: Table 1, lines 105-119` | new combination | none | no |
| Evidence Sufficiency | same | PARTLY_MEETS | `table: Table 10, line 470` | proxy only | none | yes, W2 |
| Argument Coherence | same | DOES_NOT_MEET | `text: Abstract, line 53 "0.62 ms surgical withdrawal"` | no primary claim | none | yes, W1 |
| Literature Integration | same | PARTLY_MEETS | `table: Table 1, line 111` | nearest work uncited numerically | none | yes, W3 |

---

## Strengths

### S1: Receipt discipline is machine-checkable
Forty-eight source files carry SHA-256 pins in a committed audit artifact that also sweeps style.
**Evidence Anchor**: `text: Section 6, line 516 "records SHA-256 pins on every source receipt and the manuscript itself"`

### S2: Negative results are reported against the authors' own models
The leave-one-corpus-out sweep shows the authors' linkers losing to their own frozen encoder.
**Evidence Anchor**: `table: Table 3, lines 192-203`

---

## Weaknesses

### W1: The abstract carries no single claim
**Problem**: Line 53 interleaves recall, 0.62 ms withdrawal, 99.33% KV survival, +0.4419 bpt LoRA retention and p values with no primary claim.
**Evidence Anchor**: `text: Abstract, line 53 "99.33% post-withdrawal warm RadixAttention KV-block survival"`
**Why it matters**: No reviewer can tell which failed result would sink the paper.
**Suggestion**: State one falsifiable claim; demote the rest.
**Severity**: Major
**Confidence**: 5, retrieval framing

### W2: No task outcome appears anywhere
**Problem**: MuSiQue is scored only as all_hops@10 (Table 10, lines 468-483); no answer accuracy or F1 with any reader appears for any corpus.
**Evidence Anchor**: `table: Table 10, lines 468-483, all_hops@10 columns only`
**Why it matters**: Recall of a gold unit is a proxy; an IR reader needs one end-to-end number.
**Suggestion**: Report answer F1 with one frozen reader on the open pool.
**Severity**: Critical
**Confidence**: 5, IR evaluation

### W3: The verification sentence exceeds the audit
**Problem**: Line 53 says every number is verified; section 6 reports 45 claims. I count about 59 numerals in the abstract and about 480 numeric cells in Tables 2 to 11, while `tokensVerified` sums to 256.
**Evidence Anchor**: `text: Section 6, line 516 "The audit verifies 45 numerical claims against their JSON receipts on disk"`
**Why it matters**: The signature trust claim fails a cell count.
**Suggestion**: Write "every headline number" and publish a coverage map.
**Severity**: Major
**Confidence**: 4, counted by hand

### W4: The literary probes dilute the contribution
**Problem**: Section 5.4 (lines 360-361) reports a macro null, then a verse 2:255 result at p=0.029 that the text itself calls uncorrected across nine tests.
**Evidence Anchor**: `text: Section 5.4, line 361 "At the nine-clause micro-scale of verse 2:255"`
**Why it matters**: At an IR venue it reads as a second paper.
**Suggestion**: Keep one provenance sentence; move the probes to an appendix.
**Severity**: Major
**Confidence**: 5, venue scoping

### W5: Limitations are thin and one mismatch stays open
**Problem**: Section 6 is one paragraph (lines 512-513); item (3) admits 363,147 receipt rows against 288,147 on disk, and nothing covers seeds, power or the missing task metric.
**Evidence Anchor**: `text: Section 6, line 513, item (3) "Four concrete boundaries remain"`
**Why it matters**: A receipt that disagrees with the data file defeats the paper's own audit currency.
**Suggestion**: Tie affected claims to that receipt; resolve or repin it.
**Severity**: Major
**Confidence**: 4, read the admission and audit

### W6: The Ubuntu IRC headline is within sampling noise
**Problem**: Table 9 line 396 reports 0.2568 on 296 queries against 0.2196 with no interval; a binomial interval at n=296 is about plus or minus 0.05 and contains the strict-latch value.
**Evidence Anchor**: `table: Table 9, line 396, 0.2568 on 296 queries against 0.2196`
**Why it matters**: That gap is about eleven queries.
**Suggestion**: Report paired bootstrap intervals as Table 10 does.
**Severity**: Major
**Confidence**: 4, standard approximation

---

## Detailed Comments

**Journal Fit**: The paper is typeset for MLSys but its evidence is retrieval-centric. At an IR venue the missing task metric (W2) is decisive; at a systems venue the missing build throughput, RAM and query latency are the gap. Name the venue before revision.

## Questions for Authors
1. What is the single primary claim, and which experiment would falsify it?
2. Can you report answer F1 with one frozen reader for BM25 and for the ring walk?
3. Lightfoot is cited as exact-deletion graph RAG (line 111) but never compared. In shared units, what does the ring add over rebuild-equivalence deletion?

## Minor Issues
- Table 9 labels the ring row "gold ceiling" at 0.914, then reports 0.9249 above it (lines 386-387); relabel it as a budgeted reference retriever.
