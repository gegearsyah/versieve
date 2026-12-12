# Peer Review Report

## Manuscript Information
- **Title**: Knowledge as a Ring: Concentric Representation and Retrieval
- **Review Date**: 2026-12-08
- **Review Round**: 1

## Reviewer Information

### Reviewer Role
Peer Reviewer 2 (Domain)

### Reviewer Identity
Graph and hierarchical retrieval; deletion evaluation in retrieval indexes.

### Review Focus
Accuracy of the statements about prior work, coverage of the nearest graph RAG and deletion systems, and whether the literary probe supports the reading given to it.

## Overall Assessment

### Recommendation
- [x] **Major Revision**

### Confidence Score
4

### Calibration Status
`NOT_CALIBRATED`

### Summary Assessment
The paper proposes a lossless concentric ring layout and evaluates it on retrieval, zero-training graph judging, deletion lifecycle, and LoRA conditioning. The evidence is well instrumented: receipts, overlap stratification, a corrected baseline, and candid nulls. The weaknesses are in the statements around it: the related-work table and introduction understate prior deletion work, five nearest works are uncited, "consistently trails" exceeds the paper's own SWE-bench result, and the literary probe rests on a definitional baseline and an uncorrected p. All are repairable by narrowing claims and adding citations; no measurement needs a re-run.

## Strengths

### S1: Overlap-stratified retrieval evaluation
Per-quarter columns for every scorer stop high-overlap cases masking the hard quarter.
**Evidence Anchor**: `table`: Table 5 (tab:graphjudge), columns "Low Q1" and "High H2"

### S2: Corrected sparse baseline
Its legacy sparse baseline was found to be sublinear TF-IDF and re-run as true Okapi BM25.
**Evidence Anchor**: `text`: §6 "its sparse baseline computed sublinear TF-IDF cosine rather than Okapi BM25"

## Weaknesses

### W1: Deletion presented as unaddressed
**Problem**: §1 lists no system that already removes records deterministically; the scan records HippoRAG deleting by `source_id`, Cognee exposing `forget`, Zep invalidating facts, and Lightfoot (Table 1) deleting exactly without a model.
**Evidence Anchor**: `text`: §1 "Both generated summaries and parametric memory break deterministic record withdrawal"
**Why it matters**: It reads as a strawman to reviewers who know this field.
**Suggestion**: Narrow the gap to unmeasured leakage from LLM-written summaries.
**Severity**: Major
**Confidence**: 5 (deletion evaluation)

### W2: "Consistently trails" contradicts the paper's own result
**Problem**: The abstract generalises to unseen corpus families, but line 178 reports 0.8522 on twelve unseen SWE-bench repositories against 0.758 for frozen MiniLM after issue-to-patch pairs enter training.
**Evidence Anchor**: `text`: §1 abstract "supervised pairwise fine-tuning consistently trails its own frozen encoder on unseen corpus families"
**Why it matters**: The paper's own result falsifies the general form.
**Suggestion**: Qualify by relation type and pair budget (about 159K pairs), citing SWE-bench as the delimiting case.
**Severity**: Major
**Confidence**: 5 (contrastive retrieval training)

### W3: RAPTOR row misattributes a reimplementation measurement
**Problem**: Table 1 differs rings by "Stores verbatim source units only", but RAPTOR also keeps originals as leaves; the difference is zero generated nodes. The ghost leakage and "248K-token cascade rebuilds" come from the authors' leaf-delete reconstruction (line 332: "an estimated $248{,}377$ LLM tokens").
**Evidence Anchor**: `table`: Table 1 (tab:prior-art), row "Hierarchical summary trees: RAPTOR"
**Why it matters**: A property of the authors' policy is presented as RAPTOR's, and an estimate sits beside measured values.
**Suggestion**: Label it a RAPTOR-style reconstruction and mark the estimate.
**Severity**: Major
**Confidence**: 5 (hierarchical summary retrieval)

### W4: HippoRAG 2 row is too thin for the central claim
**Problem**: The row differs only by "zero LLM indexing calls", yet the judge is a bipartite entity graph read by three-step personalized PageRank (line 253), HippoRAG 2's own mechanism, and no head-to-head is attempted.
**Evidence Anchor**: `table`: Table 1 (tab:prior-art), row "Community and open-IE GraphRAG"
**Why it matters**: The nearest system to "embeddings propose, graphs judge" is never placed on the same axis.
**Suggestion**: Give HippoRAG 2's published operating point, or state that the difference is extraction cost, not quality.
**Severity**: Major
**Confidence**: 4 (did not re-run HippoRAG 2)

### W5: The literary probe's baseline is definitional and its p uncorrected
**Problem**: Long-range pairs are defined as spanning beyond 16 verses, so a fixed 16-verse window severs 100% by construction. The fold retains 5 of 380, a near-null framed as an advantage, and p=0.029 uncorrected over nine tests is about 0.26 adjusted, yet line 79 calls it a "clause-scale signal". Provenance is unstated, so it reads as circular.
**Evidence Anchor**: `text`: §5 "concentric folding retains $5$ ($98.7\%$ severed)"
**Why it matters**: The introduction promotes a probe to a claim.
**Suggestion**: State the provenance, use a matched-budget baseline that can succeed, report retention as a null with an interval, and drop "signal" or report a Holm-adjusted p.
**Severity**: Major
**Confidence**: 4 (did not re-derive the test)

## Detailed Comments

### Literature Review
- **Reference date**: `unknown`; no version date is stated, so coverage date is 2026-12-08. The citation of arXiv 2611.11010 implies a version after November 2026.
- **Coverage**: deletion has one table row (Lightfoot) and no prose. Absent per the authors' scan: 2606.18497, 2410.15267, 2405.20446, 2512.06200, 2602.15553 and four large-scale contrastive reports. Checked .bib, Table 1, §2.
- **Integration**: fourteen one-line rows, no synthesis.
- **Gap**: sound on chunking and caching, overstated on deletion.
- **Framework**: the motif is applied operationally, not decoratively, but the design is equally graph clustering plus serialization; accuracy and logic failures are W2 to W5.

#### Missing Key References
- The five works above, all recorded as fetched in the claim-check file and all possibly postdating the manuscript.

#### Later Work the Authors May Want to Note
- None.

~~~yaml suggested-references
- title: "Ghost Vectors"
  authors: []
  year: "2026"
  doi: null
  arxiv_id: "2606.18497"
- title: "When Machine Unlearning Meets RAG"
  authors: []
  year: "2024"
  doi: null
  arxiv_id: "2410.15267"
- title: "Is My Data in Your Retrieval Database?"
  authors: []
  year: "2024"
  doi: null
  arxiv_id: "2405.20446"
- title: "How Should We Evaluate Data Deletion in Graph-Based ANN Indexes?"
  authors: []
  year: "2025"
  doi: null
  arxiv_id: "2512.06200"
- title: "RUVA"
  authors: []
  year: "2026"
  doi: null
  arxiv_id: "2602.15553"
~~~

## Questions for Authors
1. What is the fold's retention under a 16-verse budget that is not a fixed grid, and what does 5 of 380 look like against it?
2. Is the differentiator from HippoRAG 2 extraction cost or retrieval quality?

## Minor Issues
### Citation Format
- Table 1 cites no source for "semantic passage splitting".

## Criterion-Bound Judgements

Calibration status: `NOT_CALIBRATED`

| Dimension | Criterion source | Judgement | Evidence anchor(s) | Rationale | Uncertainty or scope limit | Decision bearing? |
|---|---|---|---|---|---|---|
| Originality | rubric | MEETS | Table 1 | New combination | none | No |
| Methodological Rigor | rubric | NOT_ASSESSED | none | Reviewer 1 | out of scope | No |
| Evidence Sufficiency | rubric | PARTLY_MEETS | Table 6, Table 3 | Weaker comparisons | W3, W5 | Yes |
| Argument Coherence | rubric | PARTLY_MEETS | §1 abstract | Exceeds results | W2 | Yes |
| Writing Quality | rubric | MEETS | §1, §6 | Clear | none | No |
| Literature Integration | rubric | DOES_NOT_MEET | §2, .bib | Literature absent | W1, W4 | Yes |
| Significance & Impact | rubric | MEETS | Table 4 | Usable measurement | none | No |

Major Revision follows from claim-scoping and citation repairs, not failed measurements.
