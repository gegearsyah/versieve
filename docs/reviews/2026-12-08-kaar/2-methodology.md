# Peer Review Report

## Manuscript Information
- **Title**: Knowledge as a Ring: Concentric Representation and Retrieval
- **Review Date**: 2026-12-08
- **Round**: 1 (unpublished draft)

## Reviewer Information

### Reviewer Role
Peer Reviewer 1 (Methodology)

### Reviewer Identity
IR evaluation methodologist: recall@k design, budget normalization, paired significance testing.

### Review Focus
Whether the retrieval, precision and generalism comparisons are budgeted, tested and supportable.

## Overall Assessment

### Recommendation
Major Revision

### Confidence Score
4

### Summary Assessment
The paper proposes a concentric ring layout and evaluates counterpart retrieval, open-pool multi-hop retrieval, lifecycle withdrawal and LoRA adaptation. The infrastructure is auditable (paired CIs in Tables 5 and 10, SHA-256 receipts, a matched cache budget), but five central comparisons are untested or under-specified: an exceeded "ground-truth ceiling", no token or index budget in Table 8, no paired test on the margins that decide arm order, a pooled false-merge figure that hides a failing slice and an ablation that cannot separate guard from pivot, and undisclosed constant provenance behind "zero dev tuning". The core structural claim survives; the wording does not. Major revision is repairable with reporting and targeted reruns.

## Strengths

### S1: Paired resampling where the comparison is paired
A 10,000-resample paired bootstrap CI is reported for all six proposers (Table 10), and per-dataset CIs in Table 5.
**Evidence Anchor**: `table: Table 10, Delta (95% CI) column, all six proposers`

### S2: Budget and order controlled in the cache experiment
The cache comparison uses a matched 8,192-character budget (Table 9), and the ring-order ablation holds clusters and unit multisets fixed (lines 408-413).
**Evidence Anchor**: `table: Table 9 caption and rows, matched 8,192-character budget`

### S3: Claims are mechanically checkable
Forty-five claims are verified against SHA-256-pinned receipts (line 516), and receipts record query counts and mean retrieved tokens.
**Evidence Anchor**: `text: §7, line 516 "verifies 45 numerical claims against their JSON receipts on disk"`

## Weaknesses

### W1: Recall@4 has no token budget
**Problem**: Table 8 reports no retrieved tokens, characters or index size. The gold receipt records 606.44 mean tokens at k=4 on SE against 73.0 on Ubuntu IRC, and automatic arms record none; seeds also differ.
**Why it matters**: k units is not a matched context budget, so 92.49% and 25.68% are not comparable difficulty.
**Suggestion**: Report tokens, characters and index bytes per arm, add a token-matched cutoff, and use one seed policy.
**Severity**: Major
**Confidence**: 4 (IR benchmark budgets)
**Evidence Anchor**: `table: Table 8 lines 386-402, no token or index column; Table 9 caption matched 8,192-character budget`

### W2: The "ground-truth ceiling" is not a bound
**Problem**: Line 367 calls 91.4% SE and 98.0% Ubuntu IRC a ceiling, but the gold rows are one fixed retriever (gold membership, fixed order, one seed). Pivot exceeds 0.914 at k=4 (0.9249); Ubuntu gold reads 0.980 at both k while pivot reads 0.2568.
**Why it matters**: A bound cannot be exceeded, and the wording hides that different retrievers are compared.
**Suggestion**: Relabel the row as a gold-membership reference retriever, not an upper bound, and report the unbounded membership check.
**Severity**: Major
**Confidence**: 5 (IR baselines)
**Evidence Anchor**: `table: Table 8 line 386 gold 0.914 against line 387 pivot 0.9249; line 395 Ubuntu gold 0.980 against line 396 pivot 0.2568`

### W3: Headline margins have no interval or paired test
**Problem**: Tables 2, 3 and 8 give point estimates only, unlike Tables 5 and 10. On Ubuntu (n=296), 0.2568 against 0.2196 is 11 queries; the largest possible paired z is about 3.3, and realistic discordance puts it near 1.5 to 2.5.
**Why it matters**: "Beating strict-latch" and "consistently trails" are ordering claims the printed evidence does not establish.
**Suggestion**: Add paired CIs over queries, report 2x2 discordance for Ubuntu, and give seed variance for the 0.607 row.
**Severity**: Major
**Confidence**: 4 (paired tests)
**Evidence Anchor**: `table: Table 2 SE* column 0.607 against 0.731 with no interval; Table 8 line 396 0.2568 against 0.2196`

### W4: The 1.88% figure measures the guard, not the pivot, and hides a failing slice
**Problem**: Strict-latch, pivot-direct and pivot-adversarial-hub all report exactly 0.01882; all apply the same inversion and swap penalty with a 0.15 veto at tau 0.75, and the two-node pivot-direct test has no pivot. Per source, Estates is 0.184211 (14 of 76 traps), PAWS-X 0.007319; the paper reports the latter and the pool.
**Why it matters**: The pool is carried by the easier PAWS-X set, Estates is over three times the 5% gate, and no ablation removes the guard.
**Suggestion**: Report per-source rates, disclose Estates, and add guard-off ablations.
**Severity**: Major
**Confidence**: 5 (verified in receipt)
**Evidence Anchor**: `table: receipt results/weft-pivot-closure-bench/receipt.json, sliceS4AdversarialTraps, strict, pivot direct and adversarial hub all 0.01882; estates_heldout 0.184211`

### W5: "Zero dev tuning" is unverifiable
**Problem**: The Table 10 caption claims zero dev tuning, but no provenance is given for rho_S1 >= 0.45 or p/(p+p_half) (line 259, no p_half value), nor for the ring walk's other constants. The script asserts zero tuning on MuSiQue dev; the manuscript does not say where constants were selected.
**Why it matters**: Undisclosed constant selection can reintroduce tuning into the generalism claim.
**Suggestion**: Add a constants table naming the selection data, and a sensitivity sweep.
**Severity**: Major
**Confidence**: 4 (script and receipt inspected)
**Evidence Anchor**: `text: Table 10 caption, line 461 "CPU-only, zero dev tuning"`

## Detailed Comments

### Methodology
Within-corpus design (same units, queries, k) is sound; budget reporting and paired inference are missing.
### Results
Large effects are robust; narrow margins are not, and the Estates trap slice is omitted.
### Reproducibility
Receipts are strong; budget, constant provenance and per-source trap rates are not in the text.

## Questions for Authors
1. What are mean retrieved tokens, characters and index bytes per arm in Table 8, and does the ranking survive a token-matched cutoff?
2. Which data selected rho_S1 = 0.45 and p_half, and what are per-source false-merge rates with the guard disabled?
3. Why are strict-latch and pivot-witnessed identical on Stack Exchange (0.924855 both), and why is the strict-latch row absent from Table 8?

## Minor Issues
- Table 8 line 396: pivot complete-pair 0.1318 is below strict-latch 0.1419 at k=4 although the sentence groups it as a win.
- Abstract line 53 states 1.88% over 1,169 traps without the Estates slice.

## Criterion-Bound Judgements
Calibration status: `NOT_CALIBRATED`

| Dimension | Source | Judgement | Evidence anchor | Rationale | Uncertainty | Bearing |
|---|---|---|---|---|---|---|
| Methodological Rigor | IR evaluation standards | PARTLY_MEETS | Tables 8, 10 | CIs in one table; headline tables lack them and budgets | unprinted receipt data may exist | Yes |
| Evidence Sufficiency | Claim-evidence fit | PARTLY_MEETS | Table 8 lines 386-396 | Ceiling wording and pooled rate overstate support | Estates slice verified | Yes |
| Argument Coherence | Internal consistency | PARTLY_MEETS | lines 367, 294 | "Ceiling exceeded" and "well below gate" conflict with numbers | none identified | Yes |
