# Spec: ring reviewer-proofing round

Date: 2026-12-13. Follows the second external review of `paper/versieve-knowledge-as-a-ring.tex` and the interval receipt of commit `7f7223a`. Carries issue #102 (threshold sensitivity sweep) into one round. Related: #101 (readiness wave, closed).

## Problem Statement

After the readiness wave the paper states its results with intervals, and four gaps remain that a peer reviewer can raise from the paper itself:

- The automatic Stack Exchange result passes the gold-thread reference row (92.49% against 91.4%) and the paper gives no measured reason.
- The Ubuntu IRC compile is given reply-chain pairs that no baseline sees, so the IRC result does not show what the layout adds beyond thread structure.
- The only re-ranker tested is a six-layer model, and no iterative retrieval method is run on the MuSiQue open pool.
- The ring compiler's constants are not shown to be insensitive, and the selection of the Stack Exchange latch value is not recorded.

## Solution

Run five measurements, each producing a new receipt, and bring what they show into the paper.

1. **Gold-thread reference analysis.** Classify, per Stack Exchange query, why the automatic ring hits when the gold-thread index does not.
2. **Thread-aware baseline on Ubuntu IRC.** Flat cosine, then expansion along the reply chain of the top hit, at the same budgets as the ring.
3. **Larger re-ranker.** A zero-shot re-ranker of several hundred million parameters as a flat arm on Stack Exchange and Ubuntu IRC counterpart retrieval and on the MuSiQue open pool, flat and under the walk.
4. **Iterative retrieval baseline.** An interleaved retrieval loop with one search query written per step by a language model through the Mistral API, on the MuSiQue open pool.
5. **Threshold sensitivity sweep.** Per issue #102, each compiler constant varied on its own around its default on Stack Exchange and Ubuntu IRC, with the origin of every default recorded where it can be found.

## User Stories

1. As a paper author, I want the gold-thread row either explained by per-query data or removed, so that no reader finds a reference that the method exceeds.
2. As a reviewer, I want to see how often the automatic ring wins because the answer sits outside the gold thread, so that I can judge whether the comparison is like for like.
3. As a reviewer, I want a baseline on Ubuntu IRC that sees the same reply chains as the ring, so that the ring's gain over thread structure alone is isolated.
4. As a paper author, I want intervals on the ring against that baseline, so that the claim states what is established.
5. As a reviewer, I want a re-ranker of the size used in current systems, so that the baseline is not a strawman.
6. As a reviewer, I want that re-ranker also placed under the walk, so that the walk's lift is measured on a strong proposer.
7. As a reviewer, I want an iterative retrieval baseline on the open pool, so that the walk is compared with the common multi-hop practice.
8. As a paper author, I want the language model calls of that baseline recorded (calls, tokens), so that its cost is stated.
9. As a reviewer, I want the headline numbers shown stable or sensitive to each compiler constant, so that I can judge how fitted they are.
10. As a paper author, I want the origin of each constant written down, so that the paper does not claim an unrecorded selection.
11. As a founder, I want no constant chosen by this round's own best score on an evaluated corpus, so that the evaluation stays honest.
12. As a founder, I want every new number to pass the claim audit, so that the paper stays traceable.
13. As a founder, I want existing receipts untouched, so that earlier results remain reproducible.
14. As a founder, I want the workstation limited to two heavy jobs, so that my other research is not killed.

## Implementation Decisions

- Each measurement writes to a new folder under `results/`. No existing receipt, report or figure data file is modified.
- Existing bench drivers gain options (a model name, a device, constant values, a baseline arm) with their defaults unchanged.
- The re-ranker model is downloaded once to the model folder on `D:` at a pinned revision; its weight file hash is recorded in the receipt.
- The iterative baseline reads its API key the way the existing judge scripts do and never prints or stores it. The receipt records calls and tokens.
- No setting in this round is chosen by its score on Stack Exchange, Ubuntu IRC or MuSiQue. Prompts, grids and step counts are fixed before the run.
- The claim audit gains one entry per result that enters the paper.

## Testing Decisions

- A good test checks external behaviour: a receipt's numbers, and that an unchanged default reproduces the earlier receipt.
- The sweep's default setting must reproduce the headline receipts to all printed digits.
- The thread-aware baseline returns exactly the budgeted number of units per query.
- Prior art: the layout bench's reproduction check in `results/weft-pivot-closure-layout-bench-ci/`.

## Decision rules, fixed before the results

1. **Gold-thread reference.** The paper gains a sentence only for a cause measured from per-query data. If no cause is measured, the row leaves the table.
2. **Thread-aware baseline.** If the ring's interval over the best thread-aware baseline on Ubuntu IRC contains zero, the paper attributes the IRC counterpart result to thread structure and withdraws the layout claim for IRC. If the interval lies above zero, the baseline is reported and the claim stays, with its size stated.
3. **Re-ranker and iterative baselines.** Both are reported whatever they score. The ring or the walk is said to beat a baseline only when the paired interval excludes zero.
4. **Thresholds.** No new defaults are adopted. If any constant in the paper was selected on the units or queries it is evaluated on, that is raised to the founder before the paper changes.
5. Every number that enters the paper is backed by a receipt and registered in the claim audit.

## Out of Scope

- Retraining any linker.
- New corpora.
- Choosing the venue or converting the template.
- The two references still to be supplied by the founder.

## Further Notes

- The workstation may run at most two heavy jobs at once; the re-ranker is the GPU job of this round.
- If the workstation is needed elsewhere, the GPU measurement can move to Kaggle per `docs/2026-12-12-kaggle-bench-runbook.md`.
