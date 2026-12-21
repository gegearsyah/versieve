# Weft research reading order and swarm handoff (2026-12-01)

One map, not one document. Each note answers one founder question with one
verdict and its own receipts, so agents improve them one at a time and
readers cite them one at a time. If a single narrative is ever wanted (for
example the paper), that is a synthesis pass run once at the end from the
stable notes, not a merge of the storage format.

## The documents, in reading order

| # | Document | Answers | Depends on |
|---|---|---|---|
| 0 | Issue #82 body (the v2 linker research handoff) | The full v1 instrument, the measured facts, the binding rules | nothing |
| 1 | `2026-11-30-linker-hierarchy-lane-verdict.md` | Why both linkage rules failed the purity gate (the saturation receipts) | #82 |
| 2 | `2026-11-30-weft-v2-linker-research-handoff.md` | The local file copy of the #82 brief | #82 |
| 3 | `2026-11-30-weft-roll-glue-research-note.md` | The roll-glue idea: connective text between linked units, judged on content not headers; the literature gap; the three-arm experiment design | 1 |
| 4 | `2026-12-01-weft-v2-zero-training-generalism.md` | Question 1: can v2 link new data with zero per-customer training | 1, 2 |
| 5 | `2026-12-01-weft-v2-theme-coverage-recipe-or-size.md` | Question 2: theme coverage, 22M parameters or training recipe | 1, 2 |
| 6 | `2026-12-01-weft-v2-corpus-prep-handoff.md` (issue #84) | The execution brief: prepare the v2 real-thread training diet in parallel with #83 | 3, 4, 5 |

Notes 4 and 5 are also posted in full on issue #82 (comments of 2026-12-01)
so they are readable with no repo checkout. The prior tree-lane verdicts
(`2026-11-30-parentlabel-text-ablation-verdict.md`,
`2026-11-30-string-space-tree-bug.md`) are background, not the reading path.

## How the questions connect

The hierarchy verdict (1) is the common root: the score space saturates
inside themes. The roll-glue note (3) is the training-side response
(make the corpus teach the relations regardless). Note (4) is the
product-side response (make the linker generalist so nobody trains).
Note (5) is the diagnosis (the saturation is a recipe problem, diet
before capacity, and its fixes are the same pair-diversity fixes that
power note 4). Notes 4 and 5 converge on one concrete first experiment
that costs nothing: cross-domain gate 2 of the existing instruments
(SE linker on the estates, W5-v5 on SE, both hash-verified), plus the
#82 question-1 diagnostics (logit histograms).

## Swarm handoff brief

One agent per document, in parallel. Each agent gets: the target note,
note #82's body as context, and these binding rules.

- Receipts are ground truth. A claim that contradicts a committed receipt
  is an error in the note, not in the receipt. Hash model.pt against the
  receipt before any run.
- Founder rulings are not to be re-litigated (product definition, gate 2
  as the binding generalist gate, per-domain training demoted to fallback,
  erasure is a quiet property never the headline).
- Every citation must be verified against its source before it stays.
  Unverifiable gray zone is a deletion, not a hedge.
- The register is honest-verdict prose: the headline up front, measured
  numbers with their receipt paths, no em dashes anywhere.
- Improvement tasks per note: (a) tighten prose without losing any receipt
  path; (b) re-verify every citation; (c) flag any claim that lacks a
  receipt or a citation for founder decision rather than deleting
  substance; (d) propose at most three concrete next experiments ranked by
  cost, keeping the zero-budget local GPU rule.

## AI disclosure

Map compiled by an AI-assisted research session on 2026-12-01; all three
referenced research notes were written in the same session with arXiv-
verified sources and no paid API usage.
