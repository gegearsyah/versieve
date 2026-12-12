# Weft v2 corpus preparation handoff: real-thread training diet (2026-12-01)

Self-contained brief for a development agent (or swarm) preparing the Weft
v2 training corpora while the #83 downstream benchmark runs. No prior session
context is needed. Everything here is CPU and disk only: **the GPU is in use
by the running benchmark and must not be touched** (no training runs, no
linker scoring, nothing that loads a model onto the GPU). The deliverables
are compiled, receipt-bearing corpora on disk, ready for a v2 training run
that is NOT scheduled by this handoff (the founder sequences that after the
#83 arms are read).

## Goal

Prepare a real-thread training diet for the v2 linker, following the
train-once-generalist route (issue #82, 2026-12-01 generalism note):
corpora of real text with genuine thread ground truth, diverse enough that
same-thread is learnable as a theme-independent relation. The synthetic
estates are NOT touched, NOT rewritten, NOT retrained: they stay as they
are for the erasure-proof lane and the historical receipts.

## Corpus set, in priority order

1. **Enron (new, primary work item).** Real enterprise email, freely
   downloadable (the original CMU/Wikipedia distribution; find the canonical
   maildir archive and record the exact source URL, retrieval date and
   license terms in the receipt; verify the license permits research use
   before compiling). This is the enterprise-flavored real corpus the
   synthetic estates never were.
2. **Stack Exchange (in hand).** The compiled SE corpus already exists
   (`results/weft-se-assembly-sqa/` inputs; corpus receipt on disk). The v2
   diet change is compiling pairs ACROSS all 146 themes rather than
   per-theme. Check whether the existing compiler supports this with a
   flag before writing anything new; prefer a config change over a new
   script.
3. **Municipal minutes (optional, only if 1 and 2 finish).** CitiLink
   (arXiv:2602.16607, verified to exist) or LocalView (US local government
   meeting minutes; UNVERIFIED, verify existence and license before any
   download). If neither licenses cleanly, skip; two real corpora already
   serve the route.

## Thread ground truth rules

- Enron threads come from the reply structure (In-Reply-To / References
  headers). A subject-line guess is never thread ground truth; if
  subject-based threading is used as a fallback it must be flagged in the
  receipt as heuristic, and the heuristic threads must be separable from
  header-verified threads.
- A unit is one email body (normalized the way the SE corpus normalizes
   its units: whitespace collapsed, single-line text, no headers beyond
   the structured fields the receipt records).
- Splits: train and eval THREADS must be disjoint (mirror the SE
  `splits.json` contract); an eval thread's units never reach the train
  side. Fail closed on overlap.
- No PII handling beyond what the license permits: these corpora are for
  linker training pairs, not the erasure lane, so do not strip or invent
  identity fields; just record what the source contains. The erasure lane
  stays on the synthetic estates where identities are planted deliberately.

## Conventions to copy (do not invent new ones)

- Pair compilation and fail-closed typed errors: follow
  `scripts/build-weft-se-pairs.py` and `scripts/build-weft-se-assembly.py`
  conventions (typed error classes, exit code 2, no receipt on failure).
- Receipts carry counts, hashes, splits, args, and license/source metadata;
  **never unit text** (CC BY-SA material must never be committed; Enron
  email text likewise stays out of git).
- Output layout: one directory per corpus, `units.json`, `threads.json`,
  `splits.json`, `receipt.json`, plus the compiled pair table in the same
  format the existing instrument consumes (npz with unitKeys/a/b/linkScore
  columns is the score-table format; the compiled training pair format is
  whatever `build-weft-se-pairs.py` emits; match it).
- Determinism: same inputs and seed must reproduce byte-identical outputs;
  the receipt records the seed.

## New binding gate: the 30MB deployment ruling

The founder's first-ever ruling: the shipped linker must stay under 30MB
after quantization, because it must run in-browser / WebAssembly on a
laptop. Expanding the dataset does not change model size (parameters are
fixed by architecture, not data), but the ruling must become mechanical:

- Add `quantizedModelBytes` (<= 30_000_000) to the linker release receipt
  template, alongside modelSha256, and add a fail-closed check to the
  evaluation script so a candidate that violates it cannot produce a
  passing receipt.
- The 22M-parameter MiniLM-L6 base at int8 is about 23MB and fits; the
  head is negligible. Do not change the encoder in this handoff.

## Task list

1. Download the Enron maildir archive; record source, date, license.
2. `scripts/build-weft-enron-threads.py`: parse maildir, build units,
   header-verified threads, disjoint splits, compiled pair table, receipt.
   Reuse helpers and error types from the existing scripts.
3. Dry-run on a sample (a few thousand emails), verify the receipt loads
   and counts are sane, THEN run the full compile (CPU-hours; start it in
   the background early).
4. SE cross-theme compile: check the existing compiler for a cross-theme
   mode; only write new code if it truly lacks one.
5. Add the 30MB size gate (receipt template + fail-closed check).
6. Optional: municipal minutes, same pattern, only after 1 to 5.
7. Final report: per-corpus receipts, unit/thread counts, split sizes,
   disk footprint, and anything that failed or was skipped with reasons.

## What NOT to do

- Do not touch anything under `results/` belonging to the running #83
  benchmark; do not run any GPU workload; do not start a v2 training run.
- Do not rewrite or regenerate the synthetic estates.
- Do not modify the frozen gate instruments or the four-clause win rule.
- Do not commit unit text of any corpus; receipts and code only.

## Acceptance checks the agent must run

- Every receipt parses and its hashes match the files it names.
- Train/eval thread overlap is empty (typed check, not an eyeball).
- The compiled pair table loads in the existing instrument's loader
  (`load_pairs_npz` equivalent) without errors.
- Byte-identical rerun on a sample with the same seed.
- A grep over the new scripts for accidental unit-text logging.

Compiled by an AI-assisted orchestration session on 2026-12-01; sources
CitiLink (arXiv:2602.16607) verified this run, LocalView unverified.
