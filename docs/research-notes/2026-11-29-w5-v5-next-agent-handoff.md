# W5-v5 next-agent handoff: finish the lane, then the benchmark gate — 2026-11-29

Written mid-lane on 2026-11-29 while the quantized export (gates 3 and 4)
was still running. This is the operating manual: what is done, what remains
with exact commands, the full v5 pipeline for reproduction, and the next
lanes in order. The binding handoff for the original overnight mission is
`2026-11-29-w5-v5-end-to-end-handoff.md`; this note extends it with the
post-training state.

## 1. State at write time

- Branch `weft-corpus-v5`, latest data commit 8a38c8e plus uncommitted local
  work (gate evaluation receipt, stage-close note draft, this note, the
  export outputs).
- Trained model: `models/weft-specialist/` (Kaggle kernel
  `w5-v5-fullscale-specialist-train` version 3, 2x T4, ~6.7 h, ledger entry 7
  in `results/weft-specialist-training.json`, frozen base, 20 epochs, seed
  20261130). The model weights are gitignored; the manifest and digests are
  the committed record.
- Gates 1, 2, 5, 6 measured and passing (see section 4). Gates 3 and 4 were
  being computed by the export when this note was written.

## 2. What remains, in order

1. Finish the export run (gates 3 and 4 plus the int4 artifact):
   `python scripts/export-weft-quantized.py --device cuda --model-dir models/weft-specialist --train-jsonl results/weft-training-pairs-fullscale-live-v5/train.jsonl --eval-jsonl results/weft-training-pairs-fullscale-live-v5/eval.jsonl --ood-jsonl results/weft-training-pairs-fullscale-live-v5/heldout-eval.jsonl --seed 20261130 --artifact-dir models/weft-specialist-quantized-v5 --out results/weft-export-latency-v5.json`
   The conformal abstention numbers answer gate 3 (accepted-pairs F1 at
   coverage, Learn-Then-Test, fail closed); the tripwire flag rate on the
   university-campus held-out answers gate 4, honestly: the W4-v4 export
   measured that the base-embedding tripwire does not see style or shape
   shift (6.7 percent flagged on unseen voice), so expect the same verdict
   class and report it as measured, never smoothed.
2. Fill section 7b of `2026-11-29-w5-v5-stage-close.md` with the export
   numbers (conformal thresholds, coverage, accepted-pairs F1, OOD flag
   rate, quantized artifact size and digests).
3. Build the release candidate under `release/` following the v1 manifest
   pattern (read the existing release dir before writing): model manifest
   and digests, the gate evaluation receipt, the export artifact manifest,
   the six erasure receipts, the merge receipt, and the stage-close note.
   The int4 artifact from the export is part of the release candidate.
4. Commit everything (LF endings; results data files under 100MB, gz or
   exclude anything bigger; never `git stash`, WIP commits only), push,
   open the PR to main with the standard attribution footer, and leave a
   short comment on issue #59 with the gate table.
5. If the export was interrupted: it is a single resumable-at-zero command,
   no state to repair; just rerun it.

## 3. The full v5 pipeline, for reproduction (all offline after the data exists)

1. Coverage corpora per profile: `node scripts/generate-weft-live-corpus-v5.mjs --profile <id>` (api teacher, mistral-medium; ~3,314 calls total for the three training profiles).
2. Estate extension per profile: `node scripts/generate-weft-estate-extension-v5.mjs --profile <id> --limit 60` (212 calls each; six classes; people-free and chatter purity mechanically enforced; receipts per profile).
3. Erasure proofs: `node scripts/prove-weft-private-unit-erasure.mjs --corpus results/weft-private-unit-corpus-v5-<id>.tmp.json --unit <unitId> --receipt <out>` (offline, six receipts done).
4. Held-out profile: corpus `--profile university-campus --pairs-target 9600`, compile with the v5 flags, strata `--limit 100`.
5. Compile per profile: `node scripts/build-weft-training-pairs.mjs --mode live --corpus <corpus> --org-profile <id> --include-disjoint-negatives --exclude-within-chunk --include-masked-structural --dilute-masked-markers --target-pairs 50000 --eval-size 2000 --out results/weft-training-pairs-fullscale-live-v5-<id>`.
6. Merge: `node scripts/merge-weft-v5-pairs.mjs --heldout university-campus` (145,883 train / 6,593 eval / 2,200 heldout; 12 pair types; heldout never trains).
7. Train: Kaggle 2x T4 kernel cloning the branch (train.jsonl ships gzipped, 74MB, because the plain file is 251MB; `.gitattributes` carries `*.gz binary`), frozen base `--lr-base 0 --epochs 20 --seed 20261130`. The v4 kernel recipe is the reference; one known typo to avoid: `torch.cuda.device_count()`, not `get_device_count()`.
8. Quantize and export (the step this lane added to the standard flow): the command in section 2. It produces the int4 artifact, the conformal abstention certificate, and the OOD tripwire, all recorded in the export receipt.
9. Gate evaluation: `python scripts/evaluate-weft-v5-gates.py --model-dir models/weft-specialist --eval-jsonl .../eval.jsonl --heldout-jsonl .../heldout-eval.jsonl --out results/weft-v5-gate-evaluation.json`. Specialty classes are single-label by construction; their gate metric is bucket-level (positives of one type against negatives of its paired type) plus the false-link rate at the gate 1 threshold.

Total data spend: 1,009 calls, 1,083,558 tokens (smoke 9, extension 636, heldout corpus 164, heldout strata 200), roughly $9 to $11.

## 4. The measured v5 floor (what any next run must beat or explain)

- Gate 1 within-coverage: 0.9564 (bar 0.90).
- Gate 2 held-out shape raw: 0.8160 (bar 0.75; stretch 0.90 not reached).
- Gate 5 strata bucket: link head 0.9145 vs BM25 0.8101; compliance bucket: 0.9167 vs 0.3929 (BM25 keeps partial competence on strata; collapses on compliance).
- Gate 6 non-knowledge: false-link rate 0.0 at the operating threshold, mean scores 0.1053 / 0.2233.
- Private units separate 0.7546 vs 0.5841; weakest separation, never benchmarked as theme-linking skill.

## 5. Next lanes, in the founder-set order

1. Local-modal workflow benchmark, then the dataset comparison: graph-aware
   versus stitched pair compilation, same corpus, same recipe, same gate
   suite, one kernel run, zero API spend. This is the gate for issue #75.
2. The theme-hierarchy lane (#75), only if the graph-aware dataset wins.
   Read `2026-11-29-theme-hierarchy-idea-capture.md` first: the W6
   one-theme-node collapse is the recorded warning; level-stops and
   per-level layers are required.

## 6. Operational rulings that bind (from the overnight handoff, still in force)

- Style: never write "first", "eliminates", "mathematically grounded",
  "identity-blind"; no em-dashes in bodies; LF endings; teacher-claimed
  versus mechanically verified must be labeled everywhere.
- Spend: Mistral api is standing-authorized; any NEW spend path needs an
  Opus pre-spend audit note (PASS / PASS-WITH-NOTES / FAIL) before spend.
- Routing: Haiku mechanical and read-only, Sonnet implementation, Opus
  audits and adversarial verification.
- Git: work in the worktree only; never bare `git stash`; commits end with
  the Co-Authored-By line; PRs end with the Generated-with line; leave
  fixture drift unstaged.
- Environment quirks recorded: local torch is 2.9.1+cu126 (torchvision and
  torchao were uninstalled; both were built for torch 2.10+ and broke the
  import chain; the repo uses neither, and the export script has its
  documented torchao-free fallback). Kaggle GPU queues can stall hours;
  re-push the kernel version to re-queue. The laptop reaper kills background
  shells under RAM pressure; run heavy steps with the user informed.
