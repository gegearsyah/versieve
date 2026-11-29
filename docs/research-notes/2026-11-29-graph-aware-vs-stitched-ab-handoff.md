# Graph-aware vs stitched A/B: next-agent handoff — 2026-11-29

The spec is cut and binding
(`2026-11-29-graph-aware-vs-stitched-ab-spec.md`); this note is the
operating manual for the agent that executes it. Mission: run both arms in
one Kaggle kernel, produce the verdict receipt, and post the binary result
on issue #75. Zero API spend, no release cut, no hierarchy build.

## 1. State at write time

- Branch `weft-corpus-v5` at commit f5a4513, pushed; PR #76 open (the W5-v5
  lane plus both gate-4 ruling records).
- The v5 specialist is trained (Kaggle kernel `w5-v5-fullscale-specialist-train`
  version 3, ledger entry 7, seed 20261130); the release candidate
  `release/weft-specialist-v5/` and all v5 receipts are committed.
- The merged train set: 145,883 pairs, **25,927 unique document texts**,
  gzipped in git (`results/weft-training-pairs-fullscale-live-v5/train.jsonl.gz`,
  74MB; the plain 251MB file stays off git). Per-profile pair files exist
  on disk under `results/weft-training-pairs-fullscale-live-v5-*/` and are
  re-derivable via the pipeline in the W5-v5 handoff, section 3.
- The v5 floors (the stitched 20-epoch reference, for context only, never
  the comparison target): gate 1 0.9564, gate 2 0.8160, strata bucket
  0.9145, compliance bucket 0.9167, gate 6 false-link 0.0.

## 2. Reading list, in order, before any code

1. `2026-11-29-graph-aware-vs-stitched-ab-spec.md` — binding. The decision
   rule in its section 6 is fixed before the run and is not negotiable
   mid-lane.
2. `2026-11-29-theme-hierarchy-prior-art-research.md` — RAPTOR/GraphRAG,
   the Musgrave ablation caution, ANCE, the similarity-floor obligation.
3. `2026-11-29-theme-hierarchy-idea-capture.md` — the W6 one-theme-node
   collapse (287 joins, one node) is the recorded warning the stop rule
   exists to prevent.
4. `2026-11-28-w6-theme-nodes-verdict.md` — the level-one seam.
5. `2026-11-29-w5-v5-gate34-why-not-met.md` — the gate-4 retirement ruling
   (section 4) **and its addendum** (trained-with-ness belongs to the
   downstream generalist, never Weft).
6. `2026-11-29-w5-v5-stage-close.md` — the honest-framing ledger pattern
   (section 8) to copy for the verdict note.
7. `2026-11-28-memo-citation-verification.md` — see section 3 below.

## 3. The MeMo connection (why this lane never measures trained-with-ness)

The ruling addendum says: any "was the model trained with this kind of
document" rule belongs to a bigger downstream generalist genuinely trained
on the data this product produces. The repo has verified prior art for
exactly that downstream shape: MeMo, "Memory as a Model"
(arXiv:2605.15156v2, full-text verified 2026-11-28 in the citation note) —
a frozen Executive LLM querying a per-corpus fine-tuned Memory model, 14B
main memory. Two recorded consequences for this lane:

- MeMo's own limitation, "upfront training cost for each new corpus," is
  the pain point Versieve's deterministic corpus regeneration answers.
  That is positioning for the papers, not a benchmark here.
- MeMo's impact statement warns the approach "may obscure the provenance of
  retrieved information." The A/B inherits the opposite obligation: the
  tree receipts must record provenance (which docs merged where), because
  the label-circularity disclosure in spec section 4 is what keeps Arm A
  honest.

Practical rule: the A/B is pair-compilation only. Do not measure, gate,
abstain on, or propose memorization, trained-with detection, OOD gating,
or confidence monitoring in this lane; the 2026-11-29 founder ruling
retired that entire mindset from Weft, and the unlearning literature note
(`2026-11-28-2026-unlearning-literature-verification.md`) locates the
model-side cousins one layer downstream with their own citation
obligations. If a measurement tempts you toward "the model has not seen
this profile," the answer is: that is gate 2's job, already in the metric
set, and nothing else needs to detect it.

## 4. Build steps (offline, local, before the kernel)

1. Doc universe: unique texts per training profile from the per-profile
   pair files (`results/weft-training-pairs-fullscale-live-v5-*/train.jsonl`;
   rows carry `provenance.docIds`, no profile field). About 9K docs per
   profile from the 25,927 total. If a per-profile file is missing on
   disk, recompile it from the pipeline (W5-v5 handoff section 3, steps
   4 and 5); no teacher calls.
2. Tree build (spec section 3): frozen base raw mean-pooled embeddings,
   per-profile agglomerative clustering, cosine, complete linkage
   default, ladder 0.9 / 0.75 / 0.6, every level kept, stop when a level
   merges nothing. Record both linkage variants' stats if cheap; pick by
   fewer single-document clusters, disclosed. The W6 abort rule: if the
   finest level collapses toward one cluster per profile, fall back to
   the first level that does not and disclose.
3. Pair compilation (spec section 4): positives from finest-level
   co-clustering, easy negatives random cross-cluster, hard negatives
   sibling pairs with the parent-threshold similarity floor (pairs the
   tree would have merged are dropped and counted, never labeled).
   Match the stitched arm within 5 percent on total pairs and sample to
   roughly the stitched positive rate; mirror the identity-condition mix.
   Binary labels, the trainer's pair format (`scripts/train-weft-specialist.py`
   `load_pairs` shape; see the merge receipt for the exact schema).
4. Receipts before training: one tree receipt per profile (thresholds,
   levels, cluster counts and sizes, dropped-candidate counts) and the
   Arm A pair-set receipt (counts, positive rate, class mix, the
   label-circularity statement from spec section 4, verbatim).

## 5. The kernel (one run, both arms)

- Kaggle GPU kernel cloning the branch, the W5-v5 pattern (decompress
  train.jsonl.gz, snapshot_download the base, append to the training
  ledger per arm). Known typo to avoid: `torch.cuda.device_count()`, not
  `get_device_count()`.
- **10 epochs per arm** (spec section 5, disclosed deviation: two 20-epoch
  arms exceed the session cap). Same recipe both arms: frozen base
  `--lr-base 0`, seed 20261130, heads only.
- Arm order: stitched first (it is the baseline; if the session dies, the
  baseline exists), Arm A second.
- Budget sanity: the v5 run was 6.7 h for 20 epochs on 2x T4, so this is
  about 3.4 h per arm plus tree build and eval, inside the session cap.
- Append one ledger entry per arm to `results/weft-specialist-training.json`
  (ticket ids like `AB-stitched-10ep`, `AB-graphaware-10ep`), the
  append-only pattern unchanged.

## 6. Evaluation and the verdict (the benchmarking criteria, from spec section 6)

Per arm, on the shared committed instruments (v5 eval 6,593 pairs;
university-campus heldout 2,200 pairs; the gate script
`scripts/evaluate-weft-v5-gates.py` with `--model-dir` per arm):

| Instrument | role |
|---|---|
| Gate 1 within-coverage F1 | non-regression: Arm A within 0.005 of Arm B |
| Gate 2 heldout raw F1 | **primary outcome** |
| Strata bucket F1 | secondary outcome |
| Compliance bucket F1 | secondary outcome |
| Gate 6 false-link rate | non-regression: stays 0.0 |
| Mid-band negative mass (negatives scoring in [0.45, 0.55)) | reported diagnostic, not gated |

The decision rule, fixed: **graph-aware wins** if Arm A beats Arm B
(10-epoch vs 10-epoch, same seed) by at least 0.01 on gate 2 or the strata
bucket, with the non-regressions intact. Otherwise stitched stays. Deltas
under 0.01 are single-seed noise at this sample size; claim nothing in
either direction below the margin and say so in the verdict note.

Verdict receipt: `results/weft-graphaware-vs-stitched-ab.json` (per-arm
gate numbers, both trees' stats, the decision-rule evaluation, the noise
statement). Verdict note: `docs/research-notes/<date>-graphaware-vs-stitched-ab-verdict.md`
in the stage-close honest-framing style: teacher-claimed versus
mechanically-verified labeled, every number traced to a receipt, no
em-dashes, LF endings.

## 7. After the run

1. Comment the verdict on issue #75: win means the hierarchy lane opens on
   this tree recipe; loss means #75 closes as "graph-aware dataset did not
   win," published as a measured negative result, not buried.
2. Commit everything to `weft-corpus-v5` (or a fresh branch off it), push,
   PR to main with the standard footer, comment on #59 with the one-line
   result if the founder is watching that thread.
3. Do not: touch `release/`, re-run BM25, build any hierarchy consumption,
   add graded labels, add an LLM judge, propose detection machinery, or
   claim anything about the 20-epoch release recipe from 10-epoch arms.

## 8. Operational rulings that bind

Worktree only (never the main checkout); never bare `git stash`;
`| tail` masks exit codes (use `> log 2>&1; echo EXIT=$?`); zero API spend
is a lane constraint, any new spend path needs a pre-spend audit first;
commit messages end with the Co-Authored-By line, PRs with the
Generated-with line; claim-audit runs only if release-card claims change
(this lane cuts no release, so the receipts-plus-note pattern above is the
honesty instrument).
