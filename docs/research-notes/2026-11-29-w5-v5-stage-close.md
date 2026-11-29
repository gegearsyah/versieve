# W5-v5 end-to-end stage close: estate extension, held-out profile, fullscale retrain — 2026-11-29

The overnight end-to-end run for issue #59 (handoff
`2026-11-29-w5-v5-end-to-end-handoff.md`) is complete: the data side, the
retrain, and the quantized export all landed. This note is the honest
accounting of what was built, what it cost, what is mechanically verified
versus teacher-claimed, and where every gate number landed.

## 1. What ran and what it cost

| Stage | Calls | Tokens | Outcome |
|---|---|---|---|
| Extension smoke (regional-logistics, limit 2) | 9 | 7,459 | all six classes landed, quality inspected by hand |
| Extension scaled (3 profiles, limit 60) | 636 | 373,181 | 679 pairs, people-free verified, receipts per profile |
| Held-out corpus (university-campus, 1,200 docs) | 164 | 556,066 | 1,200 docs / 770 links, compiled to 9,600 pairs |
| Held-out strata (limit 100) | 200 | 146,852 | 100 positives / 100 negatives, 0 dropped |
| Total | 1,009 | 1,083,558 | roughly $9 to $11 at the observed mistral-medium rates (estimate; the receipts carry exact token counts) |

The total came in about 10 percent over the audited 0.99M-token estimate,
mainly because the university-campus documents ran longer than the 301-token
per-doc model. The audit approved the plan shape; the delta is recorded here
rather than hidden.

## 2. The estate extension classes (issue #59 asks 1 to 4)

Per profile (limit 60 per class), emitted pair counts:

| Class | regional-logistics | hospital-network | municipal-office |
|---|---|---|---|
| source-disjoint-compliance-positive | 16 | 16 | 19 |
| compliance-near-requirement-negative | 45 | 48 | 40 |
| non-knowledge-negative | 60 | 60 | 60 |
| non-knowledge-vs-knowledge-negative | 60 | 60 | 60 |
| private-unit-positive | 20 | 20 | 20 |
| private-unit-cross-negative | 25 | 25 | 25 |

Mechanically verified (not teacher-claimed):

- People-free: every compliance-class doc carries an empty identities array;
  zero pairs were dropped for people present across all three profiles
  (droppedPeoplePresent 0 everywhere).
- Chatter purity: zero chatter docs passed the knowledge-density filter
  (droppedChatterDensity 0 everywhere); the class is pure by the inverted
  filter rule, not by trust.
- Knowledge-density filter effect, measured over each coverage corpus:
  94.08 percent (regional-logistics), 91.08 percent (hospital-network),
  91.36 percent (municipal-office) of coverage docs pass the rule (at least
  12 distinct content words of length 4 or more plus at least one digit).
  The 244 droppedKnowledgeDensity counts across the extension runs are the
  filter doing real work on teacher output; compliance docs that failed the
  rule were dropped, never emitted.

Teacher-claimed (same caveat class as the strata negatives, recorded in every
receipt): compliance-theme sameness, near-requirement difference, and the
zero-knowledge property of chatter text. The chatter class carries a visible
length cue (chatter is short); the receipts record the word-count
distribution and the gate evaluation reports per-class F1 so the cue is
measured rather than hidden.

One data repair, recorded: the regional-logistics corpus doc
`remote-work-stipend-policy-c62-63-10` carried two teacher-emitted identity
keys with a capitalized `Key` field name; a one-off script canonicalized the
two keys in the gitignored tmp corpus before compiling. The compile then
succeeded. No other corpus needed repair.

## 3. The erasure receipts (issue #59 ask 4)

Six company-private knowledge units (two per profile), each carried across a
memo, two meeting transcripts, an email thread, and a derivative document.
`scripts/prove-weft-private-unit-erasure.mjs` regenerated each profile's
overlay corpus minus each unit's footprint: 5 docs and 5 to 7 links removed
per unit, distinct sha256 before and after, and the record-granular
unchanged-bytes assertion verified for every retained doc, link, and unit
record. Receipts are committed at
`results/weft-private-unit-erasure-*-receipt.json`. Honest scope (stated in
each receipt): this proves erasability of the unit inside the Weft corpus
artifact; the full amnesiac corpus-regeneration mechanism consumes the same
footprint downstream and no claim is made about it here.

## 4. The held-out profile (gate 2's measurement instrument)

`university-campus` (registrar, facilities, IT, research-office, procurement,
student-services; its own vendor pool and name cultures) is generated,
compiled, and strata-sliced. It never enters training: the merge places its
2,200 eval pairs in `heldout-eval.jsonl` only, and the merge receipt records
the isolation.

## 5. The merged training set

145,883 train / 6,593 eval / 2,200 heldout pairs across 12 pair types, in the
compiler pair format the trainer reads. Identity-overlap balance per type is
in the merge receipt; the specialty classes are identity-disjoint by
construction, and the private-unit classes carry people as attributes of the
unit (overlap 0.1 within-unit positives) exactly as the ruling asks. The
train set ships gzipped (74MB) because the plain file is 251MB; the
per-profile compiled train files stay off git as derivable. A pre-flight
check confirmed all 145,883 rows parse under the trainer's load_pairs shape.

## 6. The retrain

Kaggle kernel `w5-v5-fullscale-specialist-train` version 3 (versions 1 and 2
were the env-probe typo and a queue-stalled re-push), ticket W5-v5,
scale live-v5-fullscale: frozen base (--lr-base 0), heads only, 20 epochs,
seed 20261130, same recipe as the W4-v4 confirmation run, only the data
changes. The kernel clones the weft-corpus-v5 branch (the merged pairs ride
in git, gzip-adapted to clear the 100MB file limit), decompresses, downloads
MiniLM on Kaggle's pipe, and appends to the append-only training ledger.

## 7. Gate results

The Kaggle kernel (2x Tesla T4, ~6.7 hours, commit 8a38c8e, ledger entry 7)
trained the specialist; `scripts/evaluate-weft-v5-gates.py` produced
`results/weft-v5-gate-evaluation.json`. All thresholds are in-sample
max-F1 sweeps, disclosed, the same convention as the W1 harness.

| Gate | Bar | Measured | Verdict |
|---|---|---|---|
| 1. Within-coverage pairwise F1 | >= 0.90 | **0.9564** (threshold 0.5004) | pass |
| 2. Held-out shape raw F1 (university-campus, never trained) | >= 0.75 (stretch 0.90) | **0.8160** | pass the bar; the stretch was not reached and no claim extends to it |
| 3. Accepted-pairs F1 at ~60% coverage via abstention | >= 0.90 | certificate holds and fails closed; test-half coverage **0.219** at alpha 0.05 (0.298 at alpha 0.10), precision among accepted 0.886 (0.655) | not met as a coverage target: the certified thresholds sit at the bimodal 0.5 boundary and coverage stays thin, the same geometry as the W4 export; the bound itself holds by construction |
| 4. OOD tripwire flags out-of-coverage | must flag | entry-level flag statistic **0.061** on the heldout (0.05 on coverage by construction); per-document flag rate **0.0** | not met: instrument defects measured in the diagnosis note (entry-level semantics, a sign-quantized shipped bank, and a profile-blind frozen base); the same verdict class as W4. **Retired as a gate by the founder ruling of 2026-11-29** (option B prime: gate 2 is the binding generalist gate; the tripwire stays a corpus-level sanity check with its defects fixed; see the diagnosis note section 4) |
| 5. BM25 must not saturate the paraphrase-hard bucket | must not saturate | strata bucket: link head **0.9145** vs BM25 **0.8101**; compliance bucket: link head **0.9167** vs BM25 **0.3929** | pass; BM25 retains partial competence on the strata bucket (the near-topic negatives share jargon it can exploit), and it collapses on the compliance bucket |
| 6. Non-knowledge must not link | 0 false links | false-link rate **0.0** at the gate 1 threshold on both chatter classes (mean scores 0.105 and 0.223) | pass |

Per-type score means (the specialty classes are single-label by construction,
so their gate metric is bucket-level; the means carry the separation):
identity-disjoint-same-theme-positive 0.9337, identity-masked-positive 0.9511,
source-disjoint-same-theme-positive 0.8716, source-disjoint-compliance-positive
0.7909, private-unit-positive 0.7546; identity-matched-theme-different-negative
0.2579, identity-disjoint-theme-different-negative 0.2512,
non-knowledge-negative 0.1053, non-knowledge-vs-knowledge-negative 0.2233,
private-unit-cross-negative 0.5841. The private-unit classes separate (0.7546
within-unit positives against 0.5841 cross-unit negatives) but are the weakest
separation in the set; they were never benchmarked as theme-linking skill, per
the ruling.

## 7b. The quantized export (gates 3 and 4, and the int4 artifact)

`scripts/export-weft-quantized.py` ran locally (1x RTX 4070 Laptop GPU, seed
20261130; the receipt discloses the platform per entry). The fp32 source is
the v5 specialist: the int4 artifact's inlined manifest pins modelPt sha256
`82594ec2...` (the same digest as the gate receipt) and the v5 train and eval
digests (`a3a79cda...`, `eef7e4b1...`). One stale wording, recorded: the
int8 entry's note text says "the fp32 W4-v4 state"; that string is hardcoded
in the script from the v4 era, and the pinned digests are the proof of the
v5 source, not the note text.

Bit-width table, F1 on the v5 eval (6,593 pairs, max-F1 sweep, disclosed):

| Level | F1 | Bytes | Note |
|---|---|---|---|
| 2-bit fake-quant | 0.4465 | quality-only | the 2-bit collapse reproduces (0.5547 in W4) |
| 3-bit fake-quant | 0.9160 | quality-only | holds quality; no runtime kernel executes it |
| 4-bit QAT + MatMulNBits | 0.9337 | 20,442,972 | under the 30MB cap; the shipped artifact |
| int8 dynamic reference | 0.9402 | 23,627,830 | under the cap; the upper-bound reference |

The shipped int4 artifact is one ONNX file (sha256
`1bd0cdf03d9c6939c65b589541aed20480ed49e295666ec65b4bd932dade6349`)
carrying the tokenizer JSON, the int8 k-means OOD bank (k=1024, 397,324
bytes), the OOD threshold, and the manifest with the v5 sha pins. Latency on
this box: 0.47 ms per doc encode, 0.98 ms per pair forward, batched
amortized, GPU.

Gate 3, the honest reading. The Learn-Then-Test rule certifies at both
alphas and fails closed (no certifying threshold would mean threshold null
and coverage 0). At alpha 0.05 the certified threshold is 0.5000001 with
test-half coverage 0.2187 and 0.1137 false merges among answered; at alpha
0.10 the threshold dips to 0.4999998, coverage 0.2978, false merges 0.3452.
Both alphas stop at the same bimodal 0.5 boundary the W4 export measured:
the score mass sits on either side of 0.5, so any lower threshold admits a
dense block of negatives and coverage cannot grow toward the 60% target
without breaking the bound. The certificate is the guarantee (false-merge
rate at most alpha with probability at least 0.95 over the calibration
draw); the test-half numbers are point estimates around it, wide at this
sample size. Verdict: the abstention machinery works and the rest routes to
review, but gate 3 as a coverage target is not met, same as W4 (16% there,
22% here).

Gate 4, the honest reading. The tripwire threshold sits at the 0.05 quantile
of the v5 eval tripwire scores (0.1338), passing 95% of the v5 eval by
construction. On the university-campus heldout the entry-level flag statistic
is 6.1% versus 5.0% on coverage (6.7% in the W4 probe, same statistic). The
diagnosis note (`2026-11-29-w5-v5-gate34-why-not-met.md`, receipt
`results/weft-v5-gate34-diagnosis.json`) then measured three instrument
defects behind the gate: the flag statistic is entry-level over
document-centroid similarities, not per-document (under the documented
per-document reading the shipped threshold flags no document at all); the
bank shipped inside the artifact is sign-quantized by a packing defect
(`pack_ood_bank` rounds values already in [-1, 1], so the ±127 clip never
engages), which puts the consumer's pass rate at 78% against the calibrated
95; and the frozen base carries almost no org-profile signal in its geometry
(heldout docs sit at 0.590 mean cosine to their nearest coverage doc against
0.682 within coverage, overlapping spreads). The competence gap gate 2
measures at the head level is a property the base-embedding tripwire cannot
see. Verdict: gate 4 is not met on the org-profile axis, for instrument
reasons, not data or training reasons; unseen-profile routing cannot rely on
the tripwire and belongs to the low-margin review hooks, which stay an open
seam. Founder ruling, 2026-11-29 (diagnosis note section 4): gate 4 retires
as a gate; the binding generalist gate is gate 2, the tripwire survives only
as a corpus-level sanity check with its defects fixed, and no confidence
monitor is built.

## 8. Honest-framing ledger for this stage

- People-free, chatter purity, density-filter effects, held-out isolation,
  and the erasure footprint are mechanically verified.
- Compliance sameness, near-requirement difference, and chatter
  zero-knowledge are teacher-claimed, with the receipt caveat.
- The knowledge-density filter is a lexical heuristic, not semantics; its
  measured effect is recorded, whatever it turned out to be.
- The non-knowledge class carries a length cue; per-class gate F1 keeps it
  measurable.
- The erasure receipt proves the artifact-level property only.
- The audit's non-blocking notes stand: people-free verification checks the
  identities array, not text-borne names; chatter length bounds, unit-id
  mismatch, and link-remap filtering lack dedicated tests; confidential false
  docs are accepted by the unit validator.
