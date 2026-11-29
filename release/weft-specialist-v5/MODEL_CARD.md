# Weft specialist model card: weft-specialist-v5

Date: 2026-11-29. Ticket: W5-v5 (issue #59). The release artifacts are the
quantized ONNX exports of the v5 specialist retrain: an int4 MatMulNBits
artifact and an int8 dynamic reference, both cut from the W5-v5 trained
state (seed 20261130, Kaggle kernel `w5-v5-fullscale-specialist-train`
version 3, 2x Tesla T4, recorded in the append-only training ledger).

## 1. What this is

The same architecture as v1 (frozen all-MiniLM-L6-v2 base plus int8 link,
theme, and evidence heads); only the data and the retrain changed.

- Training set: 145,883 train / 6,593 eval pairs across the twelve pair
  types, from three org profiles plus the #59 estate extension (compliance,
  non-knowledge, and private-unit classes) and the university-campus
  held-out profile (2,200 eval pairs, never trained; the merge receipt
  records the isolation).
- Artifacts: the int4 artifact is one ONNX file carrying the tokenized pair
  graph, the int8 per-row word-embedding table, the int4 MatMulNBits
  matmuls, the int8 heads, and the metadata props with the tokenizer JSON,
  the int8 k-means OOD bank (k=1024), the OOD threshold, and the manifest
  of v5 sha-256 pins. The int8 dynamic reference is the same exported pair
  graph quantized int8 dynamic. Tokenization happens outside the graph.
- Weights are not shipped in this repository (gitignored on disk by
  standing rule); the digests are pinned in `RELEASE-MANIFEST.json` and
  `results/weft-export-latency-v5.json`, and the reproduction recipe
  regenerates them end to end.

## 2. Intended use

Pairwise scoring of document pairs for shared theme when the source should
not matter, on enterprise-style English documents inside the 240-word
envelope of the corpus family, with the conformal abstain rule deciding
whether a pair is answered or routed to review, and the OOD tripwire as a
corpus-level shift check only.

Do not use it for:

- unseen org profiles or styles without human review routing; the tripwire
  does not see that axis (section 4);
- long documents; nothing here reaches past the 240-word envelope;
- any removal or erasure claim about people; the model makes none, and the
  erasure receipts prove an artifact-level corpus property only;
- the private-unit classes as a benchmark of theme-linking skill; they were
  never benchmarked as one, per the ruling.

## 3. Measured results (v5)

Every number is traced to an append-only receipt; the machine-readable block
is section 6. All thresholds are in-sample max-F1 sweeps, disclosed, the
same convention as the W1 harness.

| Gate | Bar | Measured | Verdict |
|---|---|---|---|
| 1. Within-coverage pairwise F1 | >= 0.90 | 0.9564 (threshold 0.5004) | pass |
| 2. Held-out profile raw F1 (university-campus, never trained) | >= 0.75 (stretch 0.90) | 0.8160 | pass the bar; the stretch was not reached |
| 3. Accepted-pairs at ~60% coverage via abstention | >= 0.90 F1 | coverage 0.219 at alpha 0.05; certificate holds, fails closed | not met as a coverage target (thin, same score geometry as the W4 export) |
| 4. OOD tripwire flags out-of-coverage | must flag | entry-level flag statistic 0.061 on the heldout (0.05 on coverage by construction); per-document flag rate 0.0 | not met; three measured instrument defects (entry-level semantics, a sign-quantized shipped bank, a profile-blind frozen base); retired as a gate by the founder ruling of 2026-11-29, which makes gate 2 the binding generalist gate and the tripwire a corpus-level sanity check (diagnosis note section 4) |
| 5. BM25 must not saturate the paraphrase-hard bucket | must not saturate | strata bucket: head 0.9145 vs BM25 0.8101; compliance bucket: head 0.9167 vs BM25 0.3929 | pass (BM25 keeps partial competence on strata, collapses on compliance) |
| 6. Non-knowledge must not link | 0 false links | false-link rate 0.0 at the gate 1 threshold (means 0.105 and 0.223) | pass |

Bit-width table (F1 on the 6,593-pair v5 eval):

| Level | F1 | Bytes | Note |
|---|---|---|---|
| 2-bit fake-quant | 0.4465 | quality-only | the 2-bit collapse reproduces |
| 3-bit fake-quant | 0.9160 | quality-only | no runtime kernel executes it |
| 4-bit QAT + MatMulNBits | 0.9337 | 20,442,972 | under the 30 MB cap; the shipped artifact |
| int8 dynamic reference | 0.9402 | 23,627,830 | under the cap; the upper-bound reference |

Latency on this box (1x RTX 4070 Laptop GPU, batched amortized): 0.47 ms per
doc encode, 0.98 ms per pair forward for the int4 path; the platform is
disclosed per ledger entry and the claim travels with the measurement.

## 4. Failure modes and limits

Stated honestly, each one measured:

1. **Conformal coverage is thin.** The certified rule answers 0.219 of the
   test half at alpha 0.05 (0.114 false merges among answered); the head's
   scores are sharply bimodal at the 0.5 boundary, so coverage cannot grow
   toward the 60% target without admitting a dense block of negatives and
   breaking the bound. The rule certifies and fails closed; the rest routes
   to review. The rule itself is prior art (Learn-Then-Test); no new
   calibration method is claimed.
2. **The OOD tripwire is profile-blind and style-blind, and its shipped
   instrumentation carries two defects.** The flag statistic the export
   reports is entry-level (a fraction of document-centroid similarity
   entries), not per-document; under the documented per-document reading the
   shipped threshold flags no document at all. The bank shipped inside the
   artifact is sign-quantized by a packing defect (rounding values already
   in [-1, 1] against a ±127 clip that never engages), so a consumer scores
   against distorted centroids. And the frozen base reads a different org
   profile's prose as in-coverage English (heldout docs sit at 0.590 mean
   cosine to their nearest coverage document against 0.682 within coverage,
   overlapping spreads). The same measured verdict class as the W4 export.
   Out-of-profile routing belongs to the low-margin review hooks, which stay
   an open seam. Full measurements:
   `docs/research-notes/2026-11-29-w5-v5-gate34-why-not-met.md`.
   Founder ruling 2026-11-29: the tripwire gate is retired; gate 2 is the
   binding generalist gate, the tripwire survives as a corpus-level sanity
   check for genuinely foreign input (defects to be fixed), and no
   confidence monitor is built.
3. **The held-out stretch was not reached.** 0.8160 against the 0.90
   stretch; no claim extends to it.
4. **Private-unit separation is the weakest in the set.** 0.7546 within-unit
   positives against 0.5841 cross-unit negatives, never benchmarked as
   theme-linking skill.
5. **Teacher-claimed classes carry the receipt caveat.** Compliance
   sameness, near-requirement difference, and chatter zero-knowledge are
   teacher-claimed; the non-knowledge class carries a visible length cue,
   and per-class gate F1 keeps it measurable.
6. **The 240-word envelope stands.** No long-document competence claim.
7. **No removal or erasure claim about people.** The v1 card's
   measured-probe framing (its section 5, the dated 2026-11-28 update)
   still binds; the v5 change touches data and training only. The six
   private-unit erasure receipts prove erasability inside the corpus
   artifact, nothing about the model.

## 5. What carries over from v1 unchanged

The architecture, the export path, the citation and differentiation table,
the novelty statement, the licence gate (green sources only, per
`results/weft-licence-audit.json`), and the fail-closed loading path are the
v1 release's; see `release/weft-specialist-v1/MODEL_CARD.md` sections 6
through 8. The v5 corpus is project-generated synthetic estates with
permissively-licensed open-weight teacher outputs only. The story-36
release-gate ruling recorded in the v1 manifest is untouched by this
retrain.

## 6. Claim trace block

<!-- weft-claims
[
 { "id": "gate1-within-coverage", "statement": "Within-coverage pairwise F1 0.9564 at operating threshold 0.5004 (in-sample max-F1 sweep, disclosed)", "trace": { "kind": "measured", "source": "results/weft-v5-gate-evaluation.json", "digest": null } },
 { "id": "gate2-heldout", "statement": "Held-out profile raw F1 0.8160 on the university-campus set that never entered training", "trace": { "kind": "measured", "source": "results/weft-v5-gate-evaluation.json", "digest": null } },
 { "id": "gate5-strata", "statement": "On the paraphrase-hard strata bucket the link head scores F1 0.9145 against BM25 0.8101", "trace": { "kind": "measured", "source": "results/weft-v5-gate-evaluation.json", "digest": null } },
 { "id": "gate5-compliance", "statement": "On the compliance control bucket the link head scores F1 0.9167 against BM25 0.3929", "trace": { "kind": "measured", "source": "results/weft-v5-gate-evaluation.json", "digest": null } },
 { "id": "gate6-non-knowledge", "statement": "False-link rate 0.0 at the gate 1 threshold on both non-knowledge classes, with mean negative scores 0.105 and 0.223", "trace": { "kind": "measured", "source": "results/weft-v5-gate-evaluation.json", "digest": null } },
 { "id": "merged-set", "statement": "The merged v5 set is 145,883 train / 6,593 eval / 2,200 heldout pairs across the twelve pair types", "trace": { "kind": "measured", "source": "results/weft-training-pairs-fullscale-live-v5/merge-receipt.json", "digest": null } },
 { "id": "training-run", "statement": "The retrain ran for 20 epochs at seed 20261130 with the base frozen, recorded in the append-only training ledger", "trace": { "kind": "measured", "source": "results/weft-specialist-training.json", "digest": null } },
 { "id": "int4-quality", "statement": "The int4 artifact evaluates at F1 0.9337 on the 6,593-pair v5 eval", "trace": { "kind": "measured", "source": "results/weft-export-latency-v5.json", "digest": null } },
 { "id": "int8-quality", "statement": "The int8 dynamic reference evaluates at F1 0.9402 on the same eval", "trace": { "kind": "measured", "source": "results/weft-export-latency-v5.json", "digest": null } },
 { "id": "int2-int3", "statement": "The 2-bit and 3-bit fake-quant rows score F1 0.4465 and 0.9160, quality-only, no runtime kernel executes them", "trace": { "kind": "measured", "source": "results/weft-export-latency-v5.json", "digest": null } },
 { "id": "int4-size", "statement": "The int4 artifact is 20,442,972 bytes, within the size cap", "trace": { "kind": "measured", "source": "results/weft-export-latency-v5.json", "digest": null } },
 { "id": "conformal-alpha05", "statement": "The Learn-Then-Test rule certifies threshold 0.5000 at alpha 0.05 with test-half coverage 0.219 and 0.114 false merges among answered pairs", "trace": { "kind": "measured", "source": "results/weft-export-latency-v5.json", "digest": null } },
 { "id": "ood-tripwire", "statement": "The tripwire statistic the export reports (the fraction of document-centroid similarity entries below the calibrated threshold, bank k 1024) is 0.061 on the university-campus heldout against 0.05 on the coverage eval by construction", "trace": { "kind": "measured", "source": "results/weft-export-latency-v5.json", "digest": null } },
 { "id": "ood-doc-level", "statement": "Under the per-document reading (max similarity per document) the shipped OOD threshold flags 0.0 of heldout documents", "trace": { "kind": "measured", "source": "results/weft-v5-gate34-diagnosis.json", "digest": null } },
 { "id": "ood-shipped-bank", "statement": "Scored against the bank shipped in the artifact, 0.216 of coverage-eval similarity entries fall below the shipped threshold, where the calibration had placed 0.05; the diagnosis note attributes the gap to a sign-quantization packing defect", "trace": { "kind": "measured", "source": "results/weft-v5-gate34-diagnosis.json", "digest": null } },
 { "id": "base-space-1nn", "statement": "In the frozen base's embedding space, heldout documents sit at 0.5905 mean cosine to their nearest coverage document against 0.6822 for coverage documents to each other", "trace": { "kind": "measured", "source": "results/weft-v5-gate34-diagnosis.json", "digest": null } },
 { "id": "gate3-coverage-ceiling", "statement": "The v5 eval positive rate is 0.1993, and the highest auto-merge coverage with false-merge rate at or under 0.05 is 0.1935 (threshold 0.5012)", "trace": { "kind": "measured", "source": "results/weft-v5-gate34-diagnosis.json", "digest": null } },
 { "id": "gate3-two-sided", "statement": "Read two-sided (auto-merge at the false-merge-0.05 threshold, auto-reject below 0.45), the same scores answer 0.649 of pairs with 63 false merges and 20 false rejects, a computed reading, not a shipped rule", "trace": { "kind": "measured", "source": "results/weft-v5-gate34-diagnosis.json", "digest": null } },
 { "id": "latency-local-gpu", "statement": "On the RTX 4070 Laptop GPU the int4 path runs 0.47 ms per doc encode and 0.98 ms per pair forward, batched amortized", "trace": { "kind": "measured", "source": "results/weft-export-latency-v5.json", "digest": null } },
 { "id": "artifact-sha256-int4", "statement": "The int4 artifact sha256 is 1bd0cdf03d9c6939c65b589541aed20480ed49e295666ec65b4bd932dade6349", "trace": { "kind": "measured", "source": "models/weft-specialist-quantized-v5/weft-int4.onnx", "digest": "1bd0cdf03d9c6939c65b589541aed20480ed49e295666ec65b4bd932dade6349" } },
 { "id": "artifact-sha256-int8", "statement": "The int8 reference sha256 is a65941c2e8736982ba367b2f3c5ac1deb4befd0602c95baae5335fa3d20eb9d7", "trace": { "kind": "measured", "source": "models/weft-specialist-quantized-v5/weft-int8-reference.onnx", "digest": "a65941c2e8736982ba367b2f3c5ac1deb4befd0602c95baae5335fa3d20eb9d7" } },
 { "id": "fp32-source-sha", "statement": "The fp32 source state for the export is the v5 specialist, model.pt sha256 82594ec2b4cec3b4079d948340e8837c9a723c0a809e48c110390c12bb1f1d1f", "trace": { "kind": "measured", "source": "models/weft-specialist/model.pt", "digest": "82594ec2b4cec3b4079d948340e8837c9a723c0a809e48c110390c12bb1f1d1f" } },
 { "id": "erasure-receipts", "statement": "Six private-unit erasure receipts (two per profile) verify corpus regeneration minus each unit with record-granular unchanged-bytes assertions; the property is artifact-level, with no model claim", "trace": { "kind": "measured", "source": "results/weft-private-unit-erasure-regional-logistics-1-receipt.json", "digest": null } }
]
-->
