# SE pair sampler head bias: root cause of the assembly blob formation

Date: 2026-11-30. Lane: SE downstream benchmark, issue #83. Branch:
weft-linker-hierarchy. Status: sampler fixed, SE2 retrain running.

## Symptom

The three-arm assembly (threshold 0.50, exhaustive within-theme scoring over
35,657,368 pairs in results/weft-se-scores-sqa/pairs.npz) grouped the 66,959
train units into 190 components with a largest component of 2,395 units,
against 9,272 true threads. A threshold sweep over 0.50 to 0.95 showed
chaining at every threshold (pair recall 1.0, pairwise purity 0.019).

## Diagnosis

Suspects were ruled out with measurements before the cause was found:

1. Corrupted pair scores: ruled out. Five sampled npz pairs at score >= 0.95
   were rescored with a fresh model call and matched the stored scores to
   four decimals.
2. Verbatim duplicate texts: ruled out. The corpus holds only 29 units in
   exact-duplicate groups larger than 5, with a biggest group of 17.
3. Hub units: ruled out. 65,537 of about 67,000 train units touch at least
   one >= 0.95 cross-thread edge; the top 1,000 hub units carry only 9.1
   percent of the cross-thread high-edge mass.
4. Unit-type or length effects: ruled out. Over-linking is near-uniform
   across type pairs (answer-answer 0.2306, comment-comment 0.1939,
   question-question 0.0995 fractions at >= 0.95) and both-sides-short pairs
   (0.2236) sit close to the rest (0.1777).

The cause is a sampling bias in build-weft-se-pairs.py sample_same_theme.
Its round-robin cursor scheme emitted pair index 0 of each thread pair
before advancing, and pair index 0 is always the alphabetically-lowest unit
key of each thread (the head unit, typically a question or principal
answer). Because the cap (50,000 train pairs, 2,000 eval pairs per type)
is smaller than the thread-pair count, the cursor never advanced and every
emitted near-topic negative was a head-unit pair. Verified on the compiled
train rows: 49,768 of 50,000 near-topic rows resolve to units and their
npz scores have mean 0.0231, matching the head-pair population, not the
full population.

Measured split of the exhaustive train-side same-theme cross-thread
population (28,706,373 pairs):

| population | pairs | mean score | fraction >= 0.95 |
|---|---|---|---|
| head-unit pairs (lowest key per thread, both sides) | 544,717 | 0.0347 | 0.0074 |
| all other pairs | 28,161,656 | 0.3369 | 0.1821 |

The linker was trained exclusively on head-unit near-topic negatives, so it
learned to discriminate thread heads and never saw a deep unit (comment or
secondary answer) from a different thread as a negative. On deep units it
defaults to high scores, and single-link union-find chains the corpus into
blobs at any threshold. The compiled eval pairs carry the same bias, so the
SE1 gate receipt (gate 2 heldout 0.6912, threshold 0.1203, near-topic mean
0.1626) measured head discrimination only and is superseded by the SE2 run.

Eval-side exhaustive numbers, for the record: cross-thread mean 0.2280 with
11.17 percent >= 0.95; same-thread mean 0.6108.

## Fix

sample_same_theme now draws uniformly over the exhaustive cross-thread
same-theme unit-pair population: a thread pair is drawn with probability
proportional to its unit-count product, then a unit uniformly from each
side. The round-robin scheme is removed deliberately; representativeness of
the population replaces thread-pair fairness. Signatures, return shape,
verify_pairs invariants, receipt fields and the CLI are unchanged.
sample_same_thread and sample_different_theme were already uniform and are
untouched. Regression test added in test/weft-se-pairs.test.js (deep-unit
pair presence, red against the old sampler by mutation check). Recompiled
pairs: 74.8 percent of the new train near-topic rows are deep-unit pairs
on both sides (was zero), type mix now matches the population
(answer-comment 17,304, comment-comment 14,852, comment-question 7,464,
answer-answer 5,189, answer-question 4,247, question-question 944).

## Remediation sequence

Sampler fix (done) -> pair recompile (done, seed 20261130) -> SE2 linker
retrain, ticket SE2-linker-10ep, same recipe as SE1 -> re-gate -> exhaustive
re-scoring -> threshold sweep on train pairs only -> three-arm assembly ->
component sanity check -> six LoRA fine-tunes -> heldout QA eval. The frozen
win rule on #83 is untouched; the corpus and splits are untouched; this was
a training-pair selection bug, not a design change.

## Artifacts

- SE1 model preserved: weft-se1-linker-model.zip (six files, matches the
  SE1 receipt artifact, sha256 2e497fc82f4c2f87863c51de3f7e8fe1bb986069178a830bcc23300612de9400).
- SE1 receipts: results/weft-se-specialist-training.json (entry
  SE1-linker-10ep), results/weft-se-gate-evaluation.json. Both stand as
  measured facts under the biased instrument and are superseded by SE2.
- Old pair files are regenerable from git history (previous sampler) with
  the corpus and seed 20261130.
- Diagnostic scripts (temporary, outside the repo): verify-scores.py,
  hub-quantify.py, population-compare.py, type-breakdown.py,
  memorization-test.py in the session temp directory.
