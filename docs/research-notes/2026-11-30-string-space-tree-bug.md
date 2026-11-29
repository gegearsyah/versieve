# The tree lane measured docId-string geometry: the bug, the voided interpretations, and the corrected candidate (2026-11-30)

This note records a founder-requested audit of why the parent-label ablation
still lost after recovering half the gap, and whether more is possible. It
found a one-line bug that changes the interpretation of the whole tree lane.
The operational verdicts stand; the mechanistic stories in the two verdict
notes and the post-mortem audit are void where they lean on the buggy
geometry, and this note replaces them.

## 1. The bug (mechanically verified)

`scripts/build-weft-theme-tree.py` line 210 embeds `universe["keys"]`, the
docKey strings (`docId#sha12`), not the document texts. `load_universe`
(line 111) uses each text only to compute its hash and never keeps it. The
module docstring (line 5) says the intent is embedding the texts pulled from
the pair file, so this is a bug, not a design choice. The saved npz
(`--save-embeddings`) and every tree built from it therefore cluster docId
strings.

Proof, two independent measurements of the exact same stitched
identity-disjoint positive pairs (texts byte-identical in both paths):

| Measurement | Cosine |
|---|---|
| Stored npz rows for the pair's docKeys | 0.938 / 0.951 / 0.887 / 0.947 / 0.960 |
| Fresh raw_mean_pool of the pair's texts | 0.406 / 0.414 / 0.190 / 0.386 / 0.081 |

Stored rows are unit-norm and the docKeys contain the texts' own hashes, so
the only consistent reading is that the stored rows embed the key strings.
The docId prefixes are theme-descriptive
(`drayage-supplier-performance-...`), which is why string-space clustering
recovered the theme partition "perfectly" at the parent rung: the tree was
reading the corpus's theme labels through the docId backdoor, not measuring
the documents.

## 2. What stands and what is void

Stands (unaffected by the bug): the gate receipts and per-pair-type score
tables (models scored on real texts), the ledger entries, the stitched
training set (built by the teacher pipeline, no tree involved), the eval
instruments, and both operational verdicts: the compiled arms really
trained, really scored, really lost, and stitched stays the lane default.

Void (measured in string space, silently mislabeled as document geometry):
the theme-purity claim for the parent rung (a docId artifact), the
post-mortem audit's sibling-cosine and pool measurements, its section-2
"correction" of the v1 interpretation (it compared text-space eval cosines
against string-space training cosines), the ablation note's hard-negative
ceiling story ("the encoder never places cross-theme pairs above about
0.61"), and the item-4 kill ("zero same-parent pairs below cosine 0.55" was
measured on key strings; the stitched positives at text cosine 0.365 are
themselves organic corpus pairs, so the material exists in the tens of
thousands).

## 3. Text-space measurements (the corrected geometry)

Rebuilt the regional-logistics universe with the texts actually embedded
(same encoder, same pooling, same ladder, CPU, session scratch):

| Measurement | String space (old) | Text space (correct) |
|---|---|---|
| 0.75 rung cluster count | 11 (theme-sized) | 4,492, median size 1, max 42 |
| 0.6 rung cluster count | 10 | 1,812 |
| Parent-rung theme recovery | "100 percent pure" | trivially pure, 78 mixed micro-clusters; no theme partition |
| Cross-parent pairs, cos 0.62-0.75 | about 33k per profile | about 185k per profile (80k + 70k + 27k + 8k) |
| Same-theme paraphrase-hard positives | not co-clustered | 9,728 of 9,733 fall in different 0.75-rung clusters |

Two consequences:

1. Frozen-encoder text clustering cannot recover the theme partition on this
   corpus at any ladder rung. Same-theme text pairs average cosine 0.36,
   far below any merge threshold that would also keep themes separate. The
   theme tree as a product (level-stops hierarchy) cannot be built from
   encoder clustering; if it is ever built, it must be built from the linker
   itself.
2. The eval's hard-negative band (0.62-0.75 text cosine) is abundantly
   present in the corpus as cross-theme pairs. The "ceiling" story was
   wrong; nothing was mined there because the mining ran in string space.

## 4. The corrected causal story of both arms

The ablation arm's delivered pairs, re-measured in text space (n=400
samples): positives text-cosine mean 0.374, 87 percent below 0.55, which is
essentially the eval's positive geometry (0.365). The docKey-string tree's
same-parent pairs, selected with no floor, happened to deliver
paraphrase-hard positives. That is why its positive-side scores recovered
(identity-disjoint 0.834 to 0.8875, source-disjoint 0.580 to 0.7113). Its
negatives measure text-cosine mean 0.278, p90 0.419: the "hard negatives at
0.55 to 0.61" were hard in string space only. The eval's near-topic
negatives (text cosine 0.642) and compliance negatives (0.750) sat in a
band with zero training coverage, so the model linked them: 0.9566 and
0.9962 mean score, gate 6 false links 0.4314. The stitched arm covers both
sides in text space: 28,433 positives at 0.365 and its hard negatives at
0.635 / 0.738. The original graphaware arm's failure decomposes the same
way, with the added string-space sibling pool landing uncontrolled in text
space.

So the arms lost not because tree labels are wrong in principle, and not
because of a dose or a ceiling, but because the mining geometry was the
wrong space. The corrected question is unchanged from the founder's
framing: the tree claims the theme, everything else is stitched normally.

## 5. Recommendation menu (founder decision)

1. Fix the builder: line 210 must embed the texts. One line plus keeping
   the text alongside the key in `load_universe`. The committed tree
   receipts remain honest historical records of the buggy pipeline (they
   disclose the npz source); any future build changes meaning. This needs
   a founder ruling because it changes what a committed artifact means.
   Ruled and applied the same day: the founder approved running the
   corrected arm locally, the fix landed with the full tree suite green
   (7 of 7), and text-space embeddings for all three profiles are built
   with it.
2. The corrected third arm, one kernel after the 2026-12-05 quota refresh:
   same parent-rung label rule (the string-tree parent rung is a usable
   theme partition, or equivalently the corpus theme field directly),
   geometry from text-space embeddings, easy negatives cross-theme below
   0.55, hard negatives mined from the 0.62-0.75 cross-theme band (about
   185k pairs per profile available, take the spec dose), positives
   deliberately sampled across text-cosine bands including the
   paraphrase-hard band the ablation hit by accident. Identical recipe and
   the same fixed 0.01 decision rule against the committed stitched
   receipt. What it tests, honestly: whether theme structure plus
   text-space mining replaces the teacher's pair selection, on an eval the
   teacher's family wrote. Both outcomes are informative: a win retires
   the teacher from pair selection; a loss localizes the teacher's value
   in selection itself, since label semantics are matched by the theme
   audit (themeAgree 1.000 / 0.000 both arms).
3. What not to rebuild: a text-space tree. Measured above; encoder
   clustering does not recover themes in text space, so the fix in item 1
   does not rescue tree clustering as a theme detector. The tree receipts
   keep their role as a label source only.

Method note: the audit scripts are session scratch (results/tmp-kaggle,
gitignored). All numbers above were computed from the committed pair files,
the committed stitched and gate receipts, the corpus theme-truth files, and
the tree receipts; the text-space rebuild used the same encoder, pooling,
ladder, and linkage the builder itself uses.
