# Weft v2 theme coverage: 22M parameters or training recipe (2026-12-01)

The honest headline up front: the receipts already answer most of the
founder's question. Theme coverage is a training-recipe problem, not a
parameter problem. The 22M base learned plenty (it separates themes sharply:
cross-theme pairs sit near 0.38 while same-theme means sit near 0.90); the
link head learned the only thing the data let it learn, which was theme
membership, because 99.4 percent of its training negatives were cross-theme.
That is textbook shortcut learning. Bigger parameters would buy more of the
same shortcut until the pair distribution changes. What the parameters are
actually sufficient for, the thread relation, is genuinely untested, and
the cheap diagnostics in issue #82 question 1 (pre-sigmoid logit histograms,
saturation decomposition) are what separate capacity from distribution.

## The receipt that already names the mechanism

- Training distribution: 145,883 stitched pairs, of which 889 (0.6 percent)
  are same-theme-different-incident negatives. The head was never offered a
  within-theme boundary at scale, so it learned theme membership, which the
  exam then rewards at the theme axis and the hierarchy lane punished at the
  thread axis (25 to 41 percent of arbitrary same-theme pairs score exactly
  1.0).
- The SE retrain taught the same lesson from the negative side, measured
  2026-11-30 on this issue: training with head-unit-only near-topic
  negatives left deep units (comments, secondary answers) blind, 18.2
  percent of non-head cross-thread pairs scored >= 0.95 and chained into
  blobs, and uniform sampling over the real pair population fixed it (3.5
  percent). The negative pool must cover the population it claims to
  represent. Coverage is a sampling property, not a size property.

## What the literature says, verified this run

1. Shortcut learning is exactly this failure: decision rules that perform
   well on standard benchmarks but fail to transfer (Geirhos et al. 2020,
   arXiv:2004.07780). A theme-membership rule is high-F1 on a theme-structured
   exam and useless inside a theme. Shortcut removal is a training-distribution
   intervention (Ghosh et al. 2023, arXiv:2302.10289, remove shortcut
   features by fine-tuning against them, preserving accuracy).
2. Generality in embedding models is bought with pair diversity, and small
   encoders carry it fine. E5 (Wang et al. 2022, arXiv:2212.03533) gets
   cross-domain zero-shot strength from a large diverse weakly-supervised
   pair corpus (CCPairs), not from size; InstructOR (Su et al. 2022,
   arXiv:2212.09741) transfers to 66 unseen tasks from 330-task diverse
   training at small parameter count.
3. Size helps, but task-dependently and never as a fix for a biased pair
   diet. MTEB (Muennich et al. 2022, arXiv:2210.07316) finds no dominant
   embedding method across task types; size benefits reported in follow-up
   MTEB variants are consistent but modest and do not address shortcut
   distributions at all.

Applied here: the 22M base is a capable generalist carrier (it was pretrained
on massive pair corpora by its own pretraining, that is why cross-theme
separation is sharp). The coverage failure lives in the 145k-pair diet, and
the fix is diet, then capacity, in that order.

## The recipe fixes, in order

1. Negative population coverage (measured win already): uniform sampling of
   negatives over the real pair population, the SE lesson. Applied to v2:
   the exhaustive same-theme pools (~3.8M pairs per profile, ~28.7M on the SE
   side) are the population; the dose design is issue #82 question 3.
2. Theme diversity in the pair diet: train across many themes (the 146 SE
   themes are in hand) so that theme membership stops predicting the label.
   This forces the head to drop the shortcut the same way balanced
   same-theme negatives do, and it doubles as the zero-training-generalism
   route (see the companion note on generalism).
3. Capacity and loss shape, only after 1 and 2, and only if the #82 question
   1 diagnostics implicate them: pre-sigmoid logit histograms on the
   exhaustive pool decide whether exact-1.0 saturation is a sigmoid-clipping
   artifact (fix: loss shape or logit scaling, cheap) or genuine head
   capacity (fix: bigger head or a small encoder upgrade). Upgrading the
   encoder before reading the diagnostics buys parameters that relearn the
   same shortcut.

## What 22M is and is not sufficient for, stated honestly

Sufficient, with receipt: theme separation, pairwise link scoring at
minutes-scale over millions of pairs (about 600k pairs per 5 seconds), and
carrying a trained relation on top. Untested: the within-theme thread
relation at the gate 2 bar. If the diagnostics and the hard-negative dose
land within-theme F1 where the four-clause rule needs it, 22M is
demonstrably enough for the product. If they plateau, the honest next step
is one encoder size class up (still laptop-trainable), not a jump to a
large model.

## Connection to the ruled theme-discovery direction

The new ruled scope (derive themes from content, not a source taxonomy) is
the same recipe lesson at the theme level. Theme recovery is already
measured in the current score space (the blob behavior read differently:
the linker merges same-theme and never merges cross-theme, and the
agglomeration module is committed and tested). A theme-discovery pass can
run on the existing frozen-encoder score space with the existing module and
no new training, while thread-level linking remains the hard research
target. The two levels can share the score space if the shortcut is removed
from it; if not, separate heads, which is issue #82 question 5.

## The measurement that is nearly free

A held-out-theme protocol is the coverage receipt, and half of it exists:
university-campus is held out of the stitched training set. Gate 2 on
university-campus with the current W5-v5 (never trained on it) is a
one-run receipt of what coverage looks like today; the same protocol on
each v2 candidate, per theme, becomes the coverage gate for the recipe
fixes above.

## Devil's advocate

- The strongest counter to the recipe-not-size verdict is the untested one:
  if logit histograms show the head is not clipped but genuinely saturated
  on representation, capacity is implicated after all, and the argument
  order flips. That is why the diagnostics gate the conclusion.
- Theme diversity in the diet cuts both ways at gate 2: the AB3 warning (a
  text-hard negative dose bought gate-6 improvement with a gate-2 regression,
  0.7393 to 0.7016) says every distribution change must be re-measured
  against the binding gate, not assumed.

## Sources

- Geirhos et al. 2020, Shortcut learning in deep neural networks,
  arXiv:2004.07780
- Ghosh et al. 2023, Tackling shortcut learning in deep neural networks:
  an iterative approach with interpretable models, arXiv:2302.10289
- Wang et al. 2022, Text embeddings by weakly-supervised contrastive
  pre-training, arXiv:2212.03533
- Su et al. 2022, One embedder, any task, arXiv:2212.09741
- Muennighoff et al. 2022, MTEB, arXiv:2210.07316

AI disclosure: compiled with AI-assisted research tools; every source above
was fetched and verified from arXiv during this run on 2026-12-01.
