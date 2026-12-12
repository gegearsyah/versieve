# Weft v2 zero-training generalism: can a linker score new data with no per-customer training (2026-12-01)

The honest headline up front: the literature says a zero-training generalist
linker is plausible, but not by keeping the current shape. Generality in text
pair models is bought with pair diversity in training, not with head capacity,
and the one route the receipts already kill is the lazy one (score new data
with raw embedding similarity). The cheapest first experiment needs no
training at all and can run today: point the existing SE-domain linker at the
synthetic estates, and the existing W5-v5 at the SE corpus, and read the
cross-domain gate 2 numbers. That is the zero-training baseline before anyone
designs a v2 for it.

This note answers the founder's 2026-12-01 question: v2 should theme-link and
reason over chunks without any per-customer training, because customers do
not have time to train recipes. The 2026-11-30 scope note on this issue says
per-domain training stays part of the product design; this note researches the
upgrade path away from that, with per-domain training demoted to fallback.

## What the literature establishes

Each strand verified against its source during this run.

1. Generalization comes from pair diversity at scale, not from head capacity.
   E5 (Wang et al. 2022, arXiv:2212.03533) reaches cross-task and cross-domain
   zero-shot strength by contrastive training over CCPairs, a large curated
   web text-pair corpus built with weak supervision, and is the first model
   to beat BM25 on BEIR without labeled data. No task-specific head carries
   the generality; the pair diet does.
2. One model can serve unseen tasks zero-shot if the task is stated in the
   input. InstructOR (Su et al. 2022, arXiv:2212.09741) trains one embedding
   model on 330 tasks with task instructions, then transfers to 66 unseen
   tasks zero-shot, with a 3.4 percent average gain over prior best at
   smaller parameter count. Task conditioning, not retraining, is the
   mechanism that lets one artifact serve new jobs.
3. Zero-shot relation judgment is possible via entailment framing.
   Yin, Hay and Roth (2019, arXiv:1909.00161) formalize zero-shot
   classification of fully unseen label sets as textual entailment, the same
   shape as asking does this chunk belong with that chunk about an incident
   neither model was trained on.
4. The honest limit: universal zero-shot transfer is unresolved. MTEB
   (Muennich et al. 2022, arXiv:2210.07316) evaluates 33 embedding models
   over 58 datasets and finds no single method dominates across task types.
   A zero-training linker will lose something against a domain-trained one;
   the product question is how much, and gate 2 measures it.
5. If zero-training fails, the fallback shrinks the training, not the
   ambition. SetFit (Tunstall et al. 2022, arXiv:2209.11055) reaches
   competitive accuracy by contrastively fine-tuning the Sentence Transformer
   body on a handful of pairs, training an order of magnitude faster than
   prompt-based PEFT, with no large task head. The one-hour recipe becomes a
   minutes-long one before anyone abandons it.

## What the receipts already rule out

Raw embedding similarity as the linker is dead by measurement, three ways:
top-K cosine plus BM25 prefitters covered only about 10 percent of
same-thread positives (the corpus is paraphrase-hard, positives are theme
peers, not near neighbors); the similarity-gate signature (a scorer tracking
frozen cosine) is a recorded failure mode meaning surface similarity, not
the thread relation; and the AB lane showed the teacher-free similarity
route loses gate 2. So zero-training generalism must live in a learned
relation, not in the off-the-shelf similarity of a general encoder.

Also measured and relevant: the current shape is a frozen MiniLM base (a
generalist pretrained on massive pair corpora) plus an MLP link head trained
on 145,883 pairs from four themes. The base is not the specialization
problem; the head is. Any v2 that keeps a narrow trained head keeps the
per-domain training bill.

## Design routes, ranked

- R1, train-once generalist (primary). Train the v2 relation once on many
  public thread corpora with diverse themes, so same-thread is learned as a
  theme-independent relation. The SE corpus alone carries 146 tag themes of
  thread ground truth; the W5-v5 recipe already retrained on it in one GPU
  hour, so a many-theme training corpus is a compilation problem, not a new
  instrument. New customer data then needs zero training.
- R2, instruction-conditioned relation (upgrade on R1). Add task-instruction
  conditioning, InstructOR style: the score is conditioned on the linking
  task text, which is the mechanism behind the 66-unseen-task zero-shot
  transfer. Same training budget as R1, more graceful degradation on
  out-of-distribution data.
- R3, LLM-judge, zero training entirely (the ceiling probe). A prompted
  local judge (Qwen class) or the pre-authorized diagnostic Mistral pass
  scores pairs with no training whatsoever. Too slow for the exhaustive
  same-theme pool (the 22M encoder does about 600k pairs per 5 seconds; a
  7B judge is two orders of magnitude slower), so it ships as the second
  stage of the nominate-and-verify pattern the glue design already uses: a
  generalist encoder nominates candidates, the judge verifies.
- R4, minutes-not-hours fallback (SetFit shape). If gate 2 says zero-training
  costs too much, per-customer training shrinks to a few-shot contrastive
  pass over a handful of pairs, keeping the 1-hour full recipe for customers
  who want the last point of F1.

## The binding test and the zero-training receipt

Any route faces the frozen four-clause win rule with gate 2 heldout raw F1
greater than 0.8361. A zero-training generalist is credited only by clearing
gate 2 on a domain it never trained on. Concretely: train on SE (and/or three
estates), gate on the other side. University-campus is already held out of
the stitched set, so a held-out-theme gate is partly built.

The first experiment costs nothing in training, because both instruments
already exist: run the SE-domain linker on the synthetic estates' gate 2 and
W5-v5 on the SE gate 2, today, hash-verified. Two numbers immediately set the
cross-domain zero-shot baseline, before any v2 design choice is made. If
those numbers land far below the stitched references, the honest reading is
that domain shift is real and R1 must be trained on a diverse diet to close
it; if they land near the references, the zero-training case is already
stronger than expected.

## Devil's advocate

- MTEB's finding cuts both ways: if no embedding method dominates task
  types, no single generalist linker should be expected to dominate domains.
  Gate 2 exists precisely because transfer claims need receipts.
- The exhaustive scoring cost is a hidden product constraint: any zero
  training route that replaces the 22M encoder with a slower scorer breaks
  the minutes-scale exhaustive coverage the assembly lane depends on. The
  encoder stays fast; the judge only verifies.
- The 2026-11-30 note called per-domain training settled product design. This
  note supersedes it at the founder's 2026-12-01 ruling, but the receipts
  behind that note (the SE retrain took 1 GPU hour and works) are the
  fallback evidence, not waste.

## Sources

- Wang et al. 2022, Text embeddings by weakly-supervised contrastive
  pre-training, arXiv:2212.03533
- Su et al. 2022, One embedder, any task: instruction-finetuned text
  embeddings, arXiv:2212.09741
- Yin, Hay and Roth 2019, Benchmarking zero-shot text classification:
  datasets, evaluation and entailment approach, arXiv:1909.00161
- Muennighoff et al. 2022, MTEB: Massive text embedding benchmark,
  arXiv:2210.07316
- Tunstall et al. 2022, Efficient few-shot learning without prompts,
  arXiv:2209.11055

AI disclosure: compiled with AI-assisted research tools; every source above
was fetched and verified from arXiv during this run on 2026-12-01.
