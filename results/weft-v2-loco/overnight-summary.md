# Weft v2 overnight summary (2026-12-04)

Status: in progress. This file is updated as each queued job finishes.

## 1. Leave-one-corpus-out folds

Each fold trains Weft v2 with one corpus removed from training and from threshold
selection, then scores the removed corpus. Frozen MiniLM is the baseline. The
"with it" column is the current Weft v2, which trained on all four corpora.

PR-AUC / max F1. Held-out corpus marked *.

| Fold (corpus removed) | Weft v2 on held-out corpus | Frozen MiniLM | Weft v2 with it trained |
| :--- | :--- | :--- | :--- |
| Stack Exchange | *0.616 / 0.585 | 0.731 / 0.650 | 0.783 / 0.695 |
| Synthetic estates | *0.260 / 0.373 | 0.315 / 0.445 | 0.842 / 0.772 |
| Enron | pending | | |
| Ubuntu IRC | pending | | |

Reading so far: on both finished folds, Weft v2 without the corpus scores below
frozen MiniLM on that corpus. The three "wins" in the original matrix came from
training on the same corpora, not from generalising to new ones.

SWE-bench (never trained on in any fold): Weft v2 stays at 0.587 to 0.646 PR-AUC
against MiniLM's 0.758 in every fold.

## 2. Canaries and overlap split

Pending: PAWS-X en, TwitterSemEval2015, and the low/medium/high surface-overlap
breakdown for the current Weft v2.

## 3. "Answers" training variants

Pending: variant A adds 3,400 Stack Exchange question-to-accepted-answer pairs;
variant B adds 4,763 SWE-bench train issue-to-patch pairs (Lite test repos
removed). Both are scored on SWE-bench Lite and the canaries.

## 4. Not done tonight

- GPU ring LoRA runs: the GPU is in use by the other agent's evaluation; the
  benchmark script now accepts the ring arms.
- Int4 export: deferred until the best variant is known.
- Paper text: numbers are still moving.
