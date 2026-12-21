# Weft v2 overnight summary (2026-12-04)

Status: the overnight queue finished at 05:32. Two items did not run: the Enron
scoring step (out of memory at start, model is saved) and the Ubuntu IRC fold
(never started after that crash). The memory watchdog was stopped by Claude Code
during the night and stayed off for the rest of the queue.

## 1. Leave-one-corpus-out folds

Each fold trains Weft v2 with one corpus removed from training and from threshold
selection, then scores the removed corpus. Frozen MiniLM is the baseline. The
"with it" column is the current Weft v2, which trained on all four corpora.

PR-AUC / max F1. Held-out corpus marked *.

| Fold (corpus removed) | Weft v2 on held-out corpus | Frozen MiniLM | Weft v2 with it trained |
| :--- | :--- | :--- | :--- |
| Stack Exchange | *0.616 / 0.585 | 0.731 / 0.650 | 0.783 / 0.695 |
| Synthetic estates | *0.260 / 0.373 | 0.315 / 0.445 | 0.842 / 0.772 |
| Enron | trained, not scored | | |
| Ubuntu IRC | not run | | |

Reading so far: on both finished folds, Weft v2 without the corpus scores below
frozen MiniLM on that corpus. The three "wins" in the original matrix came from
training on the same corpora, not from generalising to new ones.

SWE-bench (never trained on in any fold): Weft v2 stays at 0.587 to 0.646 PR-AUC
against MiniLM's 0.758 in every fold.

## 2. Locked canaries and overlap split

PAWS-X en and TwitterSemEval2015 were never used for training or threshold
selection in any variant. PR-AUC:

| Model | PAWS-X en | Twitter SemEval 2015 |
| :--- | :--- | :--- |
| Frozen MiniLM | 0.591 | 0.679 |
| BM25 | 0.459 | 0.566 |
| Weft v2 (current) | 0.443 | 0.370 |
| Weft v2 + SE answers | 0.441 | 0.397 |
| Weft v2 + SE answers + SWE-bench train | 0.446 | 0.371 |

Weft v2 is below frozen MiniLM on both canaries, and below BM25 on PAWS-X.

Low-overlap pairs on SWE-bench (surface cosine below 0.20, 23 positives of 312):
Weft v2 scores 0.121 PR-AUC, MiniLM 0.141, base rate 0.074. Neither model links
pairs that share almost no wording.

## 3. "Answers" training variants

Variant A adds 3,400 Stack Exchange question-to-accepted-answer pairs. Variant B
adds those plus 4,763 SWE-bench train issue-to-patch pairs (all 12 Lite test
repositories removed; 35 repositories remain). PR-AUC:

| Test set | Frozen MiniLM | Weft v2 | A: + SE answers | B: + SE answers + SWE-bench train |
| :--- | :--- | :--- | :--- | :--- |
| Synthetic estates (trained) | 0.315 | 0.842 | 0.820 | 0.822 |
| Stack Exchange (trained) | 0.731 | 0.783 | 0.770 | 0.758 |
| Ubuntu IRC (trained) | 0.685 | 0.748 | 0.728 | 0.714 |
| SWE-bench Lite (unseen repositories) | 0.758 | 0.623 | 0.579 | 0.729 |
| PAWS-X en (locked) | 0.591 | 0.443 | 0.441 | 0.446 |
| Twitter SemEval 2015 (locked) | 0.679 | 0.370 | 0.397 | 0.371 |

Reading:

- A does not help. Three thousand answer pairs are too few against 508,968
  thread pairs, and they cost a little on every training corpus.
- B lifts SWE-bench from 0.623 to 0.729, still short of MiniLM's 0.758. The lift
  is in the medium and high overlap buckets (0.276 to 0.419 and 0.777 to 0.848).
  The low-overlap bucket stays at 0.124 against MiniLM's 0.141.
- B did not train on any SWE-bench Lite repository, but it did train on the same
  kind of pair (GitHub issue to patch). It is evidence that the linker can learn
  a relation when shown it, not evidence that it generalises to a new relation.
- B is lower on the training corpora (estates 0.842 to 0.822, Stack Exchange
  0.783 to 0.758) and flat on both locked canaries.

## 4. Not done

- Enron fold scoring: model saved in `models/weft-v2-loco/enron-edrm`, needs a
  matrix run with `--enron-eval`.
- Ubuntu IRC fold: not trained.
- GPU ring LoRA runs: left to the other agent; the benchmark script accepts the
  ring arms.
- Int4 export: deferred; no variant beats frozen MiniLM on the locked canaries.
- Paper text: the generalist claim is not supported by these numbers.
