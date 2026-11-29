# Theme-hierarchy prior-art research: verified findings against the 2026-11-29 idea capture — 2026-11-29

This note answers the idea capture (2026-11-29-theme-hierarchy-idea-capture.md)
with verified primary-source research. Method: five search angles, 19 sources
fetched, 95 candidate claims extracted, the top 25 put through three-vote
adversarial verification; 24 survived, 1 was refuted, and the survivors merged
into the ten findings below. Every claim carries its primary source; the
confidence lines are the verification verdicts, not my judgment.

## 1. The core mechanism is strong, established prior art

Recursive embedding, clustering, and summarization into a bottom-up tree of
increasing abstraction is exactly RAPTOR (arXiv:2401.18059, ICLR 2024;
official implementation github.com/parthsarthi03/raptor): "recursively
embedding, clustering, and summarizing chunks of text ... a tree with
differing levels of summarization from the bottom up". GraphRAG
(arXiv:2404.16130) is the second canonical system: hierarchical Leiden
community detection that recurses "until reaching leaf communities that can
no longer be partitioned". The founder's proposed loop is not a novel bet;
it is the standard construction in this literature. (3-0 verified)

BERTopic is adjacent but mechanistically different: it builds its hierarchy
over topic-level c-TF-IDF vectors after a flat clustering (cosine distance
matrix plus scipy linkage, default Ward), not by recursive clustering of
document embeddings, and merge decisions there are manual human judgment
after inspecting the tree. (3-0 verified; maartengr.github.io/BERTopic
hierarchicaltopics docs)

## 2. The per-level relaxing thresholds are novel, not established

No surveyed system uses strict per-level cosine join thresholds (0.9, then
0.75, then 0.6). RAPTOR clusters UMAP-reduced embeddings with soft Gaussian
Mixture Models, a node joining every cluster whose posterior exceeds one
fixed 0.1 threshold applied identically at all levels, with cluster counts
chosen by BIC over k=1..49; cosine appears only as UMAP's reduction metric,
never as a join threshold. HippoRAG (arXiv:2405.14831) uses one global
similarity threshold (tau = 0.8) for synonym edges, not a per-level schedule.
So the idea capture's threshold ladder would be a novel composition of
standard parts. That is not a criticism; it means the scheme's value is
unproven and must be measured, which feeds the sequencing question in
section 5. (3-0 verified)

If the ladder is adopted, the scikit-learn mechanics carry a caveat:
`AgglomerativeClustering(distance_threshold=...)` enforces an XOR constraint
(theme count must be emergent, `n_clusters` must be None), and the strict
worst-case no-merge guarantee holds under complete linkage on cosine
distances; Ward rejects cosine, and average linkage thresholds the mean
pairwise distance rather than the worst case. (3-0 verified;
scikit-learn.org AgglomerativeClustering docs, empirically confirmed on
sklearn 1.8.0)

## 3. The blob failure is documented, and every established fix is a stop rule

BERTopic's docs warn that forced-count reduction "will merge topics
regardless of whether they are very similar. They are simply the most
similar out of all options", which is the same one-blob trajectory the repo
measured on the synthetic estate (287 joins, one theme node). The fixes in
the wild are all no-merge/stop mechanisms: BERTopic's HDBSCAN outliers
"prevent topics from being merged if no other topics are similar",
sklearn's `distance_threshold` ("clusters at or above the linkage distance
threshold are not merged"), and RAPTOR's node-count floor. The idea
capture's stop-when-a-level-merges-nothing rule is the right family.
(3-0 verified)

## 4. On the founder's "how many loops" question

The established pattern across all three systems is a user-configurable cap
plus a data-driven stop rule, with the data rule doing the real work:
RAPTOR's `num_layers` defaults to 5 and halts when a layer's node count falls
to `reduction_dimension + 1`; GraphRAG's hierarchical Leiden exposes only
`max_cluster_size` and no level count, depth arising purely from the graph;
BERTopic's docs explicitly advise deriving counts from data rather than
presetting them. So the founder's configurable loop count is supported, but
as a bound (a safety cap on spend and depth), never as the determinant: in
threshold-driven agglomeration the theme count per level is an emergent
output, and thresholds and counts cannot both be specified. A user-set loop
count that stops before the stop rule fires loses the top of the tree; one
that runs past it produces degenerate blob levels. Cap plus stop rule, with
the stop rule binding. (3-0 verified; the claim that RAPTOR's depth is not
user-configurable was refuted 1-2, the code shows the cap-plus-stop reading)

## 5. Hard negatives: strong direct evidence, one transfer caveat

ANCE (arXiv:2007.00808, ICLR 2021) is the controlled quantitative anchor:
the same BERT-Siamese retriever reaches MRR@10 0.330 on MS MARCO passage Dev
with negatives mined from a global ANN index, versus 0.261 random and 0.256
in-batch hardest; the diagnosis is that local negatives are trivially
separable, giving near-zero training loss and gradient norms orders of
magnitude smaller. Hierarchy-guided hard-sample mining specifically is
established in metric learning: Ge et al., "Deep Metric Learning with
Hierarchical Triplet Loss" (ECCV 2018, arXiv:1810.06951) recursively merges
neighboring classes into a tree and uses it to collect informative
triplets, explicitly framed as fixing "the main limitation of random
sampling", with reported 1-18% gains. DPR (arXiv:2004.04906) adds that a
single hard negative per question already moves a dual-encoder. (3-0
verified)

Caveats that matter for this lane: Ge et al.'s tree is over class labels in
vision, not document embeddings, so transfer to a compliance corpus is
plausible but unproven; ANCE's numbers are MS MARCO-specific with a BM25
warm-start; and the hard-negative literature's known false-negative problem
applies to tree adjacency too (siblings in a theme tree may actually be
relevant), so a similarity floor should gate sibling negatives. Musgrave et
al.'s "A Metric Learning Reality Check" (ICCV 2021) is the field-level
caution that sophisticated sampling sometimes fails to beat tuned random
baselines. None of this overturns the direction; it says the tree-adjacency
miner must be ablated, not assumed.

## 6. Graded subtree-depth labels: open, with near neighbors

No primary source trains an embedding on explicit depth-differentiated
labels and compares against binary link labels; this is an open empirical
question, and a small controlled ablation on the corpus would be a first
data point. The nearest neighbors: HGCLR (arXiv:2203.03825, ACL 2022) bakes
a label hierarchy into a BERT encoder via contrastive learning so the
hierarchy is not needed at inference; order-embeddings (arXiv:1511.06361)
supervise with directional partial-order relations rather than binary
labels; Poincaré embeddings (arXiv:1705.08039) recover hierarchy structure
from plain binary hypernymy edges plus geometric bias. These support "the
tree is a supervision signal" in general, not the depth-graded label claim
specifically. (Underlying claims 3-0 verified; the graded-labels inference
is an extrapolation)

## 7. The judge model and the sequencing question: no primary evidence either way

Neither angle 4 (judge necessity) nor angle 5 (benchmark-before-hierarchy)
has direct primary support in the verified set. What exists is adjacent
methodology: BEIR (arXiv:2104.08663) was built on the argument that
conclusions about retrieval quality require a standardized heterogeneous
benchmark before system claims; GraphRAG validates its communities with a
separate LLM-judge evaluation against a vector-RAG baseline on the same
corpora, i.e. clusters judged externally, not self-validated by structure;
ANCE shows iterative co-improvement of miner and model is sound, which weakly
supports interleaving construction with evaluation. None of these settles
the founder's question.

My reading for the founder's ruling, offered as judgment, not citation: the
research does not mandate benchmark-first, so the gate remains a founder
ruling rather than a literature requirement. But two verified findings
strengthen keeping the gate where the idea capture put it: the threshold
ladder is novel (section 2), so its value is exactly the kind of thing the
A/B exists to measure, and the W6 verdict already holds that threshold
recalibration is unfalsifiable on a one-theme corpus, so a heterogeneous
corpus is a prerequisite for the hierarchy lane regardless of order. The
gate is one kernel run at zero API spend; the hierarchy lane needs a
heterogeneous corpus anyway. Building the benchmark first costs little and
protects the claim; building the hierarchy first buys nothing the gate
would not. The one adjustment the research does suggest: the loop count
becomes a cap with the stop rule binding (section 4), and sibling negatives
get a similarity floor (section 5).

## 8. Open questions for the spec

1. Does grading labels by subtree depth measurably improve retrieval over
   binary link labels? No primary comparison exists; the corpus ablation
   would be the first data point.
2. Is a separate judge needed to validate theme clusters, or do hierarchy
   labels plus embedding coherence metrics suffice? No evidence in either
   direction; GraphRAG's external-judge pattern is the nearest precedent.
3. What is the false-negative rate when hard negatives come from tree
   adjacency, and does a similarity floor control it?
4. Which linkage rule carries the threshold ladder's strictness guarantee
   (complete vs average on cosine distances), and does that choice change
   the blob behavior the thresholds exist to prevent?

## 9. Source register (primary, defects corrected)

- RAPTOR: arxiv.org/abs/2401.18059; github.com/parthsarthi03/raptor (the
  "Parthsarhi/RAPTOR" and "sarthi-dev/raptor" URLs from raw claims 404)
- GraphRAG: arxiv.org/abs/2404.16130
- BERTopic: maartengr.github.io/BERTopic/getting_started/topicreduction/topicreduction.html
  (the topic_reduction URL 404s) and .../hierarchicaltopics/hierarchicaltopics.html
- scikit-learn: scikit-learn.org/stable/modules/generated/sklearn.cluster.AgglomerativeClustering.html
- ANCE: arxiv.org/abs/2007.00808
- Ge et al., hierarchical triplet loss: arxiv.org/abs/1810.06951, ECCV 2018
  (the CVPR 2020 CVF URL 404s), openaccess.thecvf.com/content_ECCV_2018/html/Ge_Deep_Metric_Learning_ECCV_2018_paper.html
- DPR: arxiv.org/abs/2004.04906
- Hard-negative survey (arXiv:2010.04592), HGCLR (arXiv:2203.03825),
  order-embeddings (arXiv:1511.06361), Poincaré embeddings
  (arXiv:1705.08039), HippoRAG (arXiv:2405.14831), BEIR (arXiv:2104.08663),
  LLM-judge agreement (arXiv:2306.05685)

All sources date 2018-2024 except BERTopic and sklearn, verified against
current master and docs as of 2026-11. Workflow stats: 5 angles, 19 sources,
95 claims extracted, 25 verified, 24 confirmed, 1 refuted, 10 findings after
synthesis, 101 agent calls, zero API spend.
