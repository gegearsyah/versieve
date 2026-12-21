import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';

// Mechanical claim & style audit for paper/versieve-knowledge-as-a-ring.tex.
// Verifies every traced numerical claim against its JSON receipt on disk,
// computes SHA-256 digests of every traced receipt, and sweeps the manuscript
// source for banned hype literals and em-dashes. Fails closed with exit code 1
// on any mismatch or banned hit.

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const DEFAULT_TEX = path.join(ROOT, 'paper', 'versieve-knowledge-as-a-ring.tex');
const DEFAULT_LEDGER = path.join(ROOT, 'results', 'weft-kaar-claim-audit.json');

function die(code, detail) {
  console.error(`${code}: ${detail}`);
  process.exit(1);
}

const BANNED = [
  { token: 'mathematically grounded', re: /mathematically\s+grounded/i },
  { token: 'eliminates', re: /eliminates/i },
  { token: 'identity-removed', re: /identity-removed/i },
  { token: 'perceive everything', re: /perceive\s+everything/i },
  { token: 'atomic knowledge', re: /atomic\s+knowledge/i },
  { token: 'standalone-first', re: /\bfirst\b/i },
  { token: 'unicode-em-dash', re: /\u2014/ },
  { token: 'latex-em-dash', re: /---/ },
];

const CLAIMS = [
  {
    id: 'KAAR-01',
    statement: 'Estates exhaustive saturation: 11,496,197 pairs, 252,830 positives, 11,243,367 negatives, 3,987,575 scoring 1.0 (35.5 percent)',
    source: 'results/weft-v2-saturation-diagnosis/receipt.json',
    tokens: ['11496197', '252830', '11243367', '3987575', '35.5%'],
  },
  {
    id: 'KAAR-02',
    statement: 'Reading A boundary: 889 curated negatives (0.22 percent >= 0.95, 26.3 percent >= 0.50) vs 11,242,065 unseen negatives (76.7 percent >= 0.95, 92.3 percent >= 0.50)',
    source: 'results/weft-v2-saturation-diagnosis/receipt.json',
    tokens: ['889', '0.22%', '26.3%', '11242065', '76.7%', '92.3%'],
  },
  {
    id: 'KAAR-03',
    statement: 'Forum specialist SE2 exhaustive diagnosis: 35,657,368 pairs, mean negative score 0.121',
    source: 'results/weft-v2-saturation-diagnosis/receipt.json',
    tokens: ['35657368', '0.121'],
  },
  {
    id: 'KAAR-04',
    statement: 'Zero-shot matrix MiniLM-L6 PR-AUC: Estates 0.315, SE 0.731, IRC 0.685, SWE-bench 0.758',
    source: 'results/weft-v2-zeroshot-matrix/receipt.json',
    tokens: ['0.315', '0.731', '0.685', '0.758'],
  },
  {
    id: 'KAAR-05',
    statement: 'Zero-shot matrix BM25 PR-AUC: Estates 0.220, SE 0.564, IRC 0.687, SWE-bench 0.720',
    source: 'results/weft-v2-zeroshot-matrix/receipt.json',
    tokens: ['0.220', '0.564', '0.687', '0.720'],
  },
  {
    id: 'KAAR-06',
    statement: 'Single-corpus specialist cross-domain PR-AUC: W5-v5 0.888 Estates and 0.313 SE; SE2 0.263 Estates and 0.772 SE',
    source: 'results/weft-v2-zeroshot-matrix/receipt.json',
    tokens: ['0.888', '0.313', '0.263', '0.772'],
  },
  {
    id: 'KAAR-07',
    statement: 'Weft v2 generalist training: 508,968 pairs, 231,950 unique texts, 12 epochs in 926.1 s on CPU, validation F1 0.829 at threshold 0.509',
    source: 'results/weft-v2-generalist-training/receipt.json',
    tokens: ['508968', '231950', '12', '926.1', '0.829', '0.509'],
  },
  {
    id: 'KAAR-08',
    statement: 'Weft-6R primary training and int4 ONNX export: 158,786 train pairs, 5,959 val pairs, 1024.4 s, 20,138,773 bytes, max float-vs-int4 diff 0.0412',
    source: 'results/weft-6r/primary-training.json',
    tokens: ['158786', '5959', '1024.4', '20138773', '0.0412'],
  },
  {
    id: 'KAAR-09',
    statement: 'Weft-6R primary matrix PR-AUC: Estates 0.923, SE 0.827, IRC 0.792, Enron 0.929, MuSiQue 0.928, SWE-bench 0.625, PAWS-X 0.476, Twitter 0.598',
    source: 'results/weft-6r/primary-matrix.json',
    tokens: ['0.923', '0.827', '0.792', '0.929', '0.928', '0.625', '0.476', '0.598'],
  },
  {
    id: 'KAAR-10',
    statement: 'Weft-6R with SWE-bench basis training: 173,036 train pairs including 14,250 issue-to-patch pairs',
    source: 'results/weft-6r/with-swebench-training.json',
    tokens: ['173036', '14250'],
  },
  {
    id: 'KAAR-11',
    statement: 'Weft-6R with SWE-bench basis matrix PR-AUC: SWE-bench 0.8522, Estates 0.9224, SE 0.8273, IRC 0.7945, Enron 0.9329, PAWS-X 0.4721, Twitter 0.5855',
    source: 'results/weft-6r/with-swebench-matrix.json',
    tokens: ['0.8522', '0.9224', '0.8273', '0.7945', '0.9329', '0.4721', '0.5855'],
  },
  {
    id: 'KAAR-12',
    statement: 'Weft-6R LOCO no-SE reference PR-AUC: 0.466 on SE, 0.911 on Estates, 0.813 on IRC',
    source: 'results/weft-6r/loco-no-se-matrix.json',
    tokens: ['0.466', '0.911', '0.813'],
  },
  {
    id: 'KAAR-13',
    statement: 'Weft-6R LOCO no-Estates PR-AUC: 0.243 on Estates, 0.827 on SE, 0.806 on IRC',
    source: 'results/weft-6r/loco-no-estates-matrix.json',
    tokens: ['0.243', '0.827', '0.806'],
  },
  {
    id: 'KAAR-14',
    statement: 'Weft-6R 1-epoch 3-seed weight soup PR-AUC: 0.607 on SE, 0.679 on Estates, 0.719 on SWE-bench',
    source: 'results/weft-6r-ood/ep1-soup3-matrix.json',
    tokens: ['0.607', '0.679', '0.719'],
  },
  {
    id: 'KAAR-15',
    statement: 'Weft-6R quarter-epoch LOCO PR-AUC: 0.612 on SE, 0.588 on Estates, 0.699 on SWE-bench',
    source: 'results/weft-6r-ood/c1-quarter-se-matrix.json',
    tokens: ['0.612', '0.588', '0.699'],
  },
  {
    id: 'KAAR-16',
    statement: 'Weft-6R weight interpolation w=0.25 PR-AUC: 0.628 on SE, 0.698 on Estates, 0.712 on SWE-bench',
    source: 'results/weft-6r-ood/interp-seed-soup-a25-matrix.json',
    tokens: ['0.628', '0.698', '0.712'],
  },
  {
    id: 'KAAR-17',
    statement: 'Larger backbone mpnet-base 1-epoch LOCO PR-AUC: untrained 0.735 vs trained 0.419 on SE',
    source: 'results/weft-6r-ood/mpnet-ep1-matrix.json',
    tokens: ['0.735', '0.419'],
  },
  {
    id: 'KAAR-18',
    statement: 'Larger backbone MiniLM-L12 1-epoch LOCO PR-AUC: untrained 0.740 vs trained 0.422 on SE',
    source: 'results/weft-6r-ood/l12-ep1-matrix.json',
    tokens: ['0.740', '0.422'],
  },
  {
    id: 'KAAR-19',
    statement: 'Untrained gte-modernbert-base fold PR-AUC: 0.803 on SE and 0.314 on Estates',
    source: 'results/weft-6r-ood/encoder-swap-folds-gte-receipt.json',
    tokens: ['0.803', '0.314'],
  },
  {
    id: 'KAAR-20',
    statement: 'Untrained gte-modernbert-base canary PR-AUC: 0.622 on PAWS-X and 0.771 on Twitter',
    source: 'results/weft-6r-ood/encoder-swap-receipt.json',
    tokens: ['0.622', '0.771'],
  },
  {
    id: 'KAAR-21',
    statement: 'Label-free gates receipt: combined max/mean scores 0.510, 0.610, 0.677, 0.667',
    source: 'results/weft-6r-ood/gates-receipt.json',
    tokens: ['0.510', '0.610', '0.677', '0.667'],
  },
  {
    id: 'KAAR-22',
    statement: 'CQADupStack overlap split: 3,286 Low Q1 queries, untrained encoder 0.1435 Low Q1, 0.5206 High H2, 0.3709 All',
    source: 'results/weft-counterpart-bench-overlap/overlap-receipt.json',
    extraSources: ['results/weft-counterpart-bench-overlap/receipt.json'],
    tokens: ['3286', '0.1435', '0.5206', '0.3709'],
  },
  {
    id: 'KAAR-23',
    statement: 'Low-overlap-only diet counterpart bench: 0.3810 overall SE mix',
    source: 'results/weft-counterpart-bench-lowov/receipt.json',
    tokens: ['0.3810'],
  },
  {
    id: 'KAAR-24',
    statement: 'MuSiQue Wikipedia zero-training entity graph: 21,100 passages, 6,404 queries, encoder AP 0.0551 and Recall@100 38.98 percent vs entity graph AP 0.1040 and Recall@100 62.65 percent, mix AP 0.0680',
    source: 'results/weft-entity-judge-bench/receipt-musique-entity.json',
    tokens: ['21100', '6404', '0.0551', '38.98%', '0.1040', '62.65%', '0.0680'],
  },
  {
    id: 'KAAR-25',
    statement: 'MuSiQue Wikipedia entity graph + linked names: AP 0.1065',
    source: 'results/weft-entity-judge-bench/receipt-musique-nn.json',
    tokens: ['0.1065'],
  },
  {
    id: 'KAAR-26',
    statement: 'MuSiQue Wikipedia paired entity-vs-encoder check: +0.0489 mean gain, CI 0.0456 to 0.0521, 3,852 wins vs 1,439 losses',
    source: 'results/weft-entity-judge-bench/paired-receipt-musique-entity_graph.json',
    tokens: ['0.0489', '0.0456', '0.0521', '3852', '1439'],
  },
  {
    id: 'KAAR-27',
    statement: 'Ring-closure hierarchy on SE (7,447 units): complete linkage 0.335, strict-latch 0.317, single linkage 0.053',
    source: 'results/weft-v2-ring-closure-hierarchy/receipt.json',
    tokens: ['7447', '0.335', '0.317', '0.053'],
  },
  {
    id: 'KAAR-28',
    statement: 'SE concentric ring assembly and erasure: 66,959 units, 9,681 center and 9,660 edge docs, 17,564 of 17,653 (99.5 percent) author-disjoint shells, 12 trials mean 178.0 ms, min unchanged 97.8 percent',
    source: 'results/weft-se-ring-assembly-sqa/receipt.json',
    tokens: ['66959', '9681', '9660', '17564', '17653', '99.5%', '12', '178.0', '97.8%'],
  },
  {
    id: 'KAAR-29',
    statement: 'Quranic symmetry probe: 854 links, 380 long-range, Sura 2 ranks 73 and 80 of 105 (p 0.695 and 0.762), Throne Verse rank 3 of 105 (p 0.029)',
    source: 'results/weft-v2-quran-symmetry-probe/receipt.json',
    tokens: ['854', '380', '73', '80', '105', '0.695', '0.762', '3', '0.029'],
  },
  {
    id: 'KAAR-30',
    statement: 'Quranic encoder re-probe: Throne Verse rank 1 of 105 (p 0.0095), Sura 2 rank 13 of 105 (p 0.124)',
    source: 'results/weft-quran-symmetry-probe-encoders/receipt.json',
    tokens: ['1', '105', '0.0095', '13', '0.124'],
  },
  {
    id: 'KAAR-31',
    statement: 'Mirror-latch retrieval at k=4: SE (865 queries) gold 91.4 percent, predicted 58.5 percent, window 73.9 percent, BM25 48.4 percent; IRC (296 queries) gold 98.0 percent, predicted 9.8 percent, window 5.1 percent, BM25 3.4 percent',
    source: 'results/weft-v2-ring-retrieval-bench/receipt.json',
    tokens: ['865', '91.4%', '58.5%', '73.9%', '48.4%', '296', '98.0%', '9.8%', '5.1%', '3.4%'],
  },
  {
    id: 'KAAR-32',
    statement: 'Ring order and layout ablations: chronological cache 5.18 percent vs center 5.16 percent; leading-pivot recall 0.8682 SE and 0.2669 IRC',
    source: 'results/weft-se-ring-order-ablation/layout-variants-receipt.json',
    extraSources: ['results/weft-se-ring-order-ablation/receipt.json'],
    tokens: ['5.18%', '5.16%', '0.8682', '0.2669'],
  },
  {
    id: 'KAAR-33',
    statement: 'Prefix-cache and MuSiQue multi-hop walk: center LRU 5.16 percent vs flat 0.34 percent; MuSiQue 2,417 questions all-hops@10 62.0 percent vs 37.7 percent BM25, 4-hop (405 questions) 42.0 percent vs 15.1 percent, hop-stream cache 63.8 percent vs 14.0 percent',
    source: 'results/weft-v2-prefix-cache-bench/receipt.json',
    tokens: ['5.16%', '0.34%', '2417', '62.0%', '37.7%', '405', '42.0%', '15.1%', '63.8%', '14.0%'],
  },
  {
    id: 'KAAR-34',
    statement: 'Six-arm LoRA bootstrap stats (1,854 questions): Qwen2.5-1.5B 0.2254, 0.2134, 0.2110; LFM3-1.7B 0.2288, 0.2227, 0.2191; pHolm 0.0006',
    source: 'results/weft-v2-ring-lora-stats/receipt.json',
    tokens: ['1854', '0.2254', '0.2134', '0.2110', '0.2288', '0.2227', '0.2191', '0.0006'],
  },
  {
    id: 'KAAR-35',
    statement: 'Dual-Substrate v2 on MuSiQue Wikipedia (21,100 passages, 6,404 queries): AP@100 0.1110 vs 0.0551 MiniLM, Recall@100 68.42 percent vs 38.98 percent, Low Q1 0.0408, High H2 0.1650, paired delta +0.05589 [0.05323, 0.05866], 4,515 wins vs 855 losses',
    source: 'results/weft-dual-judge-bench/receipt-musique.json',
    extraSources: [
      'results/weft-dual-judge-bench/overlap-receipt-musique.json',
      'results/weft-dual-judge-bench/paired-receipt-musique-dual_substrate_v2.json',
    ],
    tokens: ['21100', '6404', '0.1110', '0.0551', '68.42%', '38.98%', '0.0408', '0.1650', '0.05589', '0.05323', '0.05866', '4515', '855'],
  },
  {
    id: 'KAAR-36',
    statement: 'Dual-Substrate v2 on CQADupStack (13,145 queries): anchor coverage 98.59 percent (12,960 queries), AP@100 0.3737 vs 0.3709, Low Q1 0.1466, High H2 0.5242, paired delta +0.00318 [0.00208, 0.00430]',
    source: 'results/weft-dual-judge-bench/receipt-cqadupstack.json',
    extraSources: [
      'results/weft-dual-judge-bench/overlap-receipt-cqadupstack.json',
      'results/weft-dual-judge-bench/paired-receipt-cqadupstack-dual_substrate_v2.json',
      'results/weft-dual-judge-bench/paired-receipt-cqadupstack-dual_substrate_v2-overlap0.25.json',
    ],
    tokens: ['13145', '0.3737', '0.3709', '0.1466', '0.5242', '0.00318', '0.00208', '0.00430', '0.00264'],
  },
  {
    id: 'KAAR-37',
    statement: 'Enterprise multi-format Dual-Substrate PR-AUC: Estates v5 0.3605 vs 0.3155 (Low-Ov 0.4849 vs 0.4229), ModernBERT 0.3523 vs 0.3057; Enron EDRM 0.8522 vs 0.2213 (MiniLM) and 0.9010 vs 0.2547 (ModernBERT)',
    source: 'results/weft-enterprise-judge-bench/receipt.json',
    tokens: ['0.3605', '0.3155', '0.4849', '0.4229', '0.3523', '0.3057', '0.8522', '0.2213', '0.9010', '0.2547'],
  },
  {
    id: 'KAAR-38',
    statement: 'Quantized Stage 1 frozen encoder int4 ONNX artifact: 24,522,422 bytes (within 30,000,000 byte cap), 5,477,578 headroom, mean row cosine parity 0.966',
    source: 'results/weft-v2-encoder-onnx/receipt.json',
    tokens: ['24522422', '30000000', '0.966'],
  },
  {
    id: 'KAAR-39',
    statement: 'Weft-CrossSource-RingBench v1 SWE-bench Lite (12 unseen repos, 900 pairs): Dual-Substrate 0.8407 PR-AUC (0.8396 low-overlap) vs 0.7989 frozen cosine and 0.6955 BM25; Slice S4 lexical traps 1.88 percent FMR vs 93.76 percent naive cosine',
    source: 'results/weft-crosssource-ringbench/receipt.json',
    tokens: ['0.8407', '0.8396', '0.7989', '0.6955', '1.88%', '93.76%', '0.73%', '98.90%'],
  },
  {
    id: 'KAAR-40',
    statement: 'Pivot-Witnessed Concentric Closure vs Semantic Passage Chunking: Ubuntu IRC Closing-Fix@4 0.2568 (0.2339 low-ov, 0.2939 @6) vs 0.2196 strict-latch, 0.0608 semantic-chunked, 0.0338 Okapi BM25; Stack Exchange 0.9249 vs 0.7399 semantic-chunked, 0.4821 BM25',
    source: 'results/weft-pivot-closure-bench/receipt.json',
    tokens: ['0.2568', '0.2339', '0.2939', '0.2196', '0.0608', '0.0338', '0.9249', '0.7399', '0.4821', '0.0188'],
  },
  {
    id: 'KAAR-41',
    statement: 'Encoder-agnostic Open-Pool (21,100 passages, 2,417 questions) Dual-Substrate Ring Walk: Okapi BM25 0.1324->0.2482, TF-IDF 0.0803->0.1593, MiniLM 0.1758->0.2764, Sem-Chunk 0.1452->0.2387, ModernBERT 0.2499->0.3376, BGE-large 0.2813->0.3364',
    source: 'results/weft-openpool-ringwalk-bench/receipt.json',
    tokens: ['21100', '2417', '0.1324', '0.2482', '0.0803', '0.1593', '0.1758', '0.2764', '0.1452', '0.2387', '0.2499', '0.3376', '0.2813', '0.3364'],
  },
  {
    id: 'KAAR-42',
    statement: 'Open-Pool 9,998-para continuity split (0.2940 MiniLM, 0.3520 ModernBERT) and Closed 20-para pool Dual-Substrate Ring Walk: Okapi BM25 0.4137->0.7671, TF-IDF 0.3769->0.7691, MiniLM 0.5515->0.8130, ModernBERT 0.6359->0.8564, BGE-large 0.7228->0.8589 (4-hop 0.6988)',
    source: 'results/weft-openpool-ringwalk-bench/receipt.json',
    tokens: ['9998', '0.2940', '0.3520', '0.4137', '0.7671', '0.3769', '0.7691', '0.5515', '0.8130', '0.6359', '0.8564', '0.7228', '0.8589', '0.6988'],
  },
  {
    id: 'KAAR-43',
    statement: 'Weft-Lifecycle-Bench v1 Concentric Ring mutable lifecycle: 0.62 ms surgical withdrawal, 0.0 percent leak, 99.33 percent SE and 99.32 percent Estates warm RadixAttention KV survival, 31.37 percent vs 1.96 percent BM25 Estates compliance recall@4',
    source: 'results/weft-lifecycle-bench/receipt.json',
    tokens: ['0.62', '99.33%', '99.32%', '0.3137', '0.0196', '5.19%'],
  },
  {
    id: 'KAAR-44',
    statement: 'Weft-Lifecycle-Bench v1 competing paradigms: RAPTOR leaf-delete ghost leakage 83.3 percent SE and 100.0 percent Estates (248,376.6 est. tokens cascade rebuild, 96.80 percent Estates KV survival); Parametric LoRA memorization gap +0.4419 bpt [0.0892, 0.7931] on qwen15-ring-edge and +0.3084 bpt on qwen15-weft',
    source: 'results/weft-lifecycle-bench/receipt.json',
    tokens: ['83.3%', '100.0%', '248376.6', '96.80%', '0.4419', '0.0892', '0.7931', '0.3084', '14269.6'],
  },
  {
    id: 'KAAR-45',
    statement: 'Completed ring-ordered LoRA benchmark receipts on disk: qwen15-ring-edge 0.226580, qwen15-ring-center 0.220648, lfm3-ring-center 0.221281, lfm3-ring-edge 0.223034',
    source: 'results/weft-se-bench-sqa/qwen15-ring-edge/benchmark-receipt.json',
    extraSources: [
      'results/weft-se-bench-sqa/qwen15-ring-center/benchmark-receipt.json',
      'results/weft-se-bench-sqa/lfm3-ring-center/benchmark-receipt.json',
      'results/weft-se-bench-sqa/lfm3-ring-edge/benchmark-receipt.json',
    ],
    tokens: ['0.226580', '0.220648', '0.221281', '0.223034'],
  },
  {
    id: 'KAAR-46',
    statement: 'MuSiQue answer accuracy, 2,417 questions, k=3, fixed Qwen2.5-1.5B-Instruct reader: exact match ring walk 0.134878 vs flat cosine 0.105503, paired delta +0.029375 [0.017377, 0.041787]; token F1 0.21085 vs 0.184378; answer in context 0.395118 vs 0.340091; per hop exact match 2-hop 0.182907 vs 0.120607, 3-hop 0.101316 vs 0.101316, 4-hop 0.049383 vs 0.066667',
    source: 'results/weft-public-multihop-bench/receipt-musique-answer-q2417.json',
    extraSources: [
      'results/weft-public-multihop-bench/per-hop-musique-answer-q2417.json',
    ],
    tokens: ['2417', '0.134878', '0.105503', '0.029375', '0.017377', '0.041787', '0.21085', '0.184378', '0.395118', '0.340091', '421.05', '400.21', '1252', '760', '405', '0.182907', '0.120607', '0.101316', '0.049383', '0.066667', '0.0623', '0.042332', '0.08147', '0.017284', '0.037037', '0.002469'],
  },
  {
    id: 'KAAR-47',
    statement: 'Closure constants and document-corpus boundary: earlier ring retrieval receipt clusters at tau_pivot 0.55, tau_latch 0.25 (Stack Exchange) and 0.65, 0.35 (Ubuntu IRC); 510-contract run: strict ring arms recall@4 0.157166 vs flat cosine 0.284591, strict-plus-links minus strict-only 0.0 [0.0, 0.0]',
    source: 'results/weft-v2-ring-retrieval-bench/receipt.json',
    extraSources: [
      'results/weft-structure-link-closure-bench/receipt.json',
    ],
    tokens: ['0.25', '0.55', '0.35', '0.65', '510', '0.157166', '0.284591', '2139', '22914'],
  },
  {
    id: 'KAAR-48',
    statement: 'Ring order against plain packing on identical automatic clusters: Ubuntu IRC (296 queries, 248 low-overlap) closing fix@4 center 0.256757 vs pivot_first 0.114865, chronological 0.10473, random 0.239865/0.155405/0.206081, fix@6 0.293919 vs 0.182432, 0.179054, 0.290541/0.260135/0.27027, low-overlap fix@4 0.233871 vs 0.084677/0.096774/0.21371/0.129032/0.177419, complete-pair fix@4 0.131757 vs 0.081081/0.077703/0.094595/0.087838/0.094595; Stack Exchange (865 queries) any-answer@4 0.924855 vs 0.726012, 0.885549, 0.804624/0.877457/0.810405, any-answer@6 0.936416 vs 0.904046, 0.937572, 0.922543/0.936416/0.923699, best-answer@4 0.871676 vs 0.613873, 0.839306, 0.695954/0.828902/0.692486, author-disjoint@4 0.869364 vs 0.669364, 0.833526, 0.751445/0.824277/0.757225',
    source: 'results/weft-pivot-closure-layout-bench/receipt.json',
    extraSources: ['results/weft-pivot-closure-bench/receipt.json'],
    tokens: ['296', '248', '865', '0.256757', '0.114865', '0.10473', '0.239865', '0.155405', '0.206081', '0.293919', '0.182432', '0.179054', '0.290541', '0.260135', '0.27027', '0.233871', '0.084677', '0.096774', '0.21371', '0.129032', '0.177419', '0.131757', '0.081081', '0.077703', '0.094595', '0.087838', '0.924855', '0.726012', '0.885549', '0.804624', '0.877457', '0.810405', '0.936416', '0.904046', '0.937572', '0.922543', '0.923699', '0.871676', '0.613873', '0.839306', '0.695954', '0.828902', '0.692486', '0.869364', '0.669364', '0.833526', '0.751445', '0.824277', '0.757225'],
  },
  {
    id: 'KAAR-49',
    statement: 'Structure-link closure on PEP documents (748 PEPs, 13,893 sections, 1,928 queries, k=4): recall@4 default B1 0.017280, B2 0.015832, B3 0.017246, B4 0.012233, B5 0.012233 and percentile B4/B5 0.013729; B3 6,793 clusters mean size 1.056087 max 11 share 0.112362, B4/B5 default 3,002 clusters mean 2.389740 max 24 share 0.318598, percentile 6,886 clusters mean 1.041824 max 8 share 0.085318; build seconds 2.373, 2.409, 5.389, 13.568, 13.192 (percentile 1.663, 1.699) plus 904.712 embedding; paired B5 minus B4 0.0 [0.0, 0.0]',
    source: 'results/weft-pep-structure-link-closure-bench/receipt.json',
    tokens: ['748', '13893', '1928', '0.017280', '0.015832', '0.017246', '0.012233', '0.013729', '6793', '1.056087', '11', '0.112362', '3002', '2.389740', '24', '0.318598', '6886', '1.041824', '8', '0.085318', '2.373', '2.409', '5.389', '13.568', '13.192', '1.663', '1.699', '904.712'],
  },
  {
    id: 'KAAR-50',
    statement: 'MuSiQue open-pool strong zero-training baselines (2,417 questions, 21,100 passages, all-hops@10): bm25_okapi flat 0.1324 ring 0.2482 delta +0.115846 [0.100124, 0.131154], support recall@10 0.4871 to 0.5448 and @5 0.4184 to 0.4716; bm25_rm3 0.1812 to 0.1928 delta +0.011585 [-0.00331, 0.026479], recall@10 0.4706 to 0.432 and @5 0.3443 to 0.3415; cross_encoder 0.266 to 0.3558 delta +0.089781 [0.072818, 0.106744], recall@10 0.6197 to 0.6496 and @5 0.5473 to 0.5693; cross-encoder candidate counts min 123 mean 179.588 max 199',
    source: 'results/weft-openpool-strong-baselines/receipt.json',
    tokens: ['2417', '21100', '0.1324', '0.2482', '0.115846', '0.100124', '0.131154', '0.4871', '0.5448', '0.4184', '0.4716', '0.1812', '0.1928', '0.011585', '-0.00331', '0.026479', '0.4706', '0.432', '0.3443', '0.3415', '0.266', '0.3558', '0.089781', '0.072818', '0.106744', '0.6197', '0.6496', '0.5473', '0.5693', '123', '179.588', '199'],
  },
  {
    id: 'KAAR-51',
    statement: 'Cross-encoder re-ranker baseline on counterpart retrieval: Stack Exchange (865 queries, 7,447 units) any-answer recall@4 0.383815, @6 0.43237; Ubuntu IRC (296 queries, 248 low-overlap) closing fix@4 0.057432, @6 0.077703, low-overlap fix@4 0.020161, @6 0.032258',
    source: 'results/weft-counterpart-reranker-baseline/receipt.json',
    tokens: ['865', '7447', '0.383815', '0.43237', '296', '248', '0.057432', '0.077703', '0.020161', '0.032258'],
  },
  {
    id: 'KAAR-52',
    statement: 'MuSiQue answer accuracy, 2,417 questions, k=3, fixed Qwen2.5-1.5B-Instruct reader: exact match ring walk 0.133637 vs flat cosine 0.103434, paired delta +0.030203 [0.018204, 0.042615] with 150 better, 77 worse, 2,190 tied; token F1 0.209021 vs 0.181519, delta +0.027502 [0.015506, 0.039271] with 251 better, 189 worse, 1,977 tied; answer in context 0.395532 vs 0.340091; mean context tokens 421.11 vs 400.09; per hop exact match 2-hop 0.179712 vs 0.122204 (delta +0.057508 [0.038339, 0.076677], 114 better, 42 worse, 1,096 tied), 3-hop 0.103947 vs 0.094737 (delta +0.009211 [-0.009211, 0.027632], 29 better, 22 worse, 709 tied), 4-hop 0.046914 vs 0.061728 (delta -0.014815 [-0.037037, 0.007407], 7 better, 13 worse, 385 tied)',
    source: 'results/weft-public-multihop-bench-gpu-k3/receipt-musique-answer-q2417.json',
    extraSources: ['results/weft-public-multihop-bench-gpu-k3/per-hop-musique-answer-q2417.json'],
    tokens: ['2417', '0.133637', '0.103434', '0.030203', '0.018204', '0.042615', '150', '77', '2190', '0.209021', '0.181519', '0.027502', '0.015506', '0.039271', '251', '189', '1977', '0.395532', '0.340091', '421.11', '400.09', '0.016963', '0.06813', '1252', '760', '405', '0.122204', '0.207385', '0.32508', '387.31', '0.179712', '0.261577', '0.450479', '408.22', '0.057508', '0.038339', '0.076677', '114', '42', '1096', '0.054192', '0.035104', '0.072887', '173', '97', '982', '0.094737', '0.168119', '0.4', '417.72', '0.103947', '0.170579', '0.373684', '441.05', '0.009211', '-0.009211', '0.027632', '29', '22', '709', '0.00246', '-0.016317', '0.021478', '54', '62', '644', '0.010526', '0.065', '0.061728', '0.126703', '0.274074', '406.51', '0.046914', '0.118693', '0.266667', '423.55', '-0.014815', '-0.037037', '0.007407', '7', '13', '385', '-0.00801', '-0.030695', '0.014268', '24', '30', '351', '0.014815', '0.053167'],
  },
  {
    id: 'KAAR-53',
    statement: 'MuSiQue answer accuracy, 2,417 questions, k=5, fixed Qwen2.5-1.5B-Instruct reader: exact match ring walk 0.139843 vs flat cosine 0.100538, paired delta +0.039305 [0.026893, 0.051303] with 166 better, 71 worse, 2,180 tied; token F1 0.219691 vs 0.183224, delta +0.036467 [0.024151, 0.048744] with 305 better, 209 worse, 1,903 tied; answer in context 0.467108 vs 0.405875; mean context tokens 718.21 vs 672.25; per hop exact match 2-hop 0.186901 vs 0.115016 (delta +0.071885 [0.051917, 0.091054], 124 better, 34 worse, 1,094 tied), 3-hop 0.106579 vs 0.093421 (delta +0.013158 [-0.006579, 0.032895], 34 better, 24 worse, 702 tied), 4-hop 0.05679 vs 0.069136 (delta -0.012346 [-0.034568, 0.009877], 8 better, 13 worse, 384 tied)',
    source: 'results/weft-public-multihop-bench-gpu-k5/receipt-musique-answer-q2417.json',
    extraSources: ['results/weft-public-multihop-bench-gpu-k5/per-hop-musique-answer-q2417.json'],
    tokens: ['2417', '0.139843', '0.100538', '0.039305', '0.026893', '0.051303', '166', '71', '2180', '0.219691', '0.183224', '0.036467', '0.024151', '0.048744', '305', '209', '1903', '0.467108', '0.405875', '718.21', '672.25', '1252', '760', '405', '0.115016', '0.200999', '0.395367', '654.11', '0.186901', '0.273936', '0.525559', '694.04', '0.071885', '0.051917', '0.091054', '124', '34', '1094', '0.072937', '0.053344', '0.092982', '208', '102', '942', '0.093421', '0.1768', '0.463158', '704.22', '0.106579', '0.182837', '0.452632', '755.2', '0.013158', '-0.006579', '0.032895', '702', '0.006037', '-0.013512', '0.025953', '73', '72', '615', '0.069136', '0.140331', '0.330864', '668.36', '0.05679', '0.12116', '0.31358', '723.49', '-0.012346', '-0.034568', '0.009877', '8', '384', '-0.01917', '-0.043266', '0.004371', '24', '35', '346'],
  },
  {
    id: 'KAAR-54',
    statement: 'Paired bootstrap intervals (10000 resamples, seed 20261203) for the centre-pivot ring against other stored orders on identical automatic clusters: Stack Exchange any-answer recall and Ubuntu IRC closing-fix recall at k=4 and k=6, ring minus chronological, pivot-at-edge and three randomized orders, with the Ubuntu IRC low-overlap subset (248 of 296 queries). Ring minus best randomized seed on Ubuntu IRC at k=4: +0.016892 [-0.02027, 0.054054], containing zero; ring minus chronological at k=4: Stack Exchange +0.039306 [0.024277, 0.054335], Ubuntu IRC +0.152027 [0.111486, 0.195946]; ring minus randomized orders at k=6 on Ubuntu IRC: +0.003378 [-0.033784, 0.037162], +0.033784 [-0.006757, 0.074324], +0.023649 [-0.010135, 0.057432], all containing zero; ring minus chronological at k=6: Stack Exchange -0.001156 [-0.00578, 0.003468], Ubuntu IRC +0.114865 [0.074324, 0.155405]',
    source: 'results/weft-pivot-closure-layout-bench-ci/receipt.json',
    tokens: ['296', '865', '248', '10000', '20261203', '0.039306', '0.024277', '0.054335', '0.152027', '0.111486', '0.195946', '0.120231', '0.098266', '0.142197', '0.047399', '0.063584', '0.114451', '0.093642', '0.136416', '0.016892', '-0.02027', '0.054054', '0.101351', '0.057432', '0.14527', '0.050676', '0.013514', '0.087838', '0.020161', '-0.024194', '0.060484', '0.114865', '0.074324', '0.155405', '0.003378', '0.033784', '-0.033784', '0.037162', '-0.006757', '0.023649', '-0.010135', '0.057432', '-0.001156', '-0.00578', '0.003468', '0.013873', '0.004624', '0.024277', '0.012717', '0.021965'],
  },
  {
    id: 'KAAR-55',
    statement: 'Origin of the Stack Exchange clustering constants: a sweep on a training split of Stack Exchange SQA (66959 units, separated from the 7447 evaluated units by thread) selected strict-latch closure with tau_pivot 0.55 and tau_latch 0.1; the ring retrieval benchmark records tau_pivot 0.55 and tau_latch 0.25 for its Stack Exchange clusters',
    source: 'results/weft-v2-ring-closure-hierarchy/receipt.json',
    extraSources: ['results/weft-v2-ring-retrieval-bench/receipt.json'],
    tokens: ['66959', '7447', '0.55', '0.1', '0.25'],
  },
  {
    id: 'KAAR-56',
    statement: 'Prefix-cache hit rates on Stack Exchange session queries under an 8192-block LRU cache: centre-pivot ring documents 0.051584 against 0.00335 for flat top-k ranking by query, whose unrounded ratio rounds to 15.4',
    source: 'results/weft-v2-prefix-cache-bench/receipt.json',
    tokens: ['0.051584', '0.00335', '10180', '719'],
  },
  {
    id: 'KAAR-57',
    statement: 'Per-query comparison of the automatic ring and the gold-thread reference on Stack Exchange at four results: 738 queries both hit, 53 only the reference, 62 only the automatic ring; all 62 hold the answer inside the gold thread beyond the first four places, which hold 186 comment units and 62 question units; at six results the reference alone hits 55',
    source: 'results/weft-gold-thread-reference-analysis/receipt.json',
    tokens: ['738', '53', '62', '186', '55', '0.924855', '0.914451', '0.99422', '0.936416'],
  },
  {
    id: 'KAAR-58',
    statement: 'Threshold sensitivity sweep: each constant varied alone by 0.10 and 0.05 around its default; defaults reproduce the headline receipts; Stack Exchange floors keep recall at four results within one query of 0.924855 (highest 0.926012); Ubuntu IRC latch 0.24 to 0.44 gives 0.256757 at every value, pivot 0.50 gives 0.27027 (setting minus default +0.013514, interval +0.003378 to +0.027027), core 0.61 gives 0.236486 (interval -0.054054 to +0.013514)',
    source: 'results/weft-threshold-sensitivity/receipt.json',
    tokens: ['0.924855', '0.926012', '0.256757', '0.27027', '0.236486', '0.003378', '0.027027', '0.054054', '0.013514', '0.28', '0.52', '0.5'],
  },
  {
    id: 'KAAR-59',
    statement: 'Thread-aware baseline on Ubuntu IRC, expansion along the 28012 reply-chain pairs from the top dense hit: closing-fix recall 0.179054 at four results and 0.287162 at six against the ring 0.256757 and 0.293919; ring minus baseline at four results 0.077703, interval 0.023649 to 0.131757; complete pairs at six results 0.209459 for the baseline against 0.185811 for the ring',
    source: 'results/weft-thread-aware-irc-baseline/receipt.json',
    tokens: ['28012', '0.179054', '0.287162', '0.256757', '0.293919', '0.077703', '0.023649', '0.131757', '0.209459', '0.185811', '0.173387'],
  },
  {
    id: 'KAAR-60',
    statement: 'Iterative retrieval baseline on the MuSiQue open pool with mistral-small-latest: all_hops@10 rises from 0.1324 to 0.3165 for Okapi BM25 (interval 0.166736 to 0.201903) and from 0.1758 to 0.3012 for MiniLM (interval 0.108399 to 0.142739); 6055 calls, 9136891 prompt tokens; the model stopped in 323 questions, repeated a query in 1343 and reached the step limit in 751',
    source: 'results/weft-iterative-retrieval-baseline/receipt-iterative-retrieval-q2417.json',
    tokens: ['0.1324', '0.3165', '0.166736', '0.201903', '0.1758', '0.3012', '0.108399', '0.142739', '6055', '9136891', '323', '1343', '751', '2417'],
  },
  {
    id: 'KAAR-61',
    statement: 'Ring walk minus iterative loop on all_hops@10, paired over 2417 questions: -0.068266 with Okapi BM25 (interval -0.087712 to -0.048821) and -0.024824 with MiniLM (interval -0.043856 to -0.006206); walk 0.2482 and 0.2764, loop 0.3165 and 0.3012',
    source: 'results/weft-walk-vs-iterative/receipt.json',
    tokens: ['-0.068266', '0.068266', '-0.087712', '0.087712', '-0.048821', '0.048821', '-0.024824', '0.024824', '-0.043856', '0.043856', '-0.006206', '0.006206', '0.2482', '0.2764', '0.3165', '0.3012'],
  },
];

function canonicalJson(value) {
  if (value === null || typeof value !== 'object') return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(',')}]`;
  return `{${Object.keys(value).sort().map((k) => `${JSON.stringify(k)}:${canonicalJson(value[k])}`).join(',')}}`;
}

function collectNumbers(value, out) {
  if (typeof value === 'number' && Number.isFinite(value)) out.push(value);
  else if (Array.isArray(value)) for (const v of value) collectNumbers(v, out);
  else if (value && typeof value === 'object') for (const v of Object.values(value)) collectNumbers(v, out);
}

function matchNumeric(rawToken, rawText, numbers) {
  const isPct = rawToken.endsWith('%');
  const clean = isPct ? rawToken.slice(0, -1) : rawToken;
  if (rawText.includes(clean)) return true;
  const val = parseFloat(clean);
  const parts = clean.split('.');
  const dec = parts.length === 2 ? parts[1].length : 0;
  const tol = dec === 0 ? 1e-9 : 0.5 * Math.pow(10, -dec) + 1e-9;
  if (numbers.some((v) => Math.abs(v - val) <= tol)) return true;
  if (isPct) {
    const frac = val / 100.0;
    const fracTol = 0.5 * Math.pow(10, -(dec + 2)) + 1e-9;
    if (numbers.some((v) => Math.abs(v - frac) <= fracTol)) return true;
  }
  return false;
}

const texPath = DEFAULT_TEX;
const ledgerPath = DEFAULT_LEDGER;

if (!fs.existsSync(texPath)) die('KAAR_TEX_MISSING', `missing manuscript: ${texPath}`);
const texContent = fs.readFileSync(texPath, 'utf8');
const texSha256 = crypto.createHash('sha256').update(texContent).digest('hex');

const bannedHits = [];
const texLines = texContent.split(/\r?\n/);
for (let idx = 0; idx < texLines.length; idx++) {
  const line = texLines[idx];
  // Strip LaTeX comments before checking prose
  const codeLine = line.replace(/(^|[^\\])%.*$/, '$1');
  for (const rule of BANNED) {
    if (rule.re.test(codeLine)) {
      bannedHits.push({ line: idx + 1, token: rule.token, excerpt: codeLine.trim().slice(0, 100) });
    }
  }
}

if (bannedHits.length > 0) {
  die(
    'KAAR_BANNED_LITERAL',
    `manuscript failed style/banned-literal sweep:\n` +
      bannedHits.map((h) => `  line ${h.line} [${h.token}]: ${h.excerpt}`).join('\n')
  );
}

const verdicts = [];
const sourceDigests = {};

for (const claim of CLAIMS) {
  const allSources = [claim.source, ...(claim.extraSources || [])];
  let combinedText = '';
  const numbers = [];

  for (const relSrc of allSources) {
    const absSrc = path.join(ROOT, relSrc);
    if (!fs.existsSync(absSrc)) die('KAAR_RECEIPT_MISSING', `claim ${claim.id}: missing ${relSrc}`);
    const buf = fs.readFileSync(absSrc);
    sourceDigests[relSrc] = crypto.createHash('sha256').update(buf).digest('hex');
    const txt = buf.toString('utf8').replace(/(\d),(\d)/g, '$1$2');
    combinedText += '\n' + txt;
    try {
      collectNumbers(JSON.parse(txt), numbers);
    } catch {
      for (const m of txt.matchAll(/-?\d+(?:\.\d+)?/g)) numbers.push(parseFloat(m[0]));
    }
  }

  for (const tok of claim.tokens) {
    if (!matchNumeric(tok, combinedText, numbers)) {
      die('KAAR_CLAIM_MISMATCH', `claim ${claim.id}: token ${tok} not verified in ${allSources.join(', ')}`);
    }
  }

  verdicts.push({ id: claim.id, source: claim.source, tokensVerified: claim.tokens.length, verdict: 'pass' });
}

const payloadCore = {
  manuscript: 'paper/versieve-knowledge-as-a-ring.tex',
  manuscriptSha256: texSha256,
  claimCount: CLAIMS.length,
  verdicts,
  sourceDigests,
  styleSweep: { linesScanned: texLines.length, bannedRulesChecked: BANNED.length, hits: [] },
};

const runId = crypto.createHash('sha256').update(canonicalJson(payloadCore)).digest('hex');
const artifact = {
  kind: 'weft-kaar-claim-audit-v1',
  runId,
  ...payloadCore,
  createdAt: new Date().toISOString(),
};

fs.mkdirSync(path.dirname(ledgerPath), { recursive: true });
fs.writeFileSync(ledgerPath, JSON.stringify(artifact, null, 2) + '\n', 'utf8');
console.log(
  `PASS weft-kaar-claim-audit runId=${runId.slice(0, 12)} claims=${verdicts.length}/${CLAIMS.length} bannedHits=0 texSha256=${texSha256.slice(0, 12)}`
);
