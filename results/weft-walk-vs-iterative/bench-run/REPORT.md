# Weft v2 Slice [N3]: Encoder-Agnostic Open-Pool (21,100-Passage) Dual-Substrate Ring Walk & True Okapi BM25

- **Receipt SHA-256**: `4e48f62459933e4cb7b2e4e8a5db220ffbeb9bec45649d500aa20409dd2270a5`
- **MuSiQue Dev Input SHA-256**: `ddbcf1202563812fe840252d336f7b810536e786d673320a5ead8f5333ba4d82`
- **Corpus**: `2417` answerable `2-4` hop questions, `21100` unique passages (`CPU-only`, `CUDA_VISIBLE_DEVICES=-1`, `torchThreads=3`).
- **Zero GPU / Zero Training / Zero Raw Text**: `cudaAvailable=False`, `zeroTextInReceipt=True`, `zeroDevTuning=True`.

## 1. Full 21,100-Passage Open Pool (`2,417` Questions): Flat Proposer E vs. E + Dual-Substrate Ring Walk

| Base Proposer `E` | Flat `all_hops@10` | `+Ring Walk` `all_hops@10` | Delta (95% Bootstrap CI) | Flat `3-hop@10` | `+RW 3-hop@10` | Flat `4-hop@10` | `+RW 4-hop@10` | Flat `Rec@10` | `+RW Rec@10` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25_okapi` | 0.1324 | **0.2482** | +0.1158 `[+0.1001, +0.1312]` | 0.0342 | **0.0908** | 0.0025 | **0.0099** | 0.4871 | **0.5448** |
| `minilm_l6` | 0.1758 | **0.2764** | +0.1005 `[+0.0836, +0.1171]` | 0.0750 | **0.1013** | 0.0000 | **0.0049** | 0.5304 | **0.5671** |

## 2. Historical Continuity: 500-Question / 9,998-Paragraph Pooled Split (`seed=20261203`)

Directly compares against the legacy `run-weft-v2-prefix-cache-bench.py` prototype (`0.1280` `all_hops@10`, `0.0000` on `3-hop` and `4-hop`):

| Base Proposer `E` | Flat `all_hops@10` | `+Ring Walk` `all_hops@10` | `+RW 2-hop@10` | `+RW 3-hop@10` | `+RW 4-hop@10` | `+RW Rec@10` |
|---|---:|---:|---:|---:|---:|---:|
| `bm25_okapi` | 0.1240 | **0.2440** | 0.4330 | **0.0452** | **0.0238** | 0.5060 |
| `minilm_l6` | 0.1520 | **0.2940** | 0.5287 | **0.0581** | **0.0000** | 0.5365 |

## 3. Closed 20-Paragraph Per-Question Pool (`2,417` Questions)

| Base Proposer `E` | Flat `all_hops@10` | `+Ring Walk` `all_hops@10` | Flat `4-hop@10` | `+RW 4-hop@10` | Flat `Rec@10` | `+RW Rec@10` |
|---|---:|---:|---:|---:|---:|---:|
| `bm25_okapi` | 0.4137 | **0.7671** | 0.1951 | **0.5802** | 0.7230 | **0.8952** |
| `minilm_l6` | 0.5515 | **0.8130** | 0.2148 | **0.6222** | 0.8024 | **0.9205** |
