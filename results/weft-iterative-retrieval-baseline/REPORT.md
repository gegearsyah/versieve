# Iterative retrieval baseline (IRCoT-style) on the MuSiQue open pool

- Receipt `receipt-iterative-retrieval-q2417.json` sha256 `af9fc0f776ade060bd30176a83ebba5264c00991fd629c87d49ca497bc7088b1`; model `mistral-small-latest`, temperature 0,
  at most 4 retrievals (1 flat + 3 model-directed), RRF k=60.
- 2417 questions; mean steps 2.8159; fraction stopped by the model 0.133637; 6055 calls, 9136891 prompt tokens, 57239 completion tokens.

| Proposer | Flat all_hops@10 | Iterative all_hops@10 | Delta (95% CI) | Flat rec@5 | Iter rec@5 | Flat rec@10 | Iter rec@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bm25_okapi` | 0.1324 | 0.3165 | +0.1841 [+0.1667, +0.2019] | 0.4184 | 0.5299 | 0.4871 | 0.6169 |
| `minilm_l6` | 0.1758 | 0.3012 | +0.1254 [+0.1084, +0.1427] | 0.4574 | 0.5297 | 0.5304 | 0.6181 |

Per-hop all_hops@10 (iterative):

- `bm25_okapi`: 2-hop: 0.5248, 3-hop: 0.1329, 4-hop: 0.0173
- `minilm_l6`: 2-hop: 0.4920, 3-hop: 0.1395, 4-hop: 0.0148
