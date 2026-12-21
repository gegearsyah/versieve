# Ring walk vs. iterative retrieval loop on the MuSiQue open pool (all_hops@10)

- Receipt `C:\Users\GEYE ARDIANSYAH\Downloads\Innovation Hub\matilda-portable\results\weft-walk-vs-iterative\receipt.json` sha256 `4a82055567f93fd6fccef931ccbe74d5ae13045c133fd074e94a107597eaa935`.
- Paired bootstrap over the 2,417 questions: 10,000 resamples, seed 20261203, 95% percentile interval; same helper as the bench receipts (`paired_bootstrap_ci`).

| Proposer | Ring walk all_hops@10 | Iterative all_hops@10 | Delta (95% CI) | better/worse/tied | p (one-sided) |
|---|---:|---:|---:|---:|---:|
| `bm25_okapi` | 0.2482 | 0.3165 | -0.0683 [-0.0877, -0.0488] | 206/371/1840 | 1.0000 |
| `minilm_l6` | 0.2764 | 0.3012 | -0.0248 [-0.0439, -0.0062] | 236/296/1885 | 0.9963 |

## Reproduction checks

- `ringWalkAgg.bm25_okapi`: computed `0.2482`, referred `0.2482` -> PASS
- `flatAgg.bm25_okapi`: computed `0.1324`, referred `0.1324` -> PASS
- `ringWalkAgg.minilm_l6`: computed `0.2764`, referred `0.2764` -> PASS
- `flatAgg.minilm_l6`: computed `0.1758`, referred `0.1758` -> PASS
- `iterativeAgg.bm25_okapi`: computed `0.3165`, referred `0.3165` -> PASS
- `iterativeAgg.minilm_l6`: computed `0.3012`, referred `0.3012` -> PASS
- `flatCrossReceiptEquality`: computed `True`, referred `ringWalk.flat.k10 == iterative.flatRecomputed.k10` -> PASS
- `questionIdAlignment`: computed `2417 distinct of 2417`, referred `ring-walk hits receipt ids == iterative questionIndex ids` -> PASS

- Question alignment by id hash: the two arms cover the same 2,417 question ids (check above).
- Ring-walk arm reproduced with the opt-in `--per-question-hits` flag on `run-weft-openpool-ringwalk-bench.py`; defaults and existing outputs unchanged, its run artifacts in `bench-run/`.
