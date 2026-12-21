# Weft v2: Ring Order against Plain Packing on Automatic Clusters

- **Encoder:** `sentence-transformers/all-MiniLM-L6-v2` (CPU-only)
- **Elapsed:** `19.66s`
- **Arms:** `center`, `pivot_first`, `chronological`, `random_s1`, `random_s2`, `random_s3`
- **Clusters:** identical automatic clusters and unit multiset in every arm; only the internal order changes.

## Ubuntu IRC Closing Fix (296 automatic-cluster queries)

| Arm | Fix@4 | Complete (X+A')@4 | Low-Ov Fix@4 | Fix@6 |
| :--- | ---: | ---: | ---: | ---: |
| center | 0.2568 | 0.1318 | 0.2339 | 0.2939 |
| pivot_first | 0.1149 | 0.0777 | 0.0968 | 0.1824 |
| chronological | 0.1047 | 0.0811 | 0.0847 | 0.1791 |
| random_s1 | 0.2399 | 0.0946 | 0.2137 | 0.2905 |
| random_s2 | 0.1554 | 0.0878 | 0.1290 | 0.2601 |
| random_s3 | 0.2061 | 0.0946 | 0.1774 | 0.2703 |

## Stack Exchange SQA Any Answer (865 automatic-cluster queries)

| Arm | Any-Ans@4 | Best-Ans@4 | Author-Disjoint@4 | Any-Ans@6 |
| :--- | ---: | ---: | ---: | ---: |
| center | 0.9249 | 0.8717 | 0.8694 | 0.9364 |
| pivot_first | 0.7260 | 0.6139 | 0.6694 | 0.9040 |
| chronological | 0.8855 | 0.8393 | 0.8335 | 0.9376 |
| random_s1 | 0.8046 | 0.6960 | 0.7514 | 0.9225 |
| random_s2 | 0.8775 | 0.8289 | 0.8243 | 0.9364 |
| random_s3 | 0.8104 | 0.6925 | 0.7572 | 0.9237 |
