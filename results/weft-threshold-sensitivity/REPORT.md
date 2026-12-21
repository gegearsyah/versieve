# Threshold sensitivity sweep (issue #102, measurement 5 of round #103)

Grid fixed before the run. One constant moved at a time, every other constant at its hard-coded default.
Headline metric at each value, then `default minus setting` with the paired-bootstrap 95% interval
(10,000 resamples, seed 20261203; positive delta means the default beats the setting).
Intervals that exclude zero are marked `*`. No new defaults are selected by this sweep.

Reproduction: the default-setting run reproduces the headline receipts to all printed digits (IRC true, SE true, ring pred arm true).
Scripts run with C:\Python312\python.exe, PYTHONPATH=D:/rtio-tf5-site, CUDA_VISIBLE_DEVICES=-1, CPU only. The ring-retrieval worktree script carries pre-existing uncommitted changes from the #103 branch (pair_mode/return_edge, meanDistinctThreads rows); a no-options default run reproduces every traced headline metric value of results/weft-v2-ring-retrieval-bench/receipt.json exactly, plus those pre-existing extra diagnostic fields.


## Ubuntu IRC (pivot-closure bench, clusters from `pivot_witnessed_cluster`; headline Closing-Fix Recall)

Default (tau_pivot 0.60, tau_latch 0.34, tau_core 0.56, edge gate 0.56): closing-fix R@4 = 0.2568, R@6 = 0.2939, low-overlap R@4 = 0.2339, low-overlap R@6 = 0.2581.

| constant | value | closing-fix R@4 | d(R@4) [CI] | closing-fix R@6 | d(R@6) [CI] | low-overlap R@4 | d [CI] | low-overlap R@6 | d [CI] |
|---|---|---|---|---|---|---|---|---|---|
| tau_pivot | 0.5 | 0.2703 | -0.0135* [-0.0270, -0.0034] | 0.3041 | -0.0101 [-0.0236, 0.0000] | 0.2460 | -0.0121 [-0.0282, 0.0000] | 0.2661 | -0.0081 [-0.0202, 0.0000] |
| tau_pivot | 0.55 | 0.2601 | -0.0034 [-0.0101, 0.0000] | 0.2939 | 0.0000 [0.0000, 0.0000] | 0.2379 | -0.0040 [-0.0121, 0.0000] | 0.2581 | 0.0000 [0.0000, 0.0000] |
| tau_pivot | 0.65 | 0.2534 | 0.0034 [0.0000, 0.0101] | 0.2939 | 0.0000 [0.0000, 0.0000] | 0.2298 | 0.0040 [0.0000, 0.0121] | 0.2581 | 0.0000 [0.0000, 0.0000] |
| tau_pivot | 0.7 | 0.2534 | 0.0034 [0.0000, 0.0101] | 0.2939 | 0.0000 [0.0000, 0.0000] | 0.2298 | 0.0040 [0.0000, 0.0121] | 0.2581 | 0.0000 [0.0000, 0.0000] |
| tau_latch | 0.24 | 0.2568 | 0.0000 [0.0000, 0.0000] | 0.2939 | 0.0000 [0.0000, 0.0000] | 0.2339 | 0.0000 [0.0000, 0.0000] | 0.2581 | 0.0000 [0.0000, 0.0000] |
| tau_latch | 0.29 | 0.2568 | 0.0000 [0.0000, 0.0000] | 0.2939 | 0.0000 [0.0000, 0.0000] | 0.2339 | 0.0000 [0.0000, 0.0000] | 0.2581 | 0.0000 [0.0000, 0.0000] |
| tau_latch | 0.39 | 0.2568 | 0.0000 [0.0000, 0.0000] | 0.2939 | 0.0000 [0.0000, 0.0000] | 0.2339 | 0.0000 [0.0000, 0.0000] | 0.2581 | 0.0000 [0.0000, 0.0000] |
| tau_latch | 0.44 | 0.2568 | 0.0000 [0.0000, 0.0000] | 0.2939 | 0.0000 [0.0000, 0.0000] | 0.2339 | 0.0000 [0.0000, 0.0000] | 0.2581 | 0.0000 [0.0000, 0.0000] |
| tau_core (closure call) | 0.46 | 0.2534 | 0.0034 [-0.0405, 0.0473] | 0.2838 | 0.0101 [-0.0304, 0.0541] | 0.2460 | -0.0121 [-0.0605, 0.0363] | 0.2661 | -0.0081 [-0.0565, 0.0403] |
| tau_core (closure call) | 0.51 | 0.2635 | -0.0068 [-0.0405, 0.0236] | 0.2939 | 0.0000 [-0.0338, 0.0338] | 0.2460 | -0.0121 [-0.0484, 0.0242] | 0.2621 | -0.0040 [-0.0403, 0.0323] |
| tau_core (closure call) | 0.61 | 0.2365 | 0.0203 [-0.0135, 0.0541] | 0.2804 | 0.0135 [-0.0135, 0.0405] | 0.2177 | 0.0161 [-0.0202, 0.0524] | 0.2460 | 0.0121 [-0.0202, 0.0444] |
| tau_core (closure call) | 0.66 | 0.2399 | 0.0169 [-0.0203, 0.0541] | 0.2804 | 0.0135 [-0.0236, 0.0507] | 0.2097 | 0.0242 [-0.0161, 0.0685] | 0.2379 | 0.0202 [-0.0202, 0.0605] |
| strict edge gate (line ~1272) | 0.46 | 0.2568 | 0.0000 [-0.0101, 0.0101] | 0.2973 | -0.0034 [-0.0101, 0.0000] | 0.2339 | 0.0000 [-0.0121, 0.0121] | 0.2621 | -0.0040 [-0.0121, 0.0000] |
| strict edge gate (line ~1272) | 0.51 | 0.2534 | 0.0034 [0.0000, 0.0101] | 0.2939 | 0.0000 [0.0000, 0.0000] | 0.2298 | 0.0040 [0.0000, 0.0121] | 0.2581 | 0.0000 [0.0000, 0.0000] |
| strict edge gate (line ~1272) | 0.61 | 0.2500 | 0.0068 [-0.0068, 0.0203] | 0.2872 | 0.0068 [0.0000, 0.0169] | 0.2258 | 0.0081 [0.0000, 0.0202] | 0.2500 | 0.0081 [0.0000, 0.0202] |
| strict edge gate (line ~1272) | 0.66 | 0.2432 | 0.0135 [-0.0101, 0.0372] | 0.2838 | 0.0101 [-0.0101, 0.0338] | 0.2177 | 0.0161 [-0.0081, 0.0403] | 0.2460 | 0.0121 [-0.0121, 0.0403] |

## Stack Exchange SQA (pivot-closure bench, per-question attachment path; headline Any-Answer Recall)

Default (assign floor 0.28, witness attach 0.52, rescue floor 0.50): any-answer R@4 = 0.9249, R@6 = 0.9364.

| constant | value | any-answer R@4 | d(R@4) [CI] | any-answer R@6 | d(R@6) [CI] |
|---|---|---|---|---|---|
| assign floor | 0.18 | 0.9260 | -0.0012 [-0.0035, 0.0000] | 0.9376 | -0.0012 [-0.0035, 0.0000] |
| assign floor | 0.23 | 0.9260 | -0.0012 [-0.0035, 0.0000] | 0.9376 | -0.0012 [-0.0035, 0.0000] |
| assign floor | 0.33 | 0.9249 | 0.0000 [-0.0046, 0.0046] | 0.9341 | 0.0023 [0.0000, 0.0058] |
| assign floor | 0.38 | 0.9249 | 0.0000 [-0.0058, 0.0058] | 0.9341 | 0.0023 [-0.0023, 0.0069] |
| witness attach | 0.42 | 0.9249 | 0.0000 [0.0000, 0.0000] | 0.9364 | 0.0000 [0.0000, 0.0000] |
| witness attach | 0.47 | 0.9249 | 0.0000 [0.0000, 0.0000] | 0.9364 | 0.0000 [0.0000, 0.0000] |
| witness attach | 0.57 | 0.9249 | 0.0000 [0.0000, 0.0000] | 0.9364 | 0.0000 [0.0000, 0.0000] |
| witness attach | 0.62 | 0.9249 | 0.0000 [0.0000, 0.0000] | 0.9364 | 0.0000 [0.0000, 0.0000] |
| rescue floor | 0.4 | 0.9249 | 0.0000 [0.0000, 0.0000] | 0.9364 | 0.0000 [0.0000, 0.0000] |
| rescue floor | 0.45 | 0.9249 | 0.0000 [0.0000, 0.0000] | 0.9364 | 0.0000 [0.0000, 0.0000] |
| rescue floor | 0.55 | 0.9249 | 0.0000 [0.0000, 0.0000] | 0.9364 | 0.0000 [0.0000, 0.0000] |
| rescue floor | 0.6 | 0.9249 | 0.0000 [0.0000, 0.0000] | 0.9364 | 0.0000 [0.0000, 0.0000] |

## Stack Exchange SQA (ring-retrieval bench, supervised SE2 pred arm — NOT the headline row)

Default (tau_pivot 0.55, tau_latch 0.25): any-answer R@4 = 0.5850, R@6 = 0.6786.

This arm is reported for completeness: the ring-retrieval bench's `tau_pivot`/`tau_latch` feed the
supervised SE2 pred row (0.5849), which is not the automatic headline row traced for this sweep.

| constant | value | any-answer R@4 | d(R@4) [CI] | any-answer R@6 | d(R@6) [CI] |
|---|---|---|---|---|---|
| tau_pivot | 0.45 | 0.5919 | -0.0069 [-0.0162, 0.0023] | 0.6913 | -0.0127* [-0.0208, -0.0058] |
| tau_pivot | 0.5 | 0.5896 | -0.0046 [-0.0116, 0.0012] | 0.6844 | -0.0058* [-0.0116, -0.0012] |
| tau_pivot | 0.6 | 0.5873 | -0.0023 [-0.0058, 0.0000] | 0.6798 | -0.0012 [-0.0035, 0.0000] |
| tau_pivot | 0.65 | 0.5850 | 0.0000 [-0.0046, 0.0046] | 0.6775 | 0.0012 [-0.0023, 0.0058] |
| tau_latch | 0.15 | 0.5711 | 0.0139* [0.0023, 0.0266] | 0.6763 | 0.0023 [-0.0081, 0.0127] |
| tau_latch | 0.2 | 0.5792 | 0.0058 [-0.0035, 0.0150] | 0.6740 | 0.0046 [-0.0035, 0.0127] |
| tau_latch | 0.3 | 0.5896 | -0.0046 [-0.0127, 0.0035] | 0.6775 | 0.0012 [-0.0058, 0.0092] |
| tau_latch | 0.35 | 0.5861 | -0.0012 [-0.0127, 0.0104] | 0.6717 | 0.0069 [-0.0012, 0.0162] |

## Origin of each default (traced)

- **irc_tau_core=0.56** — passed as tau_core=0.56 to the same pivot_witnessed_cluster call; no receipt records a selection. Origin: not recorded.
- **irc_tau_edge=0.56** — the strict pair-score gate building adj_prov_strict inside run_ubuntu_irc_bench (line ~1272); shares its value with tau_core but is a separate code point; no receipt records a selection. Origin: not recorded.
- **irc_tau_latch=0.34** — hard-coded alongside tau_pivot=0.60 in the same closure call; no receipt records a selection. Origin: not recorded.
- **irc_tau_pivot=0.60** — hard-coded in the closure call inside run_ubuntu_irc_bench (scripts/run-weft-pivot-closure-bench.py); same value appears in strict_latch_cluster defaults (line ~337) and in run-weft-crosssource-ringbench.py; no receipt in results/ records a selection sweep. Origin: not recorded.
- **se_assign_floor=0.28** — the automatic SE headline arm (0.924855) is built inside run_se_sqa_bench in scripts/run-weft-pivot-closure-bench.py, not via tau_pivot/tau_latch: per-question assignment keeps non-question units with best question score >= 0.28. Hard-coded; no receipt records a selection. Origin: not recorded.
- **se_rescue_floor=0.50** — same assignment path: second-hop rescue admits a CLOSING answer when score(X, u) >= 0.50. Hard-coded; origin: not recorded.
- **se_tau_pivot=0.55/tau_latch=0.25** — comment 'Tuned Strict-Latch parameters from Step 3' at run-weft-ring-retrieval-bench.py ~line 1112 feeds the supervised SE2 pred arm (0.584971), NOT the 0.9249 headline. The Step-3 run is scripts/build-weft-ring-closure-hierarchy.py ('Weft v2 Step 3: Two-Threshold Ring-Closure'); its SE-SQA receipt results/weft-v2-ring-closure-hierarchy/se-sqa.json records strict_latch_ring_closure tunedParam tau_pivot=0.55 but tau_latch=0.1. So tau_pivot=0.55 traces to the Step-3 tuning on Stack Exchange SQA; tau_latch=0.25 has no recorded origin (nearest recorded value 0.1). Tuning on the evaluation corpus must be raised to the founder.
- **se_witness_attach=0.52** — same assignment path: witnesses rescuable when score(Q, X) >= 0.52. Hard-coded; origin: not recorded.

Not swept (fixed, per the brief): hub clearance margin 0.06, cluster cap 28 (IRC closure call), trap penalty 0.15, attachment cap 12, rescue cap 2, pair fill floor 0.30, and the SE-path rescue clearance 0.06 are not swept per the measurement brief (margin and cap fixed).

Per-query 0/1 hit arrays: `perquery-hits.json` in this folder; per-setting raw receipts under `raw/`.
