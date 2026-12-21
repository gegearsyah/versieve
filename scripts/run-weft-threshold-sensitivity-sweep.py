#!/usr/bin/env python3
"""Threshold sensitivity sweep for the automatic ring compiler (issue #102).

Varies each compiler constant on its own around its hard-coded default, on a
grid fixed before the run, and records the headline metric plus a paired
bootstrap interval (default minus setting) for every setting. No setting is
selected: the defaults stay exactly as hard-coded in the two bench scripts.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PEN = ROOT / "scripts" / "run-weft-pivot-closure-bench.py"
RING = ROOT / "scripts" / "run-weft-ring-retrieval-bench.py"
OUT_DIR = ROOT / "results" / "weft-threshold-sensitivity"
RAW_DIR = OUT_DIR / "raw"
BOOTSTRAP_SEED = 20261203
BOOTSTRAP_RESAMPLES = 10000
PY = sys.executable

# Grid fixed before the run (defaults d: d-0.10, d-0.05, d, d+0.05, d+0.10;
# default value kept as an anchor row in each constant's table).
GRID = {
    "irc_tau_pivot": [0.50, 0.55, 0.60, 0.65, 0.70],   # default 0.60
    "irc_tau_latch": [0.24, 0.29, 0.34, 0.39, 0.44],   # default 0.34
    "irc_tau_core": [0.46, 0.51, 0.56, 0.61, 0.66],    # default 0.56
    "irc_tau_edge": [0.46, 0.51, 0.56, 0.61, 0.66],    # default 0.56 (line ~1272 gate)
    "se_assign_floor": [0.18, 0.23, 0.28, 0.33, 0.38],  # default 0.28 (pivot arm, run_se_sqa_bench)
    "se_witness_attach": [0.42, 0.47, 0.52, 0.57, 0.62],  # default 0.52
    "se_rescue_floor": [0.40, 0.45, 0.50, 0.55, 0.60],   # default 0.50
    "se_ring_tau_pivot": [0.45, 0.50, 0.55, 0.60, 0.65],  # default 0.55 (ring-retrieval pred arm)
    "se_ring_tau_latch": [0.15, 0.20, 0.25, 0.30, 0.35],  # default 0.25
}

ORIGINS = {
    "irc_tau_pivot=0.60": "hard-coded in the closure call inside run_ubuntu_irc_bench (scripts/run-weft-pivot-closure-bench.py); same value appears in strict_latch_cluster defaults (line ~337) and in run-weft-crosssource-ringbench.py; no receipt in results/ records a selection sweep. Origin: not recorded.",
    "irc_tau_latch=0.34": "hard-coded alongside tau_pivot=0.60 in the same closure call; no receipt records a selection. Origin: not recorded.",
    "irc_tau_core=0.56": "passed as tau_core=0.56 to the same pivot_witnessed_cluster call; no receipt records a selection. Origin: not recorded.",
    "irc_tau_edge=0.56": "the strict pair-score gate building adj_prov_strict inside run_ubuntu_irc_bench (line ~1272); shares its value with tau_core but is a separate code point; no receipt records a selection. Origin: not recorded.",
    "se_tau_pivot=0.55/tau_latch=0.25": "comment 'Tuned Strict-Latch parameters from Step 3' at run-weft-ring-retrieval-bench.py ~line 1112 feeds the supervised SE2 pred arm (0.584971), NOT the 0.9249 headline. The Step-3 run is scripts/build-weft-ring-closure-hierarchy.py ('Weft v2 Step 3: Two-Threshold Ring-Closure'); its SE-SQA receipt results/weft-v2-ring-closure-hierarchy/se-sqa.json records strict_latch_ring_closure tunedParam tau_pivot=0.55 but tau_latch=0.1. So tau_pivot=0.55 traces to the Step-3 tuning on Stack Exchange SQA; tau_latch=0.25 has no recorded origin (nearest recorded value 0.1). Tuning on the evaluation corpus must be raised to the founder.",
    "se_assign_floor=0.28": "the automatic SE headline arm (0.924855) is built inside run_se_sqa_bench in scripts/run-weft-pivot-closure-bench.py, not via tau_pivot/tau_latch: per-question assignment keeps non-question units with best question score >= 0.28. Hard-coded; no receipt records a selection. Origin: not recorded.",
    "se_witness_attach=0.52": "same assignment path: witnesses rescuable when score(Q, X) >= 0.52. Hard-coded; origin: not recorded.",
    "se_rescue_floor=0.50": "same assignment path: second-hop rescue admits a CLOSING answer when score(X, u) >= 0.50. Hard-coded; origin: not recorded.",
    "not_swept": "hub clearance margin 0.06, cluster cap 28 (IRC closure call), trap penalty 0.15, attachment cap 12, rescue cap 2, pair fill floor 0.30, and the SE-path rescue clearance 0.06 are not swept per the measurement brief (margin and cap fixed).",
}

HEADLINE = {
    "irc": {
        "receipt": "results/weft-pivot-closure-bench/receipt.json",
        "values": {
            "closingFixRecall@4": 0.256757,
            "closingFixRecall@6": 0.293919,
            "lowOverlapClosingFixRecall@4": 0.233871,
            "lowOverlapClosingFixRecall@6": 0.258065,
        },
    },
    "se": {
        "receipt": "results/weft-pivot-closure-bench/receipt.json",
        "values": {
            "anyAnswerRecall@4": 0.924855,
            "anyAnswerRecall@6": 0.936416,
        },
    },
    "se_ring_pred": {
        "receipt": "results/weft-v2-ring-retrieval-bench/receipt.json",
        "values": {
            "anyAnswerRecall@4": 0.584971,
            "anyAnswerRecall@6": 0.678613,
        },
    },
}


def paired_bootstrap_ci(deltas, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    # Same approach as paired_bootstrap_ci in scripts/run-weft-openpool-ringwalk-bench.py
    import numpy as np

    arr = np.asarray(deltas, dtype=np.float64).ravel()
    n = arr.shape[0]
    if n == 0:
        return {"n": 0, "resamples": n_resamples, "meanDelta": 0.0, "ci95Low": 0.0, "ci95High": 0.0}
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples, dtype=np.float64)
    batch = 500
    for s in range(0, n_resamples, batch):
        b = min(batch, n_resamples - s)
        idx = rng.integers(0, n, size=(b, n))
        means[s: s + b] = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(n),
        "resamples": int(n_resamples),
        "meanDelta": round(float(arr.mean()), 6),
        "ci95Low": round(float(lo), 6),
        "ci95High": round(float(hi), 6),
        "excludesZero": bool(lo > 0 or hi < 0),
    }


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


CLI_OPTS = {
    "irc_tau_pivot": ["--tau-pivot"],
    "irc_tau_latch": ["--tau-latch"],
    "irc_tau_core": ["--tau-core"],
    "irc_tau_edge": ["--tau-edge"],
    "se_assign_floor": ["--se-assign-floor"],
    "se_witness_attach": ["--se-witness-attach"],
    "se_rescue_floor": ["--se-rescue-floor"],
    "se_ring_tau_pivot": ["--tau-pivot"],
    "se_ring_tau_latch": ["--tau-latch"],
}


def run_pivot_setting(label: str, opts: list[str]) -> dict:
    out = RAW_DIR / f"{label}.json"
    if not out.is_file():
        cmd = [PY, str(PEN), "--out", str(out), *opts]
        t0 = time.time()
        print(f"[run] pivot-closure {label} {' '.join(opts)}", flush=True)
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"pivot-closure run failed: {label}\n{proc.stderr[-2000:]}")
        print(f"[done] {label} in {time.time() - t0:.1f}s", flush=True)
    r = json.loads(out.read_text(encoding="utf-8"))
    bench = r["benchmarks"]
    return {"irc": bench.get("ubuntuIrc"), "se": bench.get("stackExchangeSqa")}


def run_ring_setting(label: str, opts: list[str]) -> dict:
    out = RAW_DIR / f"{label}.json"
    if not out.is_file():
        cmd = [PY, str(RING), "--emit-perquery-hits", "--out-receipt", str(out), *opts]
        t0 = time.time()
        print(f"[run] ring-retrieval {label} {' '.join(opts)}", flush=True)
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"ring-retrieval run failed: {label}\n{proc.stderr[-2000:]}")
        print(f"[done] {label} in {time.time() - t0:.1f}s", flush=True)
    return json.loads(out.read_text(encoding="utf-8"))


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    perquery: dict = {}
    t_start = time.time()

    # ---- pivot-closure sweep (Ubuntu IRC + Stack Exchange) ----
    defaults = run_pivot_setting("pivot-default", [])
    for corpus, bkey, flags_key in (("irc", "irc", "lowOverlapFlags"), ("se", "se", None)):
        if defaults[corpus] is None:
            raise RuntimeError(f"missing {corpus} in default run")
    d_irc = defaults["irc"]
    d_se = defaults["se"]
    irc_low_flags = d_irc["lowOverlapFlags"]
    perquery.setdefault("irc", {})["__lowOverlapFlags"] = irc_low_flags
    for k in ("k=4", "k=6"):
        perquery["irc"][f"default:{k}"] = d_irc["perQueryHits"][k]["pivot_witnessed_concentric_rings"]["latch"]
        perquery.setdefault("se", {})[f"default:{k}"] = d_se["perQueryHits"][k]["pivot_witnessed_concentric_rings"]["anyAns"]

    irc_settings = (
        [("tau_pivot", v, "irc_tau_pivot") for v in GRID["irc_tau_pivot"] if v != 0.60]
        + [("tau_latch", v, "irc_tau_latch") for v in GRID["irc_tau_latch"] if v != 0.34]
        + [("tau_core", v, "irc_tau_core") for v in GRID["irc_tau_core"] if v != 0.56]
        + [("tau_edge", v, "irc_tau_edge") for v in GRID["irc_tau_edge"] if v != 0.56]
    )
    se_settings = (
        [("assign_floor", v, "se_assign_floor") for v in GRID["se_assign_floor"] if v != 0.28]
        + [("witness_attach", v, "se_witness_attach") for v in GRID["se_witness_attach"] if v != 0.52]
        + [("rescue_floor", v, "se_rescue_floor") for v in GRID["se_rescue_floor"] if v != 0.50]
    )

    for corpus, settings, bench_key, opts_const in (
        ("irc", irc_settings, "irc", "irc_tau"),
        ("se", se_settings, "se", "se_"),
    ):
        for const, value, grid_key in settings:
            # one constant at a time: only this setting's option is added
            if corpus == "irc":
                opts = [CLI_OPTS["irc_" + const][0], str(value)]
            else:
                opts = [CLI_OPTS["se_" + const][0], str(value)]
            label = f"pivot-{corpus}-{const}-{str(value).replace('.', 'p')}"
            got = run_pivot_setting(label, opts)[corpus]
            arm = (
                "pivot_witnessed_concentric_rings"
                if corpus == "irc"
                else "pivot_witnessed_concentric_rings"
            )
            for k in ("k=4", "k=6"):
                perquery[corpus][f"{const}={value}:{k}"] = got["perQueryHits"][k][arm][
                    "latch" if corpus == "irc" else "anyAns"
                ]
            row = {"corpus": corpus, "constant": const, "gridKey": grid_key, "value": value, "label": label}
            for k in ("k=4", "k=6"):
                if corpus == "irc":
                    m = got["results"][k][arm]["closingFixRecall"]
                    mlo = got["results"][k][arm]["lowOverlapClosingFixRecall"]
                    row[f"closingFixRecall@{k[2]}"] = m
                    row[f"lowOverlapClosingFixRecall@{k[2]}"] = mlo
                    hits = got["perQueryHits"][k][arm]["latch"]
                    base = d_irc
                    lo_flags = d_irc["lowOverlapFlags"]
                else:
                    m = got["results"][k][arm]["anyAnswerRecall"]
                    row[f"anyAnswerRecall@{k[2]}"] = m
                    hits = got["perQueryHits"][k][arm]["anyAns"]
                    base = d_se
                    lo_flags = None
                if corpus == "irc":
                    boot_all = paired_bootstrap_ci(
                        [b - s for b, s in zip(base["perQueryHits"][k][arm]["latch"], hits)]
                    )
                    row[f"deltaDefaultMinus@{k[2]}"] = boot_all
                    base_low = [
                        h for h, f in zip(base["perQueryHits"][k][arm]["latch"], lo_flags) if f
                    ]
                    set_low = [h for h, f in zip(hits, lo_flags) if f]
                    row[f"deltaDefaultMinusLowOverlap@{k[2]}"] = paired_bootstrap_ci(
                        [b - s for b, s in zip(base_low, set_low)]
                    )
                else:
                    row[f"deltaDefaultMinus@{k[2]}"] = paired_bootstrap_ci(
                        [b - s for b, s in zip(base["perQueryHits"][k][arm]["anyAns"], hits)]
                    )
            results.append(row)

    # ---- ring-retrieval sweep (supervised SE2 pred arm; does NOT feed the headline) ----
    ring_default = run_ring_setting("ring-default", [])
    ring_arm = "concentric_mirror_latch_pred"
    for k in ("k=4", "k=6"):
        perquery.setdefault("se_ring_pred", {})[f"default:{k}"] = ring_default["benchmarks"][
            "stack_exchange_sqa"
        ]["perQueryAnyAnswerHits"][k][ring_arm]
    ring_settings = (
        [("--tau-pivot", v, "se_ring_tau_pivot") for v in GRID["se_ring_tau_pivot"] if v != 0.55]
        + [("--tau-latch", v, "se_ring_tau_latch") for v in GRID["se_ring_tau_latch"] if v != 0.25]
    )
    for opt, value, grid_key in ring_settings:
        label = f"ring-{opt.lstrip('-')}-{str(value).replace('.', 'p')}"
        got = run_ring_setting(label, [opt, str(value)])
        se = got["benchmarks"]["stack_exchange_sqa"]
        row = {"corpus": "se_ring_pred", "constant": "tau_pivot" if "pivot" in opt else "tau_latch", "gridKey": grid_key, "value": value, "label": label}
        for k in ("k=4", "k=6"):
            m = se["results"][k][ring_arm]["anyAnswerRecall"]
            row[f"anyAnswerRecall@{k[2]}"] = m
            perquery["se_ring_pred"][f"{row['constant']}={value}:{k}"] = se["perQueryAnyAnswerHits"][k][ring_arm]
            row[f"deltaDefaultMinus@{k[2]}"] = paired_bootstrap_ci(
                [
                    b - s
                    for b, s in zip(
                        ring_default["benchmarks"]["stack_exchange_sqa"]["perQueryAnyAnswerHits"][k][ring_arm],
                        se["perQueryAnyAnswerHits"][k][ring_arm],
                    )
                ]
            )
        results.append(row)

    # ---- reproduction check ----
    reproduction = {
        "irc": {
            "headline": HEADLINE["irc"]["receipt"],
            "defaultRun": {
                "closingFixRecall@4": d_irc["results"]["k=4"]["pivot_witnessed_concentric_rings"]["closingFixRecall"],
                "closingFixRecall@6": d_irc["results"]["k=6"]["pivot_witnessed_concentric_rings"]["closingFixRecall"],
                "lowOverlapClosingFixRecall@4": d_irc["results"]["k=4"]["pivot_witnessed_concentric_rings"]["lowOverlapClosingFixRecall"],
                "lowOverlapClosingFixRecall@6": d_irc["results"]["k=6"]["pivot_witnessed_concentric_rings"]["lowOverlapClosingFixRecall"],
            },
            "exact": (
                d_irc["results"]["k=4"]["pivot_witnessed_concentric_rings"]["closingFixRecall"]
                == HEADLINE["irc"]["values"]["closingFixRecall@4"]
                and d_irc["results"]["k=6"]["pivot_witnessed_concentric_rings"]["closingFixRecall"]
                == HEADLINE["irc"]["values"]["closingFixRecall@6"]
                and d_irc["results"]["k=4"]["pivot_witnessed_concentric_rings"]["lowOverlapClosingFixRecall"]
                == HEADLINE["irc"]["values"]["lowOverlapClosingFixRecall@4"]
                and d_irc["results"]["k=6"]["pivot_witnessed_concentric_rings"]["lowOverlapClosingFixRecall"]
                == HEADLINE["irc"]["values"]["lowOverlapClosingFixRecall@6"]
            ),
        },
        "se": {
            "headline": HEADLINE["se"]["receipt"],
            "exact": (
                d_se["results"]["k=4"]["pivot_witnessed_concentric_rings"]["anyAnswerRecall"]
                == HEADLINE["se"]["values"]["anyAnswerRecall@4"]
                and d_se["results"]["k=6"]["pivot_witnessed_concentric_rings"]["anyAnswerRecall"]
                == HEADLINE["se"]["values"]["anyAnswerRecall@6"]
            ),
        },
        "se_ring_pred": {
            "headline": HEADLINE["se_ring_pred"]["receipt"],
            "exact": (
                ring_default["benchmarks"]["stack_exchange_sqa"]["results"]["k=4"][ring_arm]["anyAnswerRecall"]
                == HEADLINE["se_ring_pred"]["values"]["anyAnswerRecall@4"]
                and ring_default["benchmarks"]["stack_exchange_sqa"]["results"]["k=6"][ring_arm]["anyAnswerRecall"]
                == HEADLINE["se_ring_pred"]["values"]["anyAnswerRecall@6"]
            ),
        },
    }

    receipt = {
        "kind": "weft-threshold-sensitivity-v1",
        "spec": "gegearsyah/versieve#102",
        "round": "gegearsyah/versieve#103 measurement 5",
        "date": "2026-12-21",
        "bootstrap": {"seed": BOOTSTRAP_SEED, "resamples": BOOTSTRAP_RESAMPLES,
                      "approach": "paired_bootstrap_ci in scripts/run-weft-openpool-ringwalk-bench.py; delta = default minus setting per query"},
        "scriptsSha256": {str(PEN): sha256_file(PEN), str(RING): sha256_file(RING)},
        "grid": GRID,
        "notSwept": ORIGINS["not_swept"],
        "origins": {k: v for k, v in ORIGINS.items() if k != "not_swept"},
        "trace": {
            "ircHeadline": "results/weft-pivot-closure-bench/receipt.json -> benchmarks.ubuntuIrc.results.{k=4,k=6}.pivot_witnessed_concentric_rings; clusters from run_ubuntu_irc_bench pivot_witnessed_cluster call (scripts/run-weft-pivot-closure-bench.py, lines ~1329-1341: tau_pivot=0.60, tau_latch=0.34, tau_core=0.56, max_trap_penalty=0.15, hub_clearance_margin=0.06, max_cluster_size=28, max_provenance_hops=2) plus the strict pair-score gate >= 0.56 at line ~1272",
            "seHeadline": "results/weft-pivot-closure-bench/receipt.json -> benchmarks.stackExchangeSqa.results.{k=4,k=6}.pivot_witnessed_concentric_rings; clusters from run_se_sqa_bench per-question attachment path (scripts/run-weft-pivot-closure-bench.py, lines ~1575-1690): assign floor >= 0.28, witness attach >= 0.52, rescue >= 0.50 with clearance 0.06 and penalty < 0.15, attachment cap 12, rescue cap 2. NOT produced by any tau_pivot/tau_latch closure call.",
            "seRingPredRow": "run-weft-ring-retrieval-bench.py line ~1113 strict_latch_cluster(tgids, t_scores, tau_pivot=0.55, tau_latch=0.25) produces the SUPERVISED SE2 pred arm 0.584971 (paper row 'SE2 specialist rings'), not the 0.9249 headline; the earlier review's assumption is corrected by this trace.",
        },
        "reproduction": reproduction,
        "settingsCount": len(results) + 3,
        "perQueryHitsFile": "perquery-hits.json",
        "settings": results,
    }
    receipt["scriptSha256"] = sha256_file(Path(__file__).resolve())
    (OUT_DIR / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (OUT_DIR / "perquery-hits.json").write_text(json.dumps(perquery) + "\n", encoding="utf-8")
    print(json.dumps({"receipt": str(OUT_DIR / "receipt.json"), "elapsedSec": round(time.time() - t_start, 1),
                      "reproduction": {k: v["exact"] for k, v in reproduction.items()}}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
