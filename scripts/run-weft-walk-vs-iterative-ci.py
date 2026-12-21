#!/usr/bin/env python3
"""Paired bootstrap interval, over questions, of ring walk minus the iterative
retrieval loop on the MuSiQue open pool (2,417 questions, 21,100 passages),
on `all_hops@10`, for proposers `bm25_okapi` and `minilm_l6`.

Reproduction checks before pairing:
  1. Ring-walk arm re-derived per-question hits aggregate to the ring-walk
     receipt's `openPool21100.proposers.<p>.ringWalk.k10.allHopsHitRate`
     (and the flat hits to the flat value) from
     results/weft-openpool-ringwalk-bench/receipt.json.
  2. Iterative arm recomputed from results/weft-iterative-retrieval-baseline/
     scores-iterative-retrieval-q2417.jsonl aggregates to that receipt's
     `metrics.<p>.iterative.k10.allHopsHitRate`.
  3. Cross-receipt: ring-walk receipt flat k10 = iterative receipt
     flatRecomputed k10 (same flat semantics, same question order).
  4. Alignment by question id: the per-question-hits receipt's questionIdHashes
     equal sha256(item id)[:16] for the item indexes of the iterative rows.

Text-free outputs; no question or passage text is written (item ids are
hashed). Run from the repo root.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

RINGWALK_RECEIPT = ROOT / "results" / "weft-openpool-ringwalk-bench" / "receipt.json"
ITER_RECEIPT = ROOT / "results" / "weft-iterative-retrieval-baseline" / "receipt-iterative-retrieval-q2417.json"
ITER_SCORES = ROOT / "results" / "weft-iterative-retrieval-baseline" / "scores-iterative-retrieval-q2417.jsonl"
HITS_RECEIPT = ROOT / "results" / "weft-walk-vs-iterative" / "bench-run" / "per-question-hits.json"
OUT_DIR = ROOT / "results" / "weft-walk-vs-iterative"

PROPOSERS = ["bm25_okapi", "minilm_l6"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_ringwalk_module():
    spec = importlib.util.spec_from_file_location(
        "open_mod", ROOT / "scripts" / "run-weft-openpool-ringwalk-bench.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ring_receipt = json.loads(RINGWALK_RECEIPT.read_text(encoding="utf-8"))
    iter_receipt = json.loads(ITER_RECEIPT.read_text(encoding="utf-8"))
    hits_receipt = json.loads(HITS_RECEIPT.read_text(encoding="utf-8"))
    open_mod = load_ringwalk_module()

    # 1. Ring-walk arm per-question hits -> compare with the original receipt.
    items = [
        json.loads(ln)
        for ln in Path(ring_receipt["inputs"]["musiqueDev"]["path"]).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    corpus = open_mod.load_musique_open_corpus(
        Path(ring_receipt["inputs"]["musiqueDev"]["path"]),
        open_mod.DEFAULT_COUNTERPART_DIR,
    )
    open_records = corpus["open_records"]
    assert len(open_records) == 2417 and len(items) == 2417

    checks: dict[str, Any] = {}
    ring_arms: dict[str, dict[str, list[int]]] = {}
    for p in PROPOSERS:
        pq = hits_receipt["openPool21100"]["proposers"][p]
        ring_arms[p] = {"ringWalk": pq["ringWalk"], "flat": pq["flat"]}
        ref = ring_receipt["openPool21100"]["proposers"][p]
        checks[f"ringWalkAgg.{p}"] = {
            "computed": round(float(sum(pq["ringWalk"]) / len(pq["ringWalk"])), 4),
            "referred": ref["ringWalk"]["k10"]["allHopsHitRate"],
            "passed": round(float(sum(pq["ringWalk"]) / len(pq["ringWalk"])), 4)
            == ref["ringWalk"]["k10"]["allHopsHitRate"],
        }
        checks[f"flatAgg.{p}"] = {
            "computed": round(float(sum(pq["flat"]) / len(pq["flat"])), 4),
            "referred": ref["flat"]["k10"]["allHopsHitRate"],
            "passed": round(float(sum(pq["flat"]) / len(pq["flat"])), 4)
            == ref["flat"]["k10"]["allHopsHitRate"],
        }

    # 2. Iterative arm recomputed from the scores file, keyed by questionIndex.
    rows: dict[int, dict[str, Any]] = {}
    for ln in ITER_SCORES.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            rows[int(r["questionIndex"])] = r
    assert sorted(rows) == list(range(2417)), "iterative scores must cover questionIndex 0..2416"
    iter_arms: dict[str, dict[str, list[int]]] = {}
    for p in PROPOSERS:
        rankings = [rows[qi][p]["ranking"] for qi in range(2417)]
        summary, per_q_ah, _ = open_mod.eval_retrieval_metrics(open_records, {10: [r[:10] for r in rankings]})
        recomputed = round(float(summary["k10"]["allHopsHitRate"]), 4)
        referred = iter_receipt["metrics"][p]["iterative"]["k10"]["allHopsHitRate"]
        checks[f"iterativeAgg.{p}"] = {"computed": recomputed, "referred": referred, "passed": recomputed == referred}
        iter_arms[p] = [int(v) for v in per_q_ah[10]]

    # 3. Cross-receipt flat equality.
    cross = all(
        ring_receipt["openPool21100"]["proposers"][p]["flat"]["k10"]["allHopsHitRate"]
        == iter_receipt["metrics"][p]["flatRecomputed"]["k10"]["allHopsHitRate"]
        for p in PROPOSERS
    )
    checks["flatCrossReceiptEquality"] = {"computed": cross, "referred": "ringWalk.flat.k10 == iterative.flatRecomputed.k10", "passed": cross}

    # 4. Alignment by hashed question id.
    id_hashes_all = [hashlib.sha256(str(it["id"]).encode("utf-8")).hexdigest()[:16] for it in items]
    hits_hashes = hits_receipt["questionIdHashes"]
    iter_hashes = [id_hashes_all[qi] for qi in range(2417)]
    checks["questionIdAlignment"] = {
        "computed": f"{len(set(hits_hashes))} distinct of {len(hits_hashes)}",
        "referred": "ring-walk hits receipt ids == iterative questionIndex ids",
        "passed": hits_hashes == iter_hashes and len(set(hits_hashes)) == 2417,
    }

    # Paired bootstrap, same helper the benches use (10,000 resamples, seed 20261203).
    intervals: dict[str, Any] = {}
    for p in PROPOSERS:
        deltas = [w - i for w, i in zip(ring_arms[p]["ringWalk"], iter_arms[p])]
        ci = open_mod.paired_bootstrap_ci(deltas)
        intervals[p] = ci

    receipt: dict[str, Any] = {
        "kind": "weft-walk-vs-iterative-ci-v1",
        "schemaVersion": 1,
        "pool": {"questions": 2417, "passages": 21100},
        "metric": "all_hops@10",
        "comparison": "ringWalk minus iterativeRetrievalLoop, paired over questions",
        "bootstrap": {"resamples": open_mod.BOOTSTRAP_RESAMPLES, "seed": open_mod.SEED, "interval": "percentile95"},
        "interpreters": {
            "python": sys.executable.replace("\\", "/"),
        },
        "inputs": {
            "ringwalkReceipt": {"path": str(RINGWALK_RECEIPT).replace("\\", "/"), "sha256": sha256_file(RINGWALK_RECEIPT)},
            "iterativeReceipt": {"path": str(ITER_RECEIPT).replace("\\", "/"), "sha256": sha256_file(ITER_RECEIPT)},
            "iterativeScores": {"path": str(ITER_SCORES).replace("\\", "/"), "sha256": sha256_file(ITER_SCORES)},
            "perQuestionHits": {"path": str(HITS_RECEIPT).replace("\\", "/"), "sha256": sha256_file(HITS_RECEIPT)},
            "musiqueDev": {
                "sha256": ring_receipt["inputs"]["musiqueDev"]["sha256"],
                "ringwalkReceiptScriptSha256": ring_receipt["inputs"]["scriptSha256"],
            },
            "runs": {
                "ringwalkPerQuestionHitsScriptSha256": hits_receipt["inputs"]["scriptSha256"],
                "ciScriptSha256": sha256_file(Path(__file__).resolve()),
                "benchRunReceiptSha256": sha256_file(HITS_RECEIPT.parent / "receipt.json"),
            },
        },
        "reproductionChecks": checks,
        "allChecksPassed": all(c["passed"] for c in checks.values()),
        "intervals": intervals,
        "aggregates": {
            p: {
                "ringWalkAllHopsAt10": round(sum(ring_arms[p]["ringWalk"]) / 2417, 4),
                "iterativeAllHopsAt10": round(sum(iter_arms[p]) / 2417, 4),
            }
            for p in PROPOSERS
        },
        # Text-free audit trail: 0/1 hit arrays and hashed question ids only.
        "questionIdHashes": id_hashes_all,
        "perQuestionHits": {
            p: {"ringWalk": ring_arms[p]["ringWalk"], "iterative": iter_arms[p]} for p in PROPOSERS
        },
    }

    receipt_path = OUT_DIR / "receipt.json"
    receipt_sha = open_mod.write_receipt_json(receipt_path, receipt)

    lines: list[str] = []
    lines.append("# Ring walk vs. iterative retrieval loop on the MuSiQue open pool (all_hops@10)")
    lines.append("")
    lines.append(f"- Receipt `{receipt_path}` sha256 `{receipt_sha}`.")
    lines.append(
        "- Paired bootstrap over the 2,417 questions: 10,000 resamples, seed 20261203, "
        "95% percentile interval; same helper as the bench receipts (`paired_bootstrap_ci`)."
    )
    lines.append("")
    lines.append("| Proposer | Ring walk all_hops@10 | Iterative all_hops@10 | Delta (95% CI) | better/worse/tied | p (one-sided) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for p in PROPOSERS:
        ci = intervals[p]
        lines.append(
            f"| `{p}` | {receipt['aggregates'][p]['ringWalkAllHopsAt10']:.4f} "
            f"| {receipt['aggregates'][p]['iterativeAllHopsAt10']:.4f} "
            f"| {ci['meanDelta']:+.4f} [{ci['ci95Low']:+.4f}, {ci['ci95High']:+.4f}] "
            f"| {ci['better']}/{ci['worse']}/{ci['tied']} | {ci['pValueOneSided']:.4f} |"
        )
    lines += ["", "## Reproduction checks", ""]
    for name, c in checks.items():
        lines.append(f"- `{name}`: computed `{c.get('computed')}`, referred `{c.get('referred')}` -> "
                     f"{'PASS' if c['passed'] else 'FAIL'}")
    lines += [
        "",
        "- Question alignment by id hash: the two arms cover the same 2,417 question ids (check above).",
        "- Ring-walk arm reproduced with the opt-in `--per-question-hits` flag on "
        "`run-weft-openpool-ringwalk-bench.py`; defaults and existing outputs unchanged, its run artifacts in `bench-run/`.",
    ]
    (OUT_DIR / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    print(json.dumps({"receiptSha256": receipt_sha, "allChecksPassed": receipt["allChecksPassed"],
                      "intervals": intervals}, indent=2))
    return 0 if receipt["allChecksPassed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
