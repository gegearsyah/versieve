#!/usr/bin/env python3
"""Diagnosis: which engine condition blocks same-contract provenance merges.

Runs the unmodified engine through the worker at six settings, twice each
(provenance null vs same-contract pairs), and reports cluster shape, recall@4
and unitsMoved. Also counts same-contract pairs at or above 0.56 and in-contract
hubs. CPU only, no training.
"""

from __future__ import annotations

import os

os.environ["HF_HOME"] = "D:/weft-models/huggingface"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")

import importlib.util
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "weft-structure-link-closure-bench"
BENCH_PATH = ROOT / "scripts" / "run-weft-structure-link-closure-bench.py"

SETTINGS: dict[str, dict[str, Any]] = {
    "S1": {"tauPivot": 0.60, "tauLatch": 0.34, "tauCore": 0.56, "hubClearanceMargin": 0.08, "maxClusterSize": 24},
    "S2": {"tauPivot": 0.60, "tauLatch": 0.34, "tauCore": 0.56, "hubClearanceMargin": -1, "maxClusterSize": 24},
    "S3": {"tauPivot": 0.60, "tauLatch": 0.34, "tauCore": 0.56, "hubClearanceMargin": 0.08, "maxClusterSize": 128},
    "S4": {"tauPivot": 0.60, "tauLatch": 0.34, "tauCore": 0.45, "hubClearanceMargin": 0.08, "maxClusterSize": 24},
    "S5": {"tauPivot": 0.45, "tauLatch": 0.34, "tauCore": 0.45, "hubClearanceMargin": 0.08, "maxClusterSize": 24},
    "S6": {"tauPivot": 0.45, "tauLatch": 0.34, "tauCore": 0.45, "hubClearanceMargin": -1, "maxClusterSize": 128},
}


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_metrics(clusters: list[list[int]], ret: dict, unit_ids, id_to_global, unique_q, queries, bench, contract_of, all_set, contract_sizes) -> tuple[dict, dict[int, frozenset[int]]]:
    over = bench.over_merge(clusters, contract_of, all_set, contract_sizes)
    mapping = {q: [id_to_global[u] for u in sel if u != unit_ids[q]][: bench.QUERY_K]
               for q, sel in zip(unique_q, ret["retrieval"])}
    recall = bench.evaluate(queries, lambda q: mapping[q])
    membership = {u: frozenset(cl) for cl in clusters for u in cl}
    return {"overMerge": over, "recallAt4": recall}, membership


def main() -> int:
    bench = load_module("weft_structure_link_bench", BENCH_PATH)
    pivot = load_module("weft_pivot_closure_bench", ROOT / "scripts" / "run-weft-pivot-closure-bench.py")
    import torch

    assert torch.cuda.is_available() is False, "CUDA must not be available"
    assert bench.sha256_file(bench.DATASET) == bench.DATASET_SHA, "dataset hash mismatch"

    data = json.loads(bench.DATASET.read_text(encoding="utf-8"))["data"]
    texts, contract_of, by_contract, labels = bench.build_corpus(data)
    n = len(texts)
    print(f"[data] passages={n}", flush=True)

    tmp_ctx = tempfile.TemporaryDirectory(prefix="weft-slcb-diag-")
    tmpdir = Path(tmp_ctx.name)
    t0 = time.perf_counter()
    embed_cache = Path(tempfile.gettempdir()) / "weft-slcb-passage-emb-v1.npy"
    vecs = pivot.embed_texts_cpu(bench.ENCODER, texts, embed_cache)
    vecs = np.ascontiguousarray(vecs, dtype=np.float32)
    assert vecs.shape == (n, 384)
    print(f"[embed] {time.perf_counter() - t0:.1f}s", flush=True)

    top_idx, top_score = bench.global_topk(vecs, bench.TOP_K)
    pair_score: dict[tuple[int, int], float] = {}
    for c, idxs in by_contract.items():
        sub = vecs[idxs] @ vecs[idxs].T
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                pair_score[(idxs[a], idxs[b])] = float(sub[a, b])
    for i in range(n):
        for j, sc in zip(top_idx[i], top_score[i]):
            a, b = (i, int(j)) if i < int(j) else (int(j), i)
            prev = pair_score.get((a, b))
            if prev is None or sc > prev:
                pair_score[(a, b)] = float(sc)
    keys = sorted(pair_score)
    pair_list = [[i, j, pair_score[(i, j)]] for i, j in keys]
    provenance = [[i, j] for i, j in keys if contract_of[i] == contract_of[j]]

    pos_in_contract: dict[int, int] = {}
    for c, idxs in by_contract.items():
        for p, gi in enumerate(idxs):
            pos_in_contract[gi] = p
    unit_ids = [f"{int(contract_of[i])}:{pos_in_contract[i]}" for i in range(n)]
    id_to_global = {u: i for i, u in enumerate(unit_ids)}
    assert len(id_to_global) == n

    odd_contracts = [c for c in range(len(data)) if c % 2 == 1]
    queries = bench.contract_queries(odd_contracts, labels)
    unique_q = sorted({q for q, _ in queries})
    flat_rank = {q: [int(j) for j in top_idx[q][:8]] for q in unique_q}
    seeds = [[unit_ids[q], bench.QUERY_K, [unit_ids[j] for j in flat_rank[q]]] for q in unique_q]
    all_set = set(range(len(data)))
    contract_sizes = {c: len(idxs) for c, idxs in by_contract.items()}
    print(f"[queries] {len(queries)}", flush=True)

    # Plain counts, no clustering.
    count_a = sum(
        1 for (i, j), s in pair_score.items() if contract_of[i] == contract_of[j] and s >= 0.56
    )
    hub_passages = 0
    contracts_with_hub = 0
    for c, idxs in by_contract.items():
        found = False
        if len(idxs) >= 2:
            for h in idxs:
                if all(pair_score[(h, j) if h < j else (j, h)] >= 0.56 for j in idxs if j != h):
                    hub_passages += 1
                    found = True
        if found:
            contracts_with_hub += 1
    counts = {
        "A_sameContractPairsScoreGE056": count_a,
        "B": {
            "contractsWithHub": contracts_with_hub,
            "contractsWithoutHub": len(data) - contracts_with_hub,
            "hubPassages": hub_passages,
        },
    }
    print(f"[counts] A={count_a} hubContracts={contracts_with_hub} hubPassages={hub_passages}", flush=True)

    diagnosis: dict[str, Any] = {
        "kind": "weft-structure-link-closure-diagnosis",
        "datasetSha256": bench.DATASET_SHA,
        "encoder": bench.ENCODER,
        "device": "cpu",
        "cudaInitialised": False,
        "noTrainingUsed": True,
        "settings": SETTINGS,
        "counts": counts,
        "runs": {},
        "measure2": {"evaluationContracts": "odd index", "queries": len(queries)},
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "diagnosis.json"

    def flush() -> None:
        out_path.write_text(json.dumps(diagnosis, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    for name, cfg in SETTINGS.items():
        run: dict[str, Any] = {}
        for arm, prov in (("strict", None), ("links", provenance)):
            t0 = time.perf_counter()
            out, sec = bench.run_worker(
                {"mode": "cluster", "unitIds": unit_ids, "pairScores": pair_list,
                 "provenance": prov, **cfg}, tmpdir, f"{name}-{arm}"
            )
            clusters = [[id_to_global[u] for u in cl] for cl in out["clusters"]]
            assert sum(len(cl) for cl in clusters) == n
            ret, _ = bench.run_worker(
                {"mode": "retrieve", "rings": out["rings"], "seeds": seeds}, tmpdir, f"{name}-{arm}-ret"
            )
            metrics, membership = run_metrics(
                clusters, ret, unit_ids, id_to_global, unique_q, queries,
                bench, contract_of, all_set, contract_sizes,
            )
            metrics["clusters"] = len(clusters)
            metrics["buildSeconds"] = round(sec, 3)
            metrics["membership"] = membership
            run[arm] = metrics
            print(f"[{name}/{arm}] clusters={len(clusters)} recall={metrics['recallAt4']['meanRecallAt4']:.4f} {sec:.1f}s", flush=True)
        m_strict = run["strict"].pop("membership")
        m_links = run["links"].pop("membership")
        # membership is keyed by passage position, clusters hold positions
        run["unitsMoved"] = sum(1 for i in range(n) if m_strict[i] != m_links[i])
        diagnosis["runs"][name] = run
        flush()

    # Diagnosis section.
    def row(name: str) -> str:
        r = diagnosis["runs"][name]
        links = r["links"]
        o = links["overMerge"]
        return (f"| {name} | {links['clusters']} | {o['meanSize']:.2f} | "
                f"{links['recallAt4']['meanRecallAt4']:.4f} | {r['unitsMoved']} |")

    def delta(name: str) -> float:
        r = diagnosis["runs"][name]
        return r["links"]["recallAt4"]["meanRecallAt4"] - r["strict"]["recallAt4"]["meanRecallAt4"]

    best_name = max(("S2", "S3", "S4", "S5", "S6"), key=lambda k: diagnosis["runs"][k]["unitsMoved"])
    labels = {"S2": "the external-hub clearance", "S3": "the cluster size cap",
              "S4": "the witness bar", "S5": "the trigger and witness bars", "S6": "all three together"}
    s1 = diagnosis["runs"]["S1"]
    sentences = [
        f"1. At S1 provenance moved {s1['unitsMoved']} of {n} passages and recall@4 changed by {delta('S1'):+.4f} against strict.",
        f"2. Switching clearance off (S2) moved {diagnosis['runs']['S2']['unitsMoved']} passages (recall {delta('S2'):+.4f}); raising the cap to 128 (S3) moved {diagnosis['runs']['S3']['unitsMoved']} (recall {delta('S3'):+.4f}).",
        f"3. A 0.45 witness bar (S4) moved {diagnosis['runs']['S4']['unitsMoved']} (recall {delta('S4'):+.4f}); a 0.45 trigger with a 0.45 witness bar (S5) moved {diagnosis['runs']['S5']['unitsMoved']} (recall {delta('S5'):+.4f}); all relaxed (S6) moved {diagnosis['runs']['S6']['unitsMoved']} (recall {delta('S6'):+.4f}).",
        f"4. A = {count_a} same-contract pairs score at least 0.56; {contracts_with_hub} of {len(data)} contracts contain a hub, {len(data) - contracts_with_hub} contain none, with {hub_passages} hub passages in total.",
        f"5. The condition blocking the most provenance merges is {labels[best_name]}, because relaxing it moved the most passages of the five relaxations.",
    ]
    table = ("| Setting | Clusters | Mean size | Recall@4 | unitsMoved |\n"
             "|---|---|---|---|---|\n" + "\n".join(row(k) for k in SETTINGS))
    section = f"""

## Diagnosis

Engine guard confirmed by reading lines 954-965: with `hubClearanceMargin = -1` the veto `nb.score > sw + 1` can never hold (scores are at most 1, `sw` at least 0), so the external-hub test always passes.
Over-merge and recall are over all 510 contracts; the query set is the same 2,139 odd-contract queries. `unitsMoved` compares passage membership against the no-provenance run at the same setting. The table reports the links (provenance) run; all twelve runs are in `diagnosis.json`.

{table}

{chr(10).join(sentences)}
"""
    report = OUT_DIR / "REPORT.md"
    if report.is_file():
        report.write_text(report.read_text(encoding="utf-8").rstrip() + section, encoding="utf-8")
    else:
        (OUT_DIR / "DIAGNOSIS.md").write_text(section.lstrip(), encoding="utf-8")
    print(json.dumps({"diagnosis": str(out_path)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
