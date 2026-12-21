#!/usr/bin/env python3
"""Measurement 1 of the ring reviewer-proofing round (issue #103).

Read-only analysis of the two rows of `tab:retrieval` (Stack Exchange block):
- "Ring index on gold threads (reference)": any-answer recall 0.914 (k=4) /
  0.994 (k=6), from results/weft-v2-ring-retrieval-bench/receipt.json,
  arm `concentric_mirror_latch_gold` of scripts/run-weft-ring-retrieval-bench.py.
- "Pivot-Witnessed Rings (auto, 0 train)": 0.9249 / 0.9364, from
  results/weft-pivot-closure-layout-bench/receipt.json, arm
  `pivot_witnessed_concentric_rings` of scripts/run-weft-pivot-closure-bench.py
  (per-query 0/1 hits taken from the same-run CI receipt
  results/weft-pivot-closure-layout-bench-ci/receipt.json).

Both arms are judged by the same hit rule: a hit at budget k is any unit of
type "answer" belonging to the query's gold thread inside the arm's first k
retrieved units. This script re-runs the gold arm per query by importing the
ring bench module (same functions, same inputs), classifies every query where
the automatic ring hits and the gold index does not, and writes a text-free
receipt to results/weft-gold-thread-reference-analysis/.

CPU only.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import hashlib
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DEPTH = 32  # generous budget used only for the beyond-k classification

CORPUS_DIR = ROOT / "results" / "weft-se-corpus-sqa"
PAIRS_NPZ = ROOT / "results" / "weft-se-scores-sqa" / "pairs.npz"
EVALQ_JSONL = ROOT / "results" / "weft-se-evalq-sqa" / "eval-questions.jsonl"
HEADLINE_RECEIPT = ROOT / "results" / "weft-v2-ring-retrieval-bench" / "receipt.json"
LAYOUT_RECEIPT = ROOT / "results" / "weft-pivot-closure-layout-bench" / "receipt.json"
CI_RECEIPT = ROOT / "results" / "weft-pivot-closure-layout-bench-ci" / "receipt.json"
OUT_DIR = ROOT / "results" / "weft-gold-thread-reference-analysis"


def load_module(name: str, path: Path) -> Any:
    if not path.is_file():
        raise SystemExit(f"missing script: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ring = load_module("weft_ring_bench", ROOT / "scripts" / "run-weft-ring-retrieval-bench.py")

    units = json.loads((CORPUS_DIR / "units.json").read_text(encoding="utf-8"))
    threads = json.loads((CORPUS_DIR / "threads.json").read_text(encoding="utf-8"))
    splits = json.loads((CORPUS_DIR / "splits.json").read_text(encoding="utf-8"))
    eval_threads = set(splits["evalThreadKeys"])

    # identical construction to run_se_sqa_benchmark (scripts/run-weft-ring-retrieval-bench.py:1021-1036)
    eval_unit_records = sorted(
        (u for u in units.values() if u["thread"] in eval_threads),
        key=lambda u: (u["theme"], u.get("createdAt") or "", u["key"]),
    )
    eval_keys = [u["key"] for u in eval_unit_records]
    key_to_gid = {k: i for i, k in enumerate(eval_keys)}
    bodies = [u["text"] for u in eval_unit_records]
    authors = [u.get("userId") for u in eval_unit_records]
    tok_sets = [set(ring.tokenize(b)) for b in bodies]
    utypes = [u["type"] for u in eval_unit_records]

    # eval-to-eval pair scores, identical to lines 1038-1064
    with np.load(PAIRS_NPZ, allow_pickle=False) as data:
        npz_keys = [str(k) for k in data["unitKeys"]]
        npz_a = np.asarray(data["a"], dtype=np.int64)
        npz_b = np.asarray(data["b"], dtype=np.int64)
        npz_s = np.asarray(data["linkScore"], dtype=np.float64)
    npz_to_gid = np.full(len(npz_keys), -1, dtype=np.int32)
    for idx, uk in enumerate(npz_keys):
        if uk in key_to_gid:
            npz_to_gid[idx] = key_to_gid[uk]
    ga = npz_to_gid[npz_a]
    gb = npz_to_gid[npz_b]
    mask = (ga >= 0) & (gb >= 0)
    theme_by_gid = [u["theme"] for u in eval_unit_records]
    eval_pair_scores: dict[tuple[int, int], float] = {}
    scores_by_theme: dict[str, dict[tuple[int, int], float]] = defaultdict(dict)
    for pos in np.nonzero(mask)[0].tolist():
        u, v = int(ga[pos]), int(gb[pos])
        if u != v:
            pair = (u, v) if u < v else (v, u)
            sc = float(npz_s[pos])
            eval_pair_scores[pair] = sc
            if theme_by_gid[u] == theme_by_gid[v]:
                scores_by_theme[theme_by_gid[u]][pair] = sc

    # gold-thread ring index, identical to lines 1067-1082
    gold_ring_index = ring.RingKnowledgeIndex()
    ring_of_thread: dict[str, int] = {}
    for tid in sorted(eval_threads):
        m_gids = sorted(
            (key_to_gid[k] for k in threads[tid]["unitKeys"] if k in key_to_gid),
            key=lambda g: (eval_unit_records[g].get("createdAt") or "", g),
        )
        if not m_gids:
            continue
        ordered_g, piv_g = ring.build_concentric_ring_from_cluster(
            m_gids, eval_pair_scores, authors, tok_sets
        )
        ring_of_thread[tid] = len(gold_ring_index.rings)
        gold_ring_index.add_ring(ordered_g, piv_g)

    # predicted strict-latch ring index (lines 1103-1118), recomputed as a second
    # verification arm against the headline receipt
    by_theme: dict[str, list[int]] = defaultdict(list)
    for gid, u in enumerate(eval_unit_records):
        by_theme[u["theme"]].append(gid)
    pred_ring_index = ring.RingKnowledgeIndex()
    for theme in sorted(by_theme):
        tgids = by_theme[theme]
        t_scores = scores_by_theme.get(theme, {})
        for cl in ring.strict_latch_cluster(tgids, t_scores, tau_pivot=0.55, tau_latch=0.25):
            ordered_c, piv_c = ring.build_concentric_ring_from_cluster(cl, t_scores, authors, tok_sets)
            pred_ring_index.add_ring(ordered_c, piv_c)

    # 865 multi-unit eval questions, identical filter and sort (lines 1125-1163)
    eval_qs: list[dict[str, Any]] = []
    with EVALQ_JSONL.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            tid = row["threadKey"]
            if tid not in eval_threads:
                continue
            t_keys = threads[tid]["unitKeys"]
            if len(t_keys) < 4:
                continue
            ans_gids = [
                key_to_gid[k]
                for k in t_keys
                if k in key_to_gid and eval_unit_records[key_to_gid[k]]["type"] == "answer"
            ]
            if not ans_gids:
                continue
            best_ans = max(ans_gids, key=lambda g: (eval_unit_records[g]["score"], -g))
            q_gids = [
                key_to_gid[k]
                for k in t_keys
                if k in key_to_gid and eval_unit_records[key_to_gid[k]]["type"] == "question"
            ]
            q_author = eval_unit_records[q_gids[0]]["userId"] if q_gids else None
            eval_qs.append({
                "id": row["id"],
                "theme": row["theme"],
                "threadKey": tid,
                "question": row["question"],
                "bestAns": best_ans,
                "allAns": set(ans_gids),
                "qAuthor": q_author,
            })
    eval_qs.sort(key=lambda r: (r["theme"], r["id"]))
    qn = len(eval_qs)

    bm25 = ring.FastBM25Index(bodies)
    pre_deep = [bm25.topk(q["question"], ANALYSIS_DEPTH) for q in eval_qs]

    ci = json.loads(CI_RECEIPT.read_text(encoding="utf-8"))
    auto_hits = {
        k: ci["benchmarks"]["stackExchangeSqa"]["perQueryAnyAnswer"][k]["pivot_witnessed_concentric_rings"]
        for k in ("k=4", "k=6")
    }
    for k in ("k=4", "k=6"):
        if len(auto_hits[k]) != qn:
            raise SystemExit(f"auto per-query hits length {len(auto_hits[k])} != {qn} at {k}")
    headline = json.loads(HEADLINE_RECEIPT.read_text(encoding="utf-8"))
    layout = json.loads(LAYOUT_RECEIPT.read_text(encoding="utf-8"))

    per_query_deep: dict[int, set[int]] = {}
    per_query_gold: dict[int, list[set[int]]] = {}  # qi -> [sel@k4, sel@k6]
    recalls: dict[str, Any] = {}
    confusion: dict[str, Any] = {}
    categories: dict[str, Any] = {}
    per_query_indices: dict[str, Any] = {}

    for ki, k in enumerate((4, 6)):
        key = f"k={k}"
        gold_any = 0
        gold_best = 0
        gold_disj = 0
        pred_any = 0
        auto = auto_hits[key]
        both = ring_only = gold_only = neither = 0
        cat_qi = {"a": [], "b": [], "c": [], "d": []}
        d_detail: dict[str, int] = defaultdict(int)
        gold_topk_type_counts: dict[str, int] = defaultdict(int)
        beyond_rank_sum = 0
        beyond_rank_n = 0
        via_ring = 0
        via_fallback = 0
        seed_in_query_ring = 0
        gold_only_qi: list[int] = []
        for qi, qrow in enumerate(eval_qs):
            ranked = pre_deep[qi]
            fallback = ranked[:k]
            seed = ranked[0]
            sel_ids, _ = gold_ring_index.retrieve(seed, k, fallback)
            sel = set(sel_ids)
            hit = bool(sel & qrow["allAns"])
            gold_any += int(hit)
            gold_best += int(qrow["bestAns"] in sel)
            gold_disj += int(any(
                authors[u] is not None and authors[u] != qrow["qAuthor"]
                for u in (sel & qrow["allAns"])
            ))
            pred_sel, _ = pred_ring_index.retrieve(seed, k, fallback)
            pred_any += int(bool(set(pred_sel) & qrow["allAns"]))
            auto_hit = int(bool(auto[qi]))

            if auto_hit and hit:
                both += 1
            elif auto_hit and not hit:
                ring_only += 1
                if qi not in per_query_gold:
                    deep_ids, _ = gold_ring_index.retrieve(seed, ANALYSIS_DEPTH, ranked)
                    per_query_deep[qi] = list(deep_ids)
                    per_query_gold[qi] = [None, None]
                per_query_gold[qi][ki] = sel
                # classification of this query (resolved after the k loop,
                # because category (a) is judged against the deeper budget)
            elif hit and not auto_hit:
                gold_only += 1
                gold_only_qi.append(qi)
            else:
                neither += 1

        # resolve ring-hit & gold-miss categories against the deep budget
        for qi in sorted(per_query_gold):
            if per_query_gold[qi][ki] is None:
                continue
            qrow = eval_qs[qi]
            k_sel = per_query_gold[qi][ki]
            deep = per_query_deep[qi]
            deep_set = set(deep)
            seed = pre_deep[qi][0]
            for u in k_sel:
                gold_topk_type_counts[f"type_{utypes[u]}"] += 1
            ans_in_sel = [u for u in k_sel if utypes[u] == "answer"]
            # on a gold miss every answer unit in the top k is outside the gold thread
            b_ev = len(ans_in_sel) > 0
            beyond = [u for u in (deep_set - k_sel) if u in qrow["allAns"]]
            a_ev = len(beyond) > 0
            if a_ev and b_ev:
                cat_qi["c"].append(qi)
            elif a_ev:
                cat_qi["a"].append(qi)
            elif b_ev:
                cat_qi["b"].append(qi)
            else:
                cat_qi["d"].append(qi)
                d_detail["noAnswerUnitsInTopK"] += 1
            for u in beyond:
                if ring_of_thread.get(qrow["threadKey"]) == gold_ring_index.unit_to_ring.get(seed):
                    via_ring += 1
                else:
                    via_fallback += 1
                beyond_rank_sum += deep.index(u) + 1
                beyond_rank_n += 1
            if ring_of_thread.get(qrow["threadKey"]) == gold_ring_index.unit_to_ring.get(seed):
                seed_in_query_ring += 1

        confusion[key] = {
            "bothHit": both,
            "autoOnlyRingHitGoldMiss": ring_only,
            "goldOnlyGoldHitRingMiss": gold_only,
            "neither": neither,
        }
        categories[key] = {
            "a_answerBeyondK": len(cat_qi["a"]),
            "b_onlyForeignAnswersInTopK": len(cat_qi["b"]),
            "c_bothKinds": len(cat_qi["c"]),
            "d_other": len(cat_qi["d"]),
            "dSubtypes": dict(d_detail),
            "beyondKAnswerReachedViaSeedRingExansion": via_ring,
            "beyondKAnswerReachedViaFallbackRanking": via_fallback,
            "seedUnitInsideQueryThreadRing": seed_in_query_ring,
            "goldTopKUnitTypes": dict(gold_topk_type_counts),
            "beyondKAnswerWalkRankSum": beyond_rank_sum,
            "beyondKAnswersCounted": beyond_rank_n,
            "beyondKAnswerMeanWalkRank": round(beyond_rank_sum / beyond_rank_n, 3) if beyond_rank_n else 0.0,
        }
        per_query_indices[key] = {
            "autoHitGoldMiss": cat_qi["a"] + cat_qi["b"] + cat_qi["c"] + cat_qi["d"],
            "autoHitGoldMiss_categoryA": cat_qi["a"],
            "autoHitGoldMiss_categoryB": cat_qi["b"],
            "autoHitGoldMiss_categoryC": cat_qi["c"],
            "autoHitGoldMiss_categoryD": cat_qi["d"],
            "goldHitAutoMiss": gold_only_qi,
        }
        recalls[key] = {
            "goldAnyAnswerRecall": round(gold_any / qn, 6),
            "goldBestAnswerRecall": round(gold_best / qn, 6),
            "goldAuthorDisjointCounterpartCoverage": round(gold_disj / qn, 6),
            "predStrictLatchAnyAnswerRecall": round(pred_any / qn, 6),
            "autoAnyAnswerRecallFromRecordedPerQuery": round(sum(int(x) for x in auto) / qn, 6),
        }

    headline_se = headline["benchmarks"]["stack_exchange_sqa"]["results"]
    layout_se = layout["benchmarks"]["stackExchangeSqa"]["results"]
    verification = {
        "goldMatchesHeadline": {
            "any4": recalls["k=4"]["goldAnyAnswerRecall"] == headline_se["k=4"]["concentric_mirror_latch_gold"]["anyAnswerRecall"],
            "any6": recalls["k=6"]["goldAnyAnswerRecall"] == headline_se["k=6"]["concentric_mirror_latch_gold"]["anyAnswerRecall"],
            "best4": recalls["k=4"]["goldBestAnswerRecall"] == headline_se["k=4"]["concentric_mirror_latch_gold"]["bestAnswerRecall"],
            "best6": recalls["k=6"]["goldBestAnswerRecall"] == headline_se["k=6"]["concentric_mirror_latch_gold"]["bestAnswerRecall"],
            "disjoint4": recalls["k=4"]["goldAuthorDisjointCounterpartCoverage"] == headline_se["k=4"]["concentric_mirror_latch_gold"]["authorDisjointCounterpartCoverage"],
            "disjoint6": recalls["k=6"]["goldAuthorDisjointCounterpartCoverage"] == headline_se["k=6"]["concentric_mirror_latch_gold"]["authorDisjointCounterpartCoverage"],
        },
        "predArmMatchesHeadline": {
            "any4": recalls["k=4"]["predStrictLatchAnyAnswerRecall"] == headline_se["k=4"]["concentric_mirror_latch_pred"]["anyAnswerRecall"],
            "any6": recalls["k=6"]["predStrictLatchAnyAnswerRecall"] == headline_se["k=6"]["concentric_mirror_latch_pred"]["anyAnswerRecall"],
        },
        "autoMatchesLayoutReceipt": {
            "any4": recalls["k=4"]["autoAnyAnswerRecallFromRecordedPerQuery"] == layout_se["k=4"]["center"]["anyAnswerRecall"],
            "any6": recalls["k=6"]["autoAnyAnswerRecallFromRecordedPerQuery"] == layout_se["k=6"]["center"]["anyAnswerRecall"],
        },
    }
    if not all(verification["goldMatchesHeadline"].values()):
        raise SystemExit(f"gold arm does not reproduce the headline receipt: {verification}")

    receipt = {
        "kind": "weft-gold-thread-reference-analysis-v1",
        "ticket": "gegearsyah/versieve#103",
        "spec": "docs/2026-12-13-spec-ring-reviewer-proofing-round.md measurement 1",
        "analysisDepth": ANALYSIS_DEPTH,
        "queries": qn,
        "evalUnits": len(eval_unit_records),
        "inputs": {
            "seCorpusReceiptSha256": sha256_file(CORPUS_DIR / "receipt.json"),
            "sePairsNpzSha256": sha256_file(PAIRS_NPZ),
            "seEvalqSha256": sha256_file(EVALQ_JSONL),
            "headlineReceiptSha256": sha256_file(HEADLINE_RECEIPT),
            "layoutReceiptSha256": sha256_file(LAYOUT_RECEIPT),
            "ciReceiptSha256": sha256_file(CI_RECEIPT),
        },
        "autoRowsSource": "results/weft-pivot-closure-layout-bench-ci/receipt.json benchmarks.stackExchangeSqa.perQueryAnyAnswer.pivot_witnessed_concentric_rings",
        "recomputedRecalls": recalls,
        "verification": verification,
        "confusion": confusion,
        "categories": categories,
        "perQueryIndices": per_query_indices,
        "scriptSha256": sha256_file(Path(__file__).resolve()),
    }
    receipt["verification"]["allChecksPassed"] = all(
        v for sub in verification.values() if isinstance(sub, dict) for v in sub.values()
    )
    ring.write_json(OUT_DIR / "receipt.json", receipt)

    print(json.dumps({
        "out": str(OUT_DIR / "receipt.json"),
        "queries": qn,
        "recalls": recalls,
        "confusion": confusion,
        "categories": categories,
        "verification": verification,
    }, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
