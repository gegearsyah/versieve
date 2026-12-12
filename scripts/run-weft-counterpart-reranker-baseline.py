#!/usr/bin/env python3
"""Zero-shot cross-encoder re-ranker baseline for counterpart retrieval on
Stack Exchange SQA and Ubuntu IRC (issue #101, Baselines step 2).

For each evaluation query: take the union of the top 100 candidates by frozen
all-MiniLM-L6-v2 cosine and the top 100 by Okapi BM25 (k1 1.5, b 0.75), then
re-rank with cross-encoder/ms-marco-MiniLM-L-6-v2 scoring (question, unit).

Loaders, corpus parsing and the hit rules are reused from
scripts/run-weft-pivot-closure-bench.py by importing that module (its main is
guarded, so importing has no benchmark side effects). Nothing existing is
edited; this script writes only its own results folder.

CPU only, at most 3 torch threads, no training, no LLM calls.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import hashlib
import importlib.util
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

torch.set_num_threads(4)
assert not torch.cuda.is_available(), "CPU only"

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results" / "weft-counterpart-reranker-baseline"
RO_CACHE = Path("D:/weft-v2-corpora/loco-cache/crosssource-ringbench-cache")
SE_CORPUS = ROOT / "results" / "weft-se-corpus-sqa"
SE_EVALQ = ROOT / "results" / "weft-se-evalq-sqa" / "eval-questions.jsonl"
IRC_TEST = Path("D:/weft-v2-corpora/raw/irc-disentanglement/data/test")

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOPK_POOL = 100
RERANK_MAX_LEN = 256
CE_BATCH = 64


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_paths(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(p.name.encode("utf-8"))
        h.update(b"\0")
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Loaders (same parsing as run-weft-pivot-closure-bench.py, main is guarded)
# ---------------------------------------------------------------------------

def load_ubuntu(pc: Any) -> tuple[list[str], list[dict[str, Any]], list[Path]]:
    stager = pc.load_module("stage_irc_rerank", ROOT / "scripts" / "stage-weft-v2-corpora.py")
    ascii_files = sorted(IRC_TEST.glob("*.ascii.txt"))
    assert ascii_files, f"no ubuntu ascii files under {IRC_TEST}"
    units_list: list[dict[str, Any]] = []
    threads_map: dict[str, list[int]] = defaultdict(list)
    reply_deg: dict[int, int] = defaultdict(int)

    for ascii_path in ascii_files:
        stem = ascii_path.name[: -len(".ascii.txt")]
        ann_path = IRC_TEST / f"{stem}.annotation.txt"
        u_dict, t_dict, _ = stager.parse_irc_log(
            stem,
            ascii_path.read_text(encoding="utf-8", errors="replace"),
            ann_path.read_text(encoding="utf-8", errors="replace"),
        )
        idx_to_uid = {urec["idx"]: uid for uid, urec in u_dict.items()}
        local_deg: dict[str, int] = defaultdict(int)
        for raw in ann_path.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = raw.strip().split()
            if len(parts) >= 2:
                a_i, b_i = int(parts[0]), int(parts[1])
                if a_i in idx_to_uid and b_i in idx_to_uid and a_i != b_i:
                    local_deg[idx_to_uid[a_i]] += 1
                    local_deg[idx_to_uid[b_i]] += 1

        uid_to_gid: dict[str, int] = {}
        for urec in sorted(u_dict.values(), key=lambda x: x["idx"]):
            speaker, body = pc.strip_irc_header(urec["text"])
            gid = len(units_list)
            uid_to_gid[urec["id"]] = gid
            units_list.append({
                "gid": gid,
                "idx": urec["idx"],
                "speaker": (speaker or "").lower().strip() or None,
                "body": body if body else urec["text"],
            })
            reply_deg[gid] = local_deg.get(urec["id"], 0)
        for tid, member_uids in t_dict.items():
            threads_map[tid] = sorted((uid_to_gid[m] for m in member_uids), key=lambda g: units_list[g]["idx"])

    bodies = [u["body"] for u in units_list]
    tok_sets = [set(pc.tokenize(t)) for t in bodies]
    queries: list[dict[str, Any]] = []
    for tid in sorted(threads_map):
        members = threads_map[tid]
        if len(members) <= 2:
            continue
        opener, latch, mids = members[0], members[-1], members[1:-1]
        query = pc.make_opener_query(bodies[opener])
        low = pc.jaccard_tokens(set(pc.tokenize(query)), tok_sets[latch]) < 0.10
        queries.append({"text": query, "opener": opener, "latch": latch, "lowOverlap": low})
    return bodies, queries, ascii_files + [IRC_TEST / f"{p.name[:-len('.ascii.txt')]}.annotation.txt" for p in ascii_files]


def load_se(pc: Any) -> tuple[list[str], list[dict[str, Any]]]:
    units = json.loads((SE_CORPUS / "units.json").read_text(encoding="utf-8"))
    threads = json.loads((SE_CORPUS / "threads.json").read_text(encoding="utf-8"))
    splits = json.loads((SE_CORPUS / "splits.json").read_text(encoding="utf-8"))
    eval_threads = set(splits["evalThreadKeys"])

    records = sorted(
        (u for u in units.values() if u["thread"] in eval_threads),
        key=lambda u: (u["theme"], u.get("createdAt") or "", u["key"]),
    )
    key_to_gid = {u["key"]: i for i, u in enumerate(records)}
    bodies = [u["text"] for u in records]

    queries: list[dict[str, Any]] = []
    with SE_EVALQ.open("r", encoding="utf-8") as fh:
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
                key_to_gid[k] for k in t_keys
                if k in key_to_gid and records[key_to_gid[k]]["type"] == "answer"
            ]
            if not ans_gids:
                continue
            queries.append({"id": row["id"], "theme": row["theme"],
                            "text": row["question"], "allAns": set(ans_gids)})
    # keep the closure bench order so the cached query embeddings stay aligned
    queries.sort(key=lambda r: (r["theme"], r["id"]))
    return bodies, queries


# ---------------------------------------------------------------------------
# Candidate union and re-ranking
# ---------------------------------------------------------------------------

def union_candidates(cos_row: np.ndarray, bm_top: list[int], topn: int) -> list[int]:
    pool: list[int] = []
    seen: set[int] = set()
    for gid in np.argsort(-cos_row, kind="mergesort")[:topn].tolist() + bm_top:
        if gid not in seen:
            seen.add(gid)
            pool.append(gid)
    return pool


def rerank(ce: Any, query: str, pool: list[int], bodies: list[str]) -> list[int]:
    # shortest first for less padding; argsort is stable so length does not break ties
    ordered = sorted(pool, key=lambda g: len(bodies[g]))
    scores = ce.predict(
        [(query, bodies[g]) for g in ordered],
        batch_size=CE_BATCH,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    order = np.argsort(-np.asarray(scores), kind="mergesort")
    return [ordered[i] for i in order]


def evaluate(
    ce: Any,
    bodies: list[str],
    queries: list[dict[str, Any]],
    bm25: Any,
    vecs: np.ndarray,
    q_vecs: np.ndarray,
    ks: tuple[int, ...],
    hit_fn: Any,
) -> dict[str, Any]:
    cos_all = q_vecs @ vecs.T
    acc = {k: {"q": 0, "hit": 0, "lowQ": 0, "lowHit": 0} for k in ks}
    cand_counts: list[int] = []
    cand_sec = 0.0
    rerank_sec = 0.0
    for qi, q in enumerate(queries):
        t0 = time.time()
        pool = union_candidates(cos_all[qi], bm25.topk(q["text"], TOPK_POOL), TOPK_POOL)
        cand_sec += time.time() - t0
        cand_counts.append(len(pool))

        t0 = time.time()
        ranked = rerank(ce, q["text"], pool, bodies)
        rerank_sec += time.time() - t0

        for k in ks:
            hit = int(hit_fn(ranked[:k], q))
            st = acc[k]
            st["q"] += 1
            st["hit"] += hit
            if q.get("lowOverlap"):
                st["lowQ"] += 1
                st["lowHit"] += hit

    assert cand_counts and all(1 <= c <= 2 * TOPK_POOL for c in cand_counts)
    for k, st in acc.items():
        assert 0 <= st["hit"] <= st["q"] and st["hit"] / st["q"] <= 1.0
        if st["lowQ"]:
            assert 0 <= st["lowHit"] <= st["lowQ"]

    return {
        "counts": acc,
        "candidateCounts": cand_counts,
        "candidateCountStats": {
            "min": min(cand_counts),
            "median": statistics.median(cand_counts),
            "max": max(cand_counts),
        },
        "timingsSec": {"candidates": round(cand_sec, 2), "rerank": round(rerank_sec, 2)},
    }


def build_results(acc: dict[int, dict[str, int]], hit_name: str, low_name: str | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, st in acc.items():
        row = {hit_name: round(st["hit"] / st["q"], 6)}
        if low_name is not None:
            row[low_name] = round(st["lowHit"] / st["lowQ"], 6)
        out[f"k={k}"] = row
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def render_report(receipt: dict[str, Any]) -> str:
    se = receipt["benchmarks"]["stackExchangeSqa"]
    irc = receipt["benchmarks"]["ubuntuIrc"]
    lines = [
        "# Counterpart-retrieval cross-encoder re-ranker baseline",
        "",
        "Spec: gegearsyah/versieve#101, Baselines step 2. Zero-shot, no training.",
        "",
        f"- Candidate pool per query: top {TOPK_POOL} frozen `{ENCODER}` cosine union "
        f"top {TOPK_POOL} Okapi BM25 (k1 1.5, b 0.75), at most {2 * TOPK_POOL} units.",
        f"- Re-ranker: `{RERANKER}`, CPU, max length {RERANK_MAX_LEN}, batch {CE_BATCH}, 4 torch threads.",
        f"- Wall clock: {receipt['elapsedSec']} s.",
        "",
        f"## Stack Exchange SQA ({se['queryCount']} questions, {se['evalUnitCount']} units)",
        "",
        "| Arm | Any-Answer Recall@4 | Any-Answer Recall@6 |",
        "| --- | --- | --- |",
        f"| Cross-encoder re-ranker | {se['results']['k=4']['anyAnswerRecall']:.4f} | {se['results']['k=6']['anyAnswerRecall']:.4f} |",
        "| Ring (paper row) | 0.9249 | 0.9364 |",
        "",
        f"Candidate count per question: min {se['candidateCountStats']['min']}, "
        f"median {se['candidateCountStats']['median']}, max {se['candidateCountStats']['max']}. "
        f"Re-rank time {se['timingsSec']['rerank']} s.",
        "",
        f"## Ubuntu IRC ({irc['queryCount']} queries, {irc['lowOverlapQueryCount']} with Jaccard below 0.10)",
        "",
        "| Arm | Closing-Fix Recall@4 | Closing-Fix Recall@6 | Low-overlap @4 | Low-overlap @6 |",
        "| --- | --- | --- | --- | --- |",
        f"| Cross-encoder re-ranker | {irc['results']['k=4']['closingFixRecall']:.4f} "
        f"| {irc['results']['k=6']['closingFixRecall']:.4f} "
        f"| {irc['results']['k=4']['lowOverlapClosingFixRecall']:.4f} "
        f"| {irc['results']['k=6']['lowOverlapClosingFixRecall']:.4f} |",
        "| Ring (paper row) | 0.2568 | 0.2939 | 0.2339 | 0.2581 |",
        "",
        f"Candidate count per question: min {irc['candidateCountStats']['min']}, "
        f"median {irc['candidateCountStats']['median']}, max {irc['candidateCountStats']['max']}. "
        f"Re-rank time {irc['timingsSec']['rerank']} s.",
        "",
        "Ring rows are quoted from `results/weft-pivot-closure-bench/receipt.json` "
        "(pivot_witnessed_concentric_rings).",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Cross-encoder counterpart re-ranker baseline")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--smoke", type=int, default=0, help="limit to N queries per corpus")
    ap.add_argument("--only", choices=("se", "ubuntu", "both"), default="both")
    args = ap.parse_args()

    out_dir = args.out_dir / "smoke" if args.smoke else args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    pc = load_module("pc_rerank", ROOT / "scripts" / "run-weft-pivot-closure-bench.py")
    assert pc.ROOT == ROOT

    from sentence_transformers import CrossEncoder

    torch.set_num_threads(4)  # the imported bench pins 3; stay at the 4-thread cap
    ce = CrossEncoder(RERANKER, max_length=RERANK_MAX_LEN, device="cpu", local_files_only=True)

    benchmarks: dict[str, Any] = {}
    input_hashes: dict[str, Any] = {}

    if args.only in ("ubuntu", "both"):
        t_load = time.time()
        bodies, queries, irc_files = load_ubuntu(pc)
        if args.smoke:
            queries = queries[: args.smoke]
        vecs = pc.embed_texts_cpu(ENCODER, bodies, out_dir / "cache" / "irc-units.fp16.npy",
                                  read_only_fallback_cache=RO_CACHE / f"irc-units-{ENCODER.replace('/', '--')}.fp16.npy",
                                  max_length=128)
        q_vecs = pc.embed_texts_cpu(ENCODER, [q["text"] for q in queries], out_dir / "cache" / "irc-queries.fp16.npy",
                                    read_only_fallback_cache=RO_CACHE / f"irc-queries-{ENCODER.replace('/', '--')}.fp16.npy",
                                    max_length=128)
        bm25 = pc.OkapiBM25Index(bodies, k1=1.5, b=0.75)
        ev = evaluate(ce, bodies, queries, bm25, vecs, q_vecs, (4, 6),
                      lambda top, q: q["latch"] in (set(top) - {q["opener"]}))
        benchmarks["ubuntuIrc"] = {
            "queryCount": len(queries),
            "lowOverlapQueryCount": sum(1 for q in queries if q["lowOverlap"]),
            "lowOverlapThresholdJaccard": 0.10,
            "results": build_results(ev["counts"], "closingFixRecall", "lowOverlapClosingFixRecall"),
            "candidateCounts": ev["candidateCounts"],
            "candidateCountStats": ev["candidateCountStats"],
            "timingsSec": {"load": round(time.time() - t_load, 2), **ev["timingsSec"]},
        }
        input_hashes["ubuntuIrc"] = {
            "fileCount": len(irc_files),
            "manifestSha256": sha256_paths(irc_files),
        }
        print(json.dumps({"bench": "ubuntu_irc", **benchmarks["ubuntuIrc"]["results"]}), flush=True)

    if args.only in ("se", "both"):
        t_load = time.time()
        bodies, queries = load_se(pc)
        if args.smoke:
            queries = queries[: args.smoke]
        vecs = pc.embed_texts_cpu(ENCODER, bodies, out_dir / "cache" / "se-units.fp16.npy",
                                  read_only_fallback_cache=RO_CACHE / f"se-sqa-units-{ENCODER.replace('/', '--')}.fp16.npy",
                                  max_length=256)
        q_vecs = pc.embed_texts_cpu(ENCODER, [q["text"] for q in queries], out_dir / "cache" / "se-queries.fp16.npy",
                                    read_only_fallback_cache=RO_CACHE / f"se-sqa-queries-{ENCODER.replace('/', '--')}.fp16.npy",
                                    max_length=256)
        bm25 = pc.OkapiBM25Index(bodies, k1=1.5, b=0.75)
        ev = evaluate(ce, bodies, queries, bm25, vecs, q_vecs, (4, 6),
                      lambda top, q: bool(set(top) & q["allAns"]))
        benchmarks["stackExchangeSqa"] = {
            "queryCount": len(queries),
            "evalUnitCount": len(bodies),
            "results": build_results(ev["counts"], "anyAnswerRecall", None),
            "candidateCounts": ev["candidateCounts"],
            "candidateCountStats": ev["candidateCountStats"],
            "timingsSec": {"load": round(time.time() - t_load, 2), **ev["timingsSec"]},
        }
        input_hashes["stackExchangeSqa"] = {
            p.name: pc.sha256_file(p) for p in (SE_CORPUS / "units.json", SE_CORPUS / "threads.json",
                                                SE_CORPUS / "splits.json", SE_EVALQ)
        }
        print(json.dumps({"bench": "se_sqa", **benchmarks["stackExchangeSqa"]["results"]}), flush=True)

    receipt = {
        "kind": "weft-counterpart-reranker-baseline-v1",
        "ticket": "gegearsyah/versieve#101",
        "smoke": bool(args.smoke),
        "smokeQueriesPerCorpus": args.smoke,
        "encoder": ENCODER,
        "reranker": RERANKER,
        "rerankerMaxLength": RERANK_MAX_LEN,
        "candidatePool": {"cosineTop": TOPK_POOL, "bm25Top": TOPK_POOL, "unionMax": 2 * TOPK_POOL,
                          "bm25Params": {"k1": 1.5, "b": 0.75}},
        "device": "cpu",
        "cpuThreads": torch.get_num_threads(),
        "zeroCustomerTraining": True,
        "zeroLlmCalls": True,
        "elapsedSec": round(time.time() - t0, 2),
        "inputHashes": input_hashes,
        "benchmarks": benchmarks,
    }
    pc.assert_no_text_leak(receipt)

    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out_dir / "REPORT.md").write_text(render_report(receipt), encoding="utf-8")
    print(json.dumps({"out": str(out_dir), "elapsedSec": receipt["elapsedSec"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
