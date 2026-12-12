#!/usr/bin/env python3
"""TDD contract tests for scripts/run-weft-pivot-closure-bench.py (Ticket #93 / Slice N2).

Strictly CPU-only (`CUDA_VISIBLE_DEVICES="-1"` before torch import, `torch.set_num_threads(3)`).
Tests observable behavior at public module seams:
  1. Zero-GPU enforcement (`torch.cuda.is_available() is False`).
  2. `pivot_witnessed_cluster`: admits orthogonal opposite-pole (OPENING A, CLOSING A')
     bridged by high-centrality witness X while enforcing cross-cluster hub clearance
     and rejecting high-overlap negated/swapped adversarial traps.
  3. `fold_ring_for_causal_view`: O(|U|) lossless projection `[A, ..., X, ..., A']` ->
     `[X, ...innerShells, A, A']` without mutating input, preserving exact multiset equality.
  4. `semantic_passage_chunk`: splits linear streams at embedding cosine valleys without
     crossing distinct source records and enforces unit/char budgets deterministically.
  5. `OkapiBM25Index`: true Okapi BM25 (`k1=1.5, b=0.75`) scoring & length normalization.
  6. `assert_no_text_leak`: fails closed on any forbidden raw corpus text key.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

torch.set_num_threads(3)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "run-weft-pivot-closure-bench.py"


def load_bench_mod():
    assert SCRIPT_PATH.is_file(), f"missing benchmark module: {SCRIPT_PATH}"
    spec = importlib.util.spec_from_file_location("weft_pivot_closure_bench", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_zero_gpu_enforced():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
    assert not torch.cuda.is_available()
    mod = load_bench_mod()
    assert mod.DEVICE.type == "cpu"


def test_pivot_witnessed_cluster_rescues_orthogonal_poles_and_blocks_traps():
    mod = load_bench_mod()

    # Unit IDs:
    #   0: OPENING symptom A
    #   1: PIVOT witness X
    #   2: CLOSING fix A' (orthogonal to A: direct score(0, 2) = 0.03)
    #   3, 4: Unrelated cluster C2 with stronger internal bond (0.91) + noisy edge (1, 3)=0.64
    #   5, 6: High-overlap negated adversarial trap pair
    #   7, 8: Directional-swap adversarial trap pair
    texts = {
        0: "How do we stop wireless card disconnects after suspend?",
        1: "Kernel dmesg logs iwlwifi firmware failure and PCIe power save timeout.",
        2: "Resolved by adding options iwlwifi power_save=0 to modprobe and rebooting.",
        3: "Policy requirement: rotate KMS master keys every 90 days.",
        4: "Resolved by automated 90-day KMS rotation cron job.",
        5: "TLS 1.3 client certificate verification is mandatory for external webhook endpoints.",
        6: "TLS 1.3 client certificate verification is not mandatory for external webhook endpoints.",
        7: "Backup database replication from Tokyo to Frankfurt completed within SLA.",
        8: "Backup database replication from Frankfurt to Tokyo completed within SLA.",
    }
    roles = {
        0: "OPENING",
        1: "PIVOT",
        2: "CLOSING",
        3: "OPENING",
        4: "CLOSING",
        5: "OPENING",
        6: "CLOSING",
        7: "OPENING",
        8: "CLOSING",
    }
    pair_scores = {
        (0, 1): 0.86,
        (1, 2): 0.88,
        (0, 2): 0.03,
        (3, 4): 0.91,
        (1, 3): 0.64,
        (5, 6): 0.94,
        (1, 5): 0.82,
        (1, 6): 0.82,
        (7, 8): 0.93,
    }
    node_ids = list(texts.keys())

    # Strict-latch vetoes orthogonal (0, 2)
    strict = mod.strict_latch_cluster(node_ids, pair_scores, tau_pivot=0.60, tau_latch=0.34)
    strict_0 = next(c for c in strict if 0 in c)
    assert 2 not in strict_0

    # Pivot-witnessed concentric closure rescues {0, 1, 2}, blocks C2 absorption and traps
    clusters = mod.pivot_witnessed_cluster(
        node_ids=node_ids,
        pair_scores=pair_scores,
        roles=roles,
        texts=texts,
        tau_pivot=0.60,
        tau_latch=0.34,
        tau_core=0.56,
    )
    cl_0 = next(c for c in clusters if 0 in c)
    assert set(cl_0) == {0, 1, 2}, f"unexpected cluster for 0: {cl_0}"

    cl_3 = next(c for c in clusters if 3 in c)
    assert set(cl_3) == {3, 4}, f"unrelated cluster absorbed or split: {cl_3}"

    cl_5 = next(c for c in clusters if 5 in c)
    assert 6 not in cl_5, "negated trap pair must never co-cluster"

    cl_7 = next(c for c in clusters if 7 in c)
    assert 8 not in cl_7, "directional-swap trap pair must never co-cluster"

    # Exact multiset conservation across partition
    assert sorted(u for cl in clusters for u in cl) == sorted(node_ids)


def test_fold_ring_for_causal_view_multiset_and_ordering():
    mod = load_bench_mod()

    ring7 = [10, 11, 12, 13, 14, 15, 16]  # [A, C, B, X, B', C', A']
    before = list(ring7)
    folded7 = mod.fold_ring_for_causal_view(ring7, pivot_id=13)
    assert folded7 == [13, 12, 14, 11, 15, 10, 16]
    assert ring7 == before, "input ring_order must not be mutated"

    assert mod.fold_ring_for_causal_view([1, 2, 3, 4, 5], pivot_id=3) == [3, 2, 4, 1, 5]
    assert mod.fold_ring_for_causal_view([1, 2, 3, 4], pivot_id=3) == [3, 2, 1, 4]
    assert mod.fold_ring_for_causal_view([1, 2, 3], pivot_id=2) == [2, 1, 3]
    assert mod.fold_ring_for_causal_view([1, 2], pivot_id=1) == [1, 2]
    assert mod.fold_ring_for_causal_view([7], pivot_id=7) == [7]
    assert mod.fold_ring_for_causal_view([], pivot_id=None) == []


def test_semantic_passage_chunk_splits_cosine_valleys_and_respects_source_boundaries():
    mod = load_bench_mod()

    vecs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.98, 0.199, 0.0],
            [0.99, 0.141, 0.0],
            [0.02, 0.9998, 0.0],
            [0.04, 0.9992, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],      # distinct source doc2, identical vector
            [0.02, 0.9998, 0.0],
        ],
        dtype=np.float32,
    )
    units = [
        {"id": i, "source": "doc1" if i < 6 else "doc2", "text": f"unit {i}"}
        for i in range(8)
    ]

    chunks = mod.semantic_passage_chunk(units, vecs, max_units_per_chunk=6)
    assert [c["unitIds"] for c in chunks] == [[0, 1, 2], [3, 4, 5], [6, 7]]
    assert [c["source"] for c in chunks] == ["doc1", "doc1", "doc2"]

    # Deterministic and obeys max_units_per_chunk
    budgeted = mod.semantic_passage_chunk(units, vecs, max_units_per_chunk=2)
    assert all(len(c["unitIds"]) <= 2 for c in budgeted)
    assert [u for c in budgeted for u in c["unitIds"]] == list(range(8))


def test_okapi_bm25_true_parameters_and_ranking():
    mod = load_bench_mod()
    docs = [
        "iwlwifi firmware error timeout on resume",
        "iwlwifi " + "filler " * 40 + "error",
        "quarterly travel voucher hotel receipt reimbursement",
    ]
    bm25 = mod.OkapiBM25Index(docs, k1=1.5, b=0.75)
    assert bm25.k1 == 1.5
    assert bm25.b == 0.75
    scores = bm25.score_query("iwlwifi firmware error")
    # Shorter exact match (doc 0) must outrank padded longer doc (doc 1) and unrelated doc (doc 2)
    assert scores[0] > scores[1] > scores[2] == 0.0
    assert bm25.topk("iwlwifi firmware error", 2) == [0, 1]


def test_assert_no_text_leak_fails_closed():
    mod = load_bench_mod()
    mod.assert_no_text_leak({"metrics": {"recallAt4": 0.42}, "sha256": "abc123"})
    with pytest.raises(mod.PivotClosureLeakError):
        mod.assert_no_text_leak({"nested": [{"text": "leaked raw corpus string"}]})
    with pytest.raises(mod.PivotClosureLeakError):
        mod.assert_no_text_leak({"query": "leaked query string"})


def test_layout_walk_seed_first_then_stored_order_with_dense_padding():
    mod = load_bench_mod()
    # Seed first, then the rest of the packed cluster in stored order, no duplicates.
    assert mod.layout_walk([3, 1, 4, 2], seed=4, k=3, fallback_ranked=[9, 8]) == [4, 3, 1]
    # Cluster shorter than k pads from the dense ranking without duplicates.
    assert mod.layout_walk([3, 1, 4, 2], seed=4, k=6, fallback_ranked=[4, 9, 8]) == [4, 3, 1, 2, 9, 8]


def test_pred_order_rings_hold_multiset_and_random_reproduces():
    mod = load_bench_mod()
    index = mod.RingKnowledgeIndex()
    index.add_ring([10, 11, 12, 13, 14], 12)
    index.add_ring([20, 21], 20)
    chron = {10: "t1", 11: "t2", 12: "t3", 13: "t0", 14: "t4", 20: "t0", 21: "t1"}
    arms = mod.parse_pred_orders(["pivot_first", "chronological", "random_s1"])

    first = mod.build_pred_order_rings(index, arms, chron)
    second = mod.build_pred_order_rings(index, arms, chron)
    assert first == second, "fixed-seed layouts must reproduce"
    for arm in arms:
        for rid, ring in enumerate(index.rings):
            assert sorted(first[arm["name"]][rid]) == sorted(ring)
    # Pivot-first is the causal fold; chronological follows the timestamp key.
    assert first["pivot_first"][0][0] == 12
    assert first["chronological"][0] == [13, 10, 11, 12, 14]
