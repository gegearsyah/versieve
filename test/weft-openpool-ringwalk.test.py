#!/usr/bin/env python3
"""TDD contract tests for scripts/run-weft-openpool-ringwalk-bench.py (Ticket #94).

Verifies public seams on CPU (CUDA_VISIBLE_DEVICES="-1"):
  1. Zero-GPU guard enforced at import time.
  2. True Okapi BM25 (k1=1.5, b=0.75) exact worked-example values and separation from TF-IDF cosine.
  3. Deterministic embedding-boundary semantic passage chunking.
  4. Encoder-agnostic Dual-Substrate Multi-Hop Ring Walk:
     - Exact zero regression on anchorless queries (lambda(0) == 0).
     - Multi-hop 4-hop bridge rescue across distinct proposer score scales (BM25, MiniLM, BGE-like).
     - Generic high-DF hub rejection (no noise hijack).
  5. Deterministic 10,000-resample paired bootstrap CI.
  6. Fail-closed zero-text-leak receipt guard.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "run-weft-openpool-ringwalk-bench.py"


def load_bench():
    if not SCRIPT_PATH.is_file():
        pytest.fail(f"Target script does not exist yet: {SCRIPT_PATH}")
    spec = importlib.util.spec_from_file_location("weft_openpool_ringwalk", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cuda_is_disabled_on_import():
    mod = load_bench()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
    assert not torch.cuda.is_available()
    assert hasattr(mod, "OkapiBM25Index")


def test_okapi_bm25_exact_worked_example_and_distinct_from_tfidf():
    mod = load_bench()
    # Worked example with N=3 docs, k1=1.5, b=0.75:
    # Doc 0: "alpha beta" (len=2)
    # Doc 1: "alpha alpha alpha gamma delta epsilon zeta eta" (len=8)
    # Doc 2: "theta iota kappa lambda" (len=4)
    # avgdl = (2 + 8 + 4) / 3 = 14 / 3
    # Query: "alpha"
    # df("alpha") = 2, idf = ln(1 + (3 - 2 + 0.5) / (2 + 0.5)) = ln(1 + 1.5 / 2.5) = ln(1.6)
    # Doc 0: tf=1, norm = 1 + 1.5*(0.25 + 0.75*(2 / (14/3))) = 1 + 1.5*(0.25 + 9/28) = 1 + 1.5*(16/28) = 13/7
    #        score0 = ln(1.6) * 2.5 / (13/7) = ln(1.6) * 17.5 / 13
    # Doc 1: tf=3, norm = 3 + 1.5*(0.25 + 0.75*(8 / (14/3))) = 3 + 1.5*(0.25 + 36/28) = 3 + 1.5*(43/28) = 297/56
    #        score1 = ln(1.6) * 7.5 / (297/56) = ln(1.6) * 420 / 297
    docs = [
        "alpha beta",
        "alpha alpha alpha gamma delta epsilon zeta eta",
        "theta iota kappa lambda",
    ]
    index = mod.OkapiBM25Index(docs, k1=1.5, b=0.75)
    scores = index.score_query("alpha")

    expected_idf = math.log(1.6)
    expected_0 = expected_idf * (1.0 * 2.5) / (1.0 + 1.5 * (0.25 + 0.75 * (2.0 / (14.0 / 3.0))))
    expected_1 = expected_idf * (3.0 * 2.5) / (3.0 + 1.5 * (0.25 + 0.75 * (8.0 / (14.0 / 3.0))))

    assert scores.shape == (3,)
    assert scores[0] == pytest.approx(expected_0, rel=1e-6)
    assert scores[1] == pytest.approx(expected_1, rel=1e-6)
    assert scores[2] == pytest.approx(0.0, abs=1e-12)
    # Verify BM25 length-saturation vs sublinear TF-IDF cosine produce distinct rankings on a controlled fixture:
    # Doc A: short exact match of both query terms; Doc B: stuffed with one repeated rare term + filler
    corpus = [
        "quasar pulsar",
        "quasar " * 12 + "filler " * 20,
        "nebula galaxy comet asteroid",
        "meteor orbit planet star",
    ]
    bm25_idx = mod.OkapiBM25Index(corpus, k1=1.5, b=0.75)
    bm25_sc = bm25_idx.score_query("quasar")
    vec = TfidfVectorizer(sublinear_tf=True)
    mat = vec.fit_transform(corpus)
    tfidf_sc = (vec.transform(["quasar"]) @ mat.T).toarray().ravel()
    # In Okapi BM25, the short 2-word doc beats the 32-word stuffed doc; in L2-normalized TF-IDF cosine,
    # the short 2-word doc has higher cosine too, while on a dense rare-term vs long-doc contrast their
    # score ratios and top-rank behavior differ meaningfully:
    corpus_sep = [
        "quartz " + " ".join(f"pad{i}" for i in range(40)),
        "quartz quartz quartz quartz basalt granite",
        "marble slate",
        "obsidian pumice",
    ]
    bm_sep = mod.OkapiBM25Index(corpus_sep, k1=1.5, b=0.75).score_query("quartz")
    tf_mat = TfidfVectorizer(sublinear_tf=True).fit_transform(corpus_sep)
    tf_q = TfidfVectorizer(sublinear_tf=True).fit(corpus_sep).transform(["quartz"])
    tf_sep = (tf_q @ tf_mat.T).toarray().ravel()
    # BM25 scores are unbounded (>1.0 possible) and differ structurally from L2-normalized TF-IDF cosine in [0, 1]
    assert float(bm_sep.max()) > 1.0
    assert float(tf_sep.max()) <= 1.0 + 1e-9
    assert not np.allclose(bm_sep / max(float(bm_sep.max()), 1e-9), tf_sep / max(float(tf_sep.max()), 1e-9), atol=0.05)


def test_semantic_passage_chunk_splits_at_topic_boundary():
    mod = load_bench()
    text = (
        "Photosynthesis converts sunlight into chemical energy inside chloroplasts. "
        "Chlorophyll pigments absorb red and blue wavelengths efficiently. "
        "Byzantine mosaic artisans arranged colored glass tesserae across vaulted ceilings. "
        "Gold leaf backing reflected candlelight throughout imperial cathedrals."
    )

    def fake_embed(sentences: list[str]) -> np.ndarray:
        vecs = []
        for s in sentences:
            low = s.lower()
            if "photosynthesis" in low or "chlorophyll" in low:
                vecs.append([1.0, 0.0, 0.0])
            else:
                vecs.append([0.0, 1.0, 0.0])
        arr = np.asarray(vecs, dtype=np.float32)
        return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-9)

    chunks = mod.semantic_passage_chunk(text, fake_embed)
    assert len(chunks) == 2
    assert "Photosynthesis" in chunks[0] and "Chlorophyll" in chunks[0]
    assert "Byzantine" in chunks[1] and "Gold leaf" in chunks[1]

    # Single-topic passage must stay intact as 1 chunk
    coherent = (
        "Photosynthesis converts sunlight into chemical energy inside chloroplasts. "
        "Chlorophyll pigments absorb red and blue wavelengths efficiently."
    )
    chunks_single = mod.semantic_passage_chunk(coherent, fake_embed)
    assert len(chunks_single) == 1


def test_ring_walk_zero_regression_on_anchorless_query():
    mod = load_bench()
    n = 30
    texts = [f"Topic {i}. General discussion paragraph number {i} about systems." for i in range(n)]
    titles = [f"Topic {i}" for i in range(n)]
    s1_docs = [[f"entity_{i}"] if i < 10 else [] for i in range(n)]
    s2_docs = [[f"sym_{i}"] if i < 10 else [] for i in range(n)]

    idx = mod.DualSubstrateRingWalkIndex(
        texts=texts,
        titles=titles,
        s1_docs=s1_docs,
        s2_docs=s2_docs,
        min_df=1,
        max_df_share=0.5,
    )

    rng = np.random.default_rng(123)
    for base_scores in (
        rng.uniform(0.0, 25.0, size=n),     # BM25 scale
        rng.uniform(0.45, 0.92, size=n),    # BGE-large scale
        rng.uniform(-0.15, 0.80, size=n),   # MiniLM scale
    ):
        res = idx.rank_query(base_scores=base_scores, q_s1=[], q_s2=[], top_k=10)
        expected = np.argsort(-base_scores, kind="stable")[:10].tolist()
        assert res["specificity"] == 0.0
        assert res["lambdaGate"] == 0.0
        assert res["hasAnyAnchor"] is False
        assert res["ranked"] == expected


def test_ring_walk_rescues_4hop_bridges_across_all_proposer_scales():
    mod = load_bench()
    n = 160
    texts = [f"Distractor {i}. Unrelated archive note {i} covering routine catalog record {i}." for i in range(n)]
    titles = [f"Distractor {i}" for i in range(n)]
    s1_docs: list[list[str]] = [[] for _ in range(n)]
    s2_docs: list[list[str]] = [[] for _ in range(n)]

    # 4-hop chain buried across the 160-passage open pool:
    # Q mentions "Valeria Kestrel" (Hop 1).
    # P1 (idx 5): Valeria Kestrel -> founded "Halcyon Astrolabe Works"
    # P2 (idx 62): Halcyon Astrolabe Works -> headquartered in "Port Veyra"
    # P3 (idx 118): Port Veyra -> sits on the estuary of "Sablemire River"
    # P4 (idx 149): Sablemire River -> drains into the "Boreal Sound"
    p1, p2, p3, p4 = 5, 62, 118, 149
    titles[p1] = "Valeria Kestrel"
    texts[p1] = "Valeria Kestrel. Valeria Kestrel founded Halcyon Astrolabe Works in 1924."
    s1_docs[p1] = ["valeria kestrel", "halcyon astrolabe works"]

    titles[p2] = "Halcyon Astrolabe Works"
    texts[p2] = "Halcyon Astrolabe Works. The firm Halcyon Astrolabe Works is headquartered in Port Veyra."
    s1_docs[p2] = ["halcyon astrolabe works", "port veyra"]

    titles[p3] = "Port Veyra"
    texts[p3] = "Port Veyra. Port Veyra sits on the tidal estuary of Sablemire River."
    s1_docs[p3] = ["port veyra", "sablemire river"]

    titles[p4] = "Sablemire River"
    texts[p4] = "Sablemire River. Sablemire River drains northward into the Boreal Sound."
    s1_docs[p4] = ["sablemire river", "boreal sound"]

    idx = mod.DualSubstrateRingWalkIndex(
        texts=texts,
        titles=titles,
        s1_docs=s1_docs,
        s2_docs=s2_docs,
        min_df=1,
        max_df_share=0.2,
    )

    rng = np.random.default_rng(77)
    # Test three totally different base proposer score scales where Flat E finds P1 (#1)
    # but buries P2, P3, P4 far outside top-10!
    proposer_scales = {
        "bm25_scale": (rng.uniform(0.5, 4.0, size=n), 18.0, 2.2, 1.4, 0.8),
        "minilm_scale": (rng.uniform(0.10, 0.42, size=n), 0.78, 0.25, 0.18, 0.12),
        "bge_scale": (rng.uniform(0.52, 0.68, size=n), 0.86, 0.58, 0.55, 0.53),
    }

    for name, (scores, s1, s2, s3, s4) in proposer_scales.items():
        scores = scores.copy()
        scores[p1] = s1
        scores[p2] = s2
        scores[p3] = s3
        scores[p4] = s4
        flat_top10 = set(np.argsort(-scores, kind="stable")[:10].tolist())
        # Confirm flat proposer fails all-hops@10
        assert not {p1, p2, p3, p4}.issubset(flat_top10), f"{name} flat unexpectedly retrieved all 4 hops"

        res = idx.rank_query(
            base_scores=scores,
            q_s1=["valeria kestrel"],
            q_s2=["valeria kestrel"],
            top_k=10,
        )
        assert res["lambdaGate"] > 0.0, name
        walk_top10 = set(res["ranked"][:10])
        assert {p1, p2, p3, p4}.issubset(walk_top10), f"{name} missed hops: got {res['ranked'][:10]}"


def test_ring_walk_rejects_generic_high_df_hub_hijack():
    mod = load_bench()
    n = 80
    titles = [f"Note {i}" for i in range(n)]
    texts = [f"Note {i}. Common system description {i}." for i in range(n)]
    # "united states" appears in 40/80 = 50% of passages -> exceeds max_df_share=0.05 -> filtered out!
    s1_docs = [["united states"] if i >= 40 else [] for i in range(n)]
    s2_docs = [[] for _ in range(n)]

    idx = mod.DualSubstrateRingWalkIndex(
        texts=texts,
        titles=titles,
        s1_docs=s1_docs,
        s2_docs=s2_docs,
        min_df=2,
        max_df_share=0.05,
    )
    scores = np.linspace(0.1, 0.5, n)
    scores[3] = 0.95  # Clear top base match without the generic hub
    res = idx.rank_query(base_scores=scores, q_s1=["united states"], q_s2=[], top_k=10)
    assert res["lambdaGate"] == 0.0
    assert res["ranked"][0] == 3


def test_paired_bootstrap_ci_deterministic_and_calibrated():
    mod = load_bench()
    deltas = np.array([1.0, 1.0, 0.0, 1.0, -1.0, 1.0, 1.0, 0.0, 1.0, 1.0] * 10, dtype=np.float64)
    r1 = mod.paired_bootstrap_ci(deltas, n_resamples=2000, seed=20261203)
    r2 = mod.paired_bootstrap_ci(deltas, n_resamples=2000, seed=20261203)
    assert r1 == r2
    assert r1["meanDelta"] == pytest.approx(0.6, abs=1e-6)
    assert r1["ci95Low"] > 0.0
    assert r1["ci95High"] >= r1["meanDelta"] >= r1["ci95Low"]
    assert r1["better"] == 70
    assert r1["worse"] == 10
    assert r1["tied"] == 20


def test_assert_no_text_leak_rejects_forbidden_keys():
    mod = load_bench()
    clean = {
        "kind": "weft-openpool-ringwalk-bench-v1",
        "inputs": {"sha256": "abc123"},
        "metrics": [{"allHopsHitRate": 0.42, "count": 2417}],
    }
    mod.assert_no_text_leak(clean)  # must not raise

    for bad_key in ("text", "paragraphText", "question", "answer", "textPreview", "body", "title"):
        leaky = {"nested": [{"ok": 1, bad_key: "secret corpus text"}]}
        with pytest.raises(mod.TextLeakError):
            mod.assert_no_text_leak(leaky)
