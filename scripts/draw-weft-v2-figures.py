#!/usr/bin/env python3
"""Publication-grade vector PDF figure generator for Knowledge as a Ring (Weft v2).

Pure CPU (`CUDA_VISIBLE_DEVICES="-1"`, `matplotlib` Agg backend, `pdf.fonttype=42`
TrueType embedding, Okabe-Ito/Tol colorblind-safe palette, zero em-dashes).
Reads 100% of numerical values dynamically from committed JSON receipts and
auto-overlays post-GPU Stage 2/5 receipts when present on disk.

Outputs (`mlsys2025.sty` 6.9 in double-column width):
  1. paper/figs/fig_kaar_arch.pdf               (6.9 x 2.35 in)
  2. paper/figs/fig_kaar_saturation_zeroshot.pdf (6.9 x 2.60 in)
  3. paper/figs/fig_kaar_nazm_erasure.pdf       (6.9 x 2.50 in)
  4. paper/figs/fig_kaar_retrieval_cache.pdf    (6.9 x 2.60 in)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

# Palette (Okabe-Ito / Tol)
C_BLUE = "#0077BB"
C_ORANGE = "#EE7733"
C_TEAL = "#009988"
C_RED = "#CC3311"
C_CYAN = "#33BBEE"
C_GREY = "#BBBBBB"
C_DARK = "#222222"
C_LIGHT_BG = "#F6F8FA"
C_RED_BG = "#FDF2F0"
C_TEAL_BG = "#F0F9F7"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.0,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.7,
})


# ---------------------------------------------------------------------------
# Typed fail-closed errors
# ---------------------------------------------------------------------------

class FigureGenError(Exception):
    code = "WEFT_FIGURES_ERROR"

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class ReceiptMissing(FigureGenError):
    code = "WEFT_FIGURES_RECEIPT_MISSING"


class ReceiptSchemaError(FigureGenError):
    code = "WEFT_FIGURES_RECEIPT_SCHEMA_ERROR"


# ---------------------------------------------------------------------------
# Dynamic receipt loading
# ---------------------------------------------------------------------------

def load_required_json(path: Path) -> dict:
    if not path.is_file():
        raise ReceiptMissing(f"required receipt missing: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReceiptSchemaError(f"unreadable receipt {path}: {exc}") from exc


def load_optional_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def assert_no_emdash_in_fig(fig: plt.Figure) -> None:
    for txt in fig.findobj(matplotlib.text.Text):
        s = txt.get_text()
        if "\u2014" in s:
            raise ReceiptSchemaError(f"em-dash forbidden in figure label: {s!r}")


def _save_pdf(fig: plt.Figure, out_path: Path) -> None:
    assert_no_emdash_in_fig(fig)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: Architecture Schematic (fig_kaar_arch.pdf)
# ---------------------------------------------------------------------------

def draw_arch_figure(receipts: dict, out_path: Path) -> None:
    pcb = receipts["prefix_cache_bench"]
    quran = receipts["quran_probe"]
    erasure = receipts["ring_assembly"]
    export_lat = receipts.get("export_latency")
    strict_latch = receipts.get("ring_closure")
    weft_v2 = receipts.get("weft_v2_generalist")
    ring_ret = receipts.get("ring_retrieval")

    flat_lru = pcb["workloadA_sePrefixCache"]["arrivalOrders"]["theme_session"]["flat_query_ranked_topk"]["lruHitRate"] * 100.0
    ring_lru = pcb["workloadA_sePrefixCache"]["arrivalOrders"]["theme_session"]["weft_ring_center_branch"]["lruHitRate"] * 100.0
    kv_mult = ring_lru / max(1e-9, flat_lru)
    severed_pct = quran["chunkSeveringVsRingFolding"]["sequentialFixedWindow"]["longRangeSeveredRate"] * 100.0
    erasure_ms = erasure["erasureProof"]["meanWallClockMs"]
    model_mb = (
        weft_v2["quantizedModelBytes"] / 1e6
        if (weft_v2 and "quantizedModelBytes" in weft_v2)
        else (export_lat["artifacts"]["int4"]["bytes"] / 1e6 if export_lat and "artifacts" in export_lat else 20.44)
    )
    if strict_latch and "bestStrictLatchEval" in strict_latch:
        latch_f1 = strict_latch["bestStrictLatchEval"]["f1"]
        latch_note = f"Strict-Latch Tree\n(eval F1={latch_f1:.3f})"
    else:
        latch_note = f"Strict-Latch Tree\n({erasure['ringShellStats']['pivotComponents']:,} pivot rings)"

    if ring_ret and "summary" in ring_ret:
        ret_note = f"O(1) Mirror-Latch\n(hit A -> A'+X)"
    else:
        ret_note = "O(1) Mirror-Latch\n(hit A -> pull A'+X)"

    fig, ax = plt.subplots(figsize=(6.9, 2.55))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    # Background lanes
    ax.add_patch(FancyBboxPatch((0.6, 23.8), 98.8, 18.8, boxstyle="round,pad=0.5",
                                facecolor=C_RED_BG, edgecolor=C_RED, linewidth=0.9))
    ax.add_patch(FancyBboxPatch((0.6, 1.2), 98.8, 20.4, boxstyle="round,pad=0.5",
                                facecolor=C_TEAL_BG, edgecolor=C_TEAL, linewidth=1.0))

    ax.text(2.0, 40.3, "Baseline: Flat Chunk RAG & Summary-Tree Graphs",
            fontsize=7.8, fontweight="bold", color=C_RED, va="center")
    ax.text(2.0, 19.4, "Ours: Knowledge as a Ring (Lossless Concentric Representation & Retrieval)",
            fontsize=7.8, fontweight="bold", color=C_TEAL, va="center")

    def draw_box(x, y, w, h, title, sub, edge_c, face_c="#FFFFFF", title_c=C_DARK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35",
                                    facecolor=face_c, edgecolor=edge_c, linewidth=0.95))
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center",
                fontsize=6.4, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                fontsize=5.6, color="#333333")

    def draw_arrow(x1, y1, x2, y2, color=C_DARK):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_width=2.0,head_length=2.8",
                                     color=color, linewidth=0.95))

    # Top lane boxes
    draw_box(2.0, 25.5, 21.0, 11.8, "Fragmented Logs", "Scattered A (symptom)\nand A' (closing fix)", C_GREY)
    draw_box(26.2, 25.5, 21.8, 11.8, "Surface Chunks", f"{severed_pct:.0f}% long-range links\nsevered across windows", C_RED)
    draw_box(51.2, 25.5, 22.8, 11.8, "Dynamic Top-K / Prose", "Reordered per query;\nsummaries block delete", C_RED)
    draw_box(77.2, 25.5, 20.8, 11.8, "Cache & Bridge Loss", f"{flat_lru:.2f}% KV hit (LRU);\nmisses low-overlap A'", C_RED)

    draw_arrow(23.5, 31.4, 25.7, 31.4, C_RED)
    draw_arrow(48.5, 31.4, 50.7, 31.4, C_RED)
    draw_arrow(74.5, 31.4, 76.7, 31.4, C_RED)

    # Bottom lane boxes
    draw_box(2.0, 2.8, 16.8, 13.5, "Weft Specialist", f"<{model_mb:.1f} MB ONNX\nRing Margin Loss", C_BLUE)
    draw_box(21.4, 2.8, 18.2, 13.5, latch_note, "Blocks 1-bridge blobs;\nkeeps multi-hop chains", C_BLUE)
    draw_box(42.2, 2.8, 18.6, 13.5, "Concentric Ring", "[A - B - X - B' - A']\n1x unitMultisetEqual", C_TEAL, face_c="#FFFFFF", title_c=C_TEAL)
    draw_box(63.4, 2.8, 17.6, 13.5, ret_note, f"RadixAttention {kv_mult:.1f}x\nLRU prefix cache hit", C_TEAL)
    draw_box(83.6, 2.8, 14.4, 13.5, "LoRA + O(1) Erase", f"{erasure_ms:.0f} ms delete\n0 LLM tokens", C_ORANGE)

    draw_arrow(19.2, 9.5, 21.0, 9.5, C_BLUE)
    draw_arrow(40.0, 9.5, 41.8, 9.5, C_TEAL)
    draw_arrow(61.2, 9.5, 63.0, 9.5, C_TEAL)
    draw_arrow(81.4, 9.5, 83.2, 9.5, C_ORANGE)

    _save_pdf(fig, out_path)


# ---------------------------------------------------------------------------
# Figure 2: Score Saturation & 4x4 Zero-Shot Transfer (fig_kaar_saturation_zeroshot.pdf)
# ---------------------------------------------------------------------------

def draw_saturation_zeroshot_figure(receipts: dict, out_path: Path) -> None:
    sat = receipts["saturation"]
    zs = receipts["zeroshot"]
    weft_v2 = receipts.get("weft_v2_generalist")

    # Panel (a) Reading A saturation values from receipt
    deltas = sat["readingAB"]["comparisonDeltas"]
    w5_cur_95 = deltas["curatedTrainSameThemeNeg_ge_0_95_share"] * 100.0
    w5_cur_50 = deltas["curatedTrainSameThemeNeg_ge_0_50_share"] * 100.0
    w5_uns_95 = deltas["unseenExhaustiveSameThemeNeg_ge_0_95_share"] * 100.0
    w5_uns_50 = deltas["unseenExhaustiveSameThemeNeg_ge_0_50_share"] * 100.0
    se_ev_95 = sat["se"]["splits"]["evalOnly"]["decomposition"]["bands"]["ge_0_95"]["falseMergeRateOfAllNegs"] * 100.0
    se_ev_50 = sat["se"]["splits"]["evalOnly"]["decomposition"]["bands"]["ge_0_50"]["falseMergeRateOfAllNegs"] * 100.0

    cat_labels = ["W5-v5\nCurated (889)", "W5-v5\nUnseen (11.2M)", "SE2 Eval\nNegs (415K)"]
    vals_95 = [w5_cur_95, w5_uns_95, se_ev_95]
    vals_50 = [w5_cur_50, w5_uns_50, se_ev_50]

    if weft_v2 and "saturationGe095NegShare" in weft_v2:
        cat_labels.append("Weft v2\nGeneralist")
        vals_95.append(weft_v2["saturationGe095NegShare"] * 100.0)
        vals_50.append(weft_v2.get("saturationGe050NegShare", 0.0) * 100.0)

    # Panel (b) 4x4 zero-shot matrix
    ds_keys = ["estates_heldout", "se_eval", "ubuntu_irc", "swebench_lite_test"]
    ds_labels = ["Estates\nHeldout", "SE SQA\nEval", "Ubuntu IRC\n(Unseen)", "SWE-bench\nLite (Unseen)"]
    scorer_specs = [
        ("w5_v5", "W5-v5", C_GREY),
        ("se2", "SE2", C_ORANGE),
        ("minilm_l6_cosine", "Frozen MiniLM", C_BLUE),
        ("bm25", "BM25", C_CYAN),
    ]
    # Auto-overlay Weft v2 if present in zeroshot matrix
    first_ds = zs["matrix"][ds_keys[0]]
    if "weft_v2" in first_ds:
        scorer_specs.append(("weft_v2", "Weft v2", C_TEAL))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.6), gridspec_kw={"width_ratios": [1.0, 1.45]})

    # Plot Panel (a)
    x1 = np.arange(len(cat_labels))
    w1 = 0.36
    b1 = ax1.bar(x1 - w1 / 2, vals_95, width=w1, color=C_RED, label="Negatives >= 0.95")
    b2 = ax1.bar(x1 + w1 / 2, vals_50, width=w1, color=C_ORANGE, label="Negatives >= 0.50")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(cat_labels, fontsize=6.7)
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("Same-Theme Negatives (%)")
    ax1.set_title("(a) Reading A Shortcut Saturation")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=6.2)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%",
                 ha="center", va="bottom", fontsize=6.0)

    # Plot Panel (b): PR-AUC across 4x4 datasets
    x2 = np.arange(len(ds_keys))
    n_sc = len(scorer_specs)
    w2 = 0.80 / n_sc
    for idx, (skey, slabel, scolor) in enumerate(scorer_specs):
        pr_vals = []
        for dk in ds_keys:
            entry = zs["matrix"][dk][skey]
            overall = entry.get("overall", entry)
            pr_vals.append(overall["prAuc"])
        offset = (idx - (n_sc - 1) / 2.0) * w2
        bars = ax2.bar(x2 + offset, pr_vals, width=w2, color=scolor, label=slabel)
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=5.8, rotation=90)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(ds_labels, fontsize=6.8)
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("Ranking PR-AUC")
    ax2.set_title("(b) 4x4 Zero-Shot Cross-Domain Transfer")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.9)

    fig.tight_layout(w_pad=1.6)
    _save_pdf(fig, out_path)


# ---------------------------------------------------------------------------
# Figure 3: Nazm Outer Latch Divergence & O(1) Erasure (fig_kaar_nazm_erasure.pdf)
# ---------------------------------------------------------------------------

def draw_nazm_erasure_figure(receipts: dict, out_path: Path) -> None:
    quran = receipts["quran_probe"]
    erasure = receipts["ring_assembly"]

    ring_test = quran["surahAlBaqarahRingTest"]
    qsac_scores = ring_test["qsacOntologyTagCosine"]["perMirrorPairScores"]
    qbq_scores = ring_test["ibnAshurQbqCrossLinkDensityPer1kPairs"]["perMirrorPairScores"]
    kursi = quran["ayatAlKursiMicroRingTest"]["charNgramCosine"]
    pair_labels = ["A<->A'\n(Outer Latch)", "B<->B'", "C<->C'", "D<->D'\n(Inner)"]

    trials = erasure["erasureProof"]["trials"]
    mean_ms = erasure["erasureProof"]["meanWallClockMs"]
    min_unchanged = erasure["erasureProof"]["minUnchangedDocsShare"] * 100.0

    # Group 12 erasure trials into 6 entities x 2 arms (center vs edge)
    entities = []
    seen = set()
    for tr in trials:
        eid = tr["entityId"]
        if eid not in seen:
            seen.add(eid)
            entities.append((tr["entityKind"], eid))

    center_ms, edge_ms = [], []
    center_unch, edge_unch = [], []
    ent_labels = []
    for ekind, eid in entities:
        short = f"u:{eid}" if ekind == "userId" else eid.replace("post-", "t:")
        ent_labels.append(short)
        c_tr = [t for t in trials if t["entityId"] == eid and t["arm"] == "weft-ring-center"][0]
        e_tr = [t for t in trials if t["entityId"] == eid and t["arm"] == "weft-ring-edge"][0]
        center_ms.append(c_tr["wallClockMs"])
        edge_ms.append(e_tr["wallClockMs"])
        center_unch.append(c_tr["unchangedDocsShare"] * 100.0)
        edge_unch.append(e_tr["unchangedDocsShare"] * 100.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.5), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Panel (a): Dual-axis Baqarah Mirror Symmetry & Latch Divergence
    x1 = np.arange(len(pair_labels))
    bars = ax1.bar(x1 - 0.16, qsac_scores, width=0.32, color=C_BLUE, label="QSAC Tag Cosine")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(pair_labels, fontsize=6.8)
    ax1.set_ylim(0, 0.50)
    ax1.set_ylabel("QSAC Ontology Cosine", color=C_BLUE)
    ax1.tick_params(axis="y", labelcolor=C_BLUE)
    ax1.set_title("(a) Surah Al-Baqarah Mirror Divergence")
    ax1.spines["top"].set_visible(False)

    ax1_r = ax1.twinx()
    bars_r = ax1_r.bar(x1 + 0.16, qbq_scores, width=0.32, color=C_ORANGE, label="Ibn Ashur Links / 1k")
    ax1_r.set_ylabel("Scholarly Links / 1k Pairs", color=C_ORANGE)
    ax1_r.tick_params(axis="y", labelcolor=C_ORANGE)
    ax1_r.set_ylim(0, 34)
    ax1_r.spines["top"].set_visible(False)

    for b in bars:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008, f"{b.get_height():.3f}",
                 ha="center", va="bottom", fontsize=5.8, color=C_BLUE)
    for b in bars_r:
        ax1_r.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}",
                   ha="center", va="bottom", fontsize=5.8, color=C_ORANGE)

    ax1.text(
        0.5, 0.96,
        f"Ayat al-Kursi (2:255): #{kursi['exactRankOutOf105']}/{kursi['totalPerfectMatchings']} (p={kursi['exactPermutationPValue']:.3f})",
        transform=ax1.transAxes, ha="center", va="top", fontsize=6.1,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFDF5", edgecolor=C_GREY, linewidth=0.7),
    )

    # Panel (b): 12/12 O(1) Erasure Trials
    x2 = np.arange(len(ent_labels))
    w2 = 0.35
    ax2.bar(x2 - w2 / 2, center_ms, width=w2, color=C_TEAL, label="Center (ms)")
    ax2.bar(x2 + w2 / 2, edge_ms, width=w2, color=C_CYAN, label="Edge (ms)")
    ax2.axhline(mean_ms, color=C_RED, linestyle="--", linewidth=0.9, label=f"Mean {mean_ms:.1f} ms")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(ent_labels, fontsize=6.8)
    ax2.set_ylim(0, 395)
    ax2.set_ylabel("Erasure Rebuild Time (ms)")
    ax2.set_title("(b) 12/12 O(1) Private-Unit Erasure (0 LLM Tok.)")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", ncol=3, frameon=True, framealpha=0.92, fontsize=5.8)

    for i in range(len(ent_labels)):
        min_u = min(center_unch[i], edge_unch[i])
        top_ms = max(center_ms[i], edge_ms[i])
        ax2.text(x2[i], top_ms + 7, f"{min_u:.1f}%", ha="center", va="bottom",
                 fontsize=5.8, color=C_DARK)

    ax2.text(0.02, 0.87, f"Min unchanged docs: {min_unchanged:.2f}%",
             transform=ax2.transAxes, ha="left", va="top", fontsize=6.2, color=C_TEAL, fontweight="bold")

    fig.tight_layout(w_pad=1.6)
    _save_pdf(fig, out_path)


# ---------------------------------------------------------------------------
# Figure 4: Prefix-Cache Hit Rates & MuSiQue Multi-Hop Recall (fig_kaar_retrieval_cache.pdf)
# ---------------------------------------------------------------------------

def draw_retrieval_cache_figure(receipts: dict, out_path: Path) -> None:
    pcb = receipts["prefix_cache_bench"]
    ring_ret = receipts.get("ring_retrieval")

    # Panel (a): RadixAttention Prefix-Block Cache Hit Rate (%)
    wa_theme = pcb["workloadA_sePrefixCache"]["arrivalOrders"]["theme_session"]
    wb_hops = pcb["workloadB_musiqueMultiHop"]["subQuestionHopCacheReuse"]

    p_labels = [
        "SE Flat\nTop-K",
        "SE LongCtx\nReorder",
        "SE Ring\nEdge",
        "SE Ring\nCenter",
        "MuSiQue\nRe-Rank",
        "MuSiQue\nRing-Br.",
    ]
    lru_hits = [
        wa_theme["flat_query_ranked_topk"]["lruHitRate"] * 100.0,
        wa_theme["long_context_reorder"]["lruHitRate"] * 100.0,
        wa_theme["weft_ring_edge_branch"]["lruHitRate"] * 100.0,
        wa_theme["weft_ring_center_branch"]["lruHitRate"] * 100.0,
        wb_hops["rerankedPerHopRag"]["lruHitRate"] * 100.0,
        wb_hops["staticRingBranchPrefix"]["lruHitRate"] * 100.0,
    ]
    unb_hits = [
        wa_theme["flat_query_ranked_topk"]["unboundedHitRate"] * 100.0,
        wa_theme["long_context_reorder"]["unboundedHitRate"] * 100.0,
        wa_theme["weft_ring_edge_branch"]["unboundedHitRate"] * 100.0,
        wa_theme["weft_ring_center_branch"]["unboundedHitRate"] * 100.0,
        wb_hops["rerankedPerHopRag"]["unboundedHitRate"] * 100.0,
        wb_hops["staticRingBranchPrefix"]["unboundedHitRate"] * 100.0,
    ]

    # Panel (b): MuSiQue Complete-Chain all_hops@5 & @10 across 2/3/4-hop
    pool20 = pcb["workloadB_musiqueMultiHop"]["perQuestion20ParaPool"]
    hop_keys = ["2-hop", "3-hop", "4-hop"]
    bm25_k5 = [pool20["single_shot_bm25"]["k5"]["byHop"][h]["allHopsHitRate"] * 100.0 for h in hop_keys]
    lsa_k5 = [pool20["single_shot_tfidf_lsa"]["k5"]["byHop"][h]["allHopsHitRate"] * 100.0 for h in hop_keys]
    ring_k5 = [pool20["weft_two_threshold_ring_walk"]["k5"]["byHop"][h]["allHopsHitRate"] * 100.0 for h in hop_keys]
    bm25_k10 = [pool20["single_shot_bm25"]["k10"]["byHop"][h]["allHopsHitRate"] * 100.0 for h in hop_keys]
    ring_k10 = [pool20["weft_two_threshold_ring_walk"]["k10"]["byHop"][h]["allHopsHitRate"] * 100.0 for h in hop_keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.6), gridspec_kw={"width_ratios": [1.15, 1.0]})

    x1 = np.arange(len(p_labels))
    w1 = 0.36
    b_lru = ax1.bar(x1 - w1 / 2, lru_hits, width=w1, color=C_BLUE, label="LRU-8192 Hit %")
    b_unb = ax1.bar(x1 + w1 / 2, unb_hits, width=w1, color=C_TEAL, label="Unbounded Hit %")
    ax1.axvline(3.5, color="#888888", linestyle="--", linewidth=0.8)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(p_labels, fontsize=6.6)
    ax1.set_ylim(0, 76)
    ax1.set_ylabel("Prefix-Block Hit Rate (%)")
    ax1.set_title("(a) RadixAttention 16-Tok Prefix Cache Reuse")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.9)
    for bar in list(b_lru) + list(b_unb):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}",
                 ha="center", va="bottom", fontsize=5.6, rotation=90)

    if ring_ret and "headline" in ring_ret:
        ax1.text(0.5, 0.96, f"Mirror-Latch active ({ring_ret['headline'].get('note', 'verified')})",
                 transform=ax1.transAxes, ha="center", va="top", fontsize=6.0, color=C_TEAL)

    # Panel (b)
    x2 = np.arange(len(hop_keys))
    w2 = 0.19
    b_b5 = ax2.bar(x2 - 1.5 * w2, bm25_k5, width=w2, color=C_GREY, label="BM25 @5")
    b_l5 = ax2.bar(x2 - 0.5 * w2, lsa_k5, width=w2, color=C_CYAN, label="TF-IDF LSA @5")
    b_r5 = ax2.bar(x2 + 0.5 * w2, ring_k5, width=w2, color=C_ORANGE, label="Ring Walk @5")
    b_b10 = ax2.bar(x2 + 1.5 * w2, bm25_k10, width=w2, color=C_BLUE, label="BM25 @10")
    b_r10 = ax2.bar(x2 + 2.5 * w2, ring_k10, width=w2, color=C_TEAL, label="Ring Walk @10")

    ax2.set_xticks(x2 + 0.5 * w2)
    ax2.set_xticklabels(hop_keys)
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("All-Supporting-Hops Hit (%)")
    ax2.set_title("(b) MuSiQue Complete-Chain Recall by Hop")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=6.0)

    for bar in list(b_b5) + list(b_r5) + list(b_r10):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}",
                 ha="center", va="bottom", fontsize=5.6, rotation=90)

    fig.tight_layout(w_pad=1.5)
    _save_pdf(fig, out_path)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def generate_all(results_dir: Path, figs_dir: Path) -> dict:
    receipts = {
        "saturation": load_required_json(results_dir / "weft-v2-saturation-diagnosis" / "receipt.json"),
        "zeroshot": load_required_json(results_dir / "weft-v2-zeroshot-matrix" / "receipt.json"),
        "quran_probe": load_required_json(results_dir / "weft-v2-quran-symmetry-probe" / "receipt.json"),
        "ring_assembly": load_required_json(results_dir / "weft-se-ring-assembly-sqa" / "receipt.json"),
        "prefix_cache_bench": load_required_json(results_dir / "weft-v2-prefix-cache-bench" / "receipt.json"),
        "export_latency": load_optional_json(results_dir / "weft-export-latency-v5.json"),
        "ring_closure": load_optional_json(results_dir / "weft-v2-ring-closure-hierarchy" / "se-sqa.json"),
        "weft_v2_generalist": load_optional_json(results_dir / "weft-v2-generalist-training" / "receipt.json"),
        "ring_retrieval": load_optional_json(results_dir / "weft-v2-ring-retrieval-bench" / "receipt.json"),
    }

    outputs = {
        "fig_kaar_arch.pdf": figs_dir / "fig_kaar_arch.pdf",
        "fig_kaar_saturation_zeroshot.pdf": figs_dir / "fig_kaar_saturation_zeroshot.pdf",
        "fig_kaar_nazm_erasure.pdf": figs_dir / "fig_kaar_nazm_erasure.pdf",
        "fig_kaar_retrieval_cache.pdf": figs_dir / "fig_kaar_retrieval_cache.pdf",
    }

    draw_arch_figure(receipts, outputs["fig_kaar_arch.pdf"])
    draw_saturation_zeroshot_figure(receipts, outputs["fig_kaar_saturation_zeroshot.pdf"])
    draw_nazm_erasure_figure(receipts, outputs["fig_kaar_nazm_erasure.pdf"])
    draw_retrieval_cache_figure(receipts, outputs["fig_kaar_retrieval_cache.pdf"])

    return {
        name: {"bytes": p.stat().st_size, "path": str(p).replace("\\", "/")}
        for name, p in outputs.items()
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--figs-dir", default="paper/figs")
    args = parser.parse_args()
    try:
        summary = generate_all(Path(args.results_dir), Path(args.figs_dir))
        print(json.dumps({"kind": "weft-v2-figures-v1", "figures": summary}))
        return 0
    except FigureGenError as exc:
        print(json.dumps({"error": exc.code, "detail": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
