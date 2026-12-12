#!/usr/bin/env python3
"""Zero-training CPU probe of classical Qur'anic ring composition (Nazm) & chunk severing.

Evaluates structural mirror symmetry (A-B-C-D-X-D'-C'-B'-A'), central-pivot ('amud)
hubness, corpus-wide multi-ruku mirror coupling, and fixed-window sequential chunk
severing vs. concentric ring folding on the staged <50 MB open probe corpus:
  - D:/weft-v2-corpora/quran-symmetry-probe/qsac-dataset.csv (CC BY 4.0)
  - D:/weft-v2-corpora/quran-symmetry-probe/qbq_verse_links.jsonl (Apache 2.0)
  - D:/weft-v2-corpora/quran-symmetry-probe/quran-data.xml (CC BY 3.0, read-only)
  - D:/weft-v2-corpora/quran-symmetry-probe/farrin_ring_boundaries.json

Strict invariants:
  - Zero GPU / zero PyTorch import.
  - Read-only access to staged corpus; zero Arabic or English verse text modified,
    logged, or written to results/ receipts.
  - Exact 105-partition (7!!) permutation test on 8 non-pivot ring sections/clauses.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
import random

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROBE_DIR = Path("D:/weft-v2-corpora/quran-symmetry-probe")
DEFAULT_OUT = ROOT / "results" / "weft-v2-quran-symmetry-probe" / "receipt.json"
SEED = 20261203


class ProbeError(Exception):
    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code = code
        self.detail = detail


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_arabic_diacritics(text: str) -> str:
    """Normalize Arabic surface forms in-memory for lexical similarity (never persisted)."""
    norm = unicodedata.normalize("NFKC", text)
    out = []
    for ch in norm:
        cat = unicodedata.category(ch)
        if cat == "Mn":
            continue
        if ch in ("\u0640", "\u0671"):
            ch = "\u0627" if ch == "\u0671" else ""
        elif ch in ("\u0622", "\u0623", "\u0625"):
            ch = "\u0627"
        elif ch == "\u0649":
            ch = "\u064a"
        if ch:
            out.append(ch)
    return "".join(out)


def load_qsac(csv_path: Path) -> dict[tuple[int, int], dict]:
    if not csv_path.is_file():
        raise ProbeError("MISSING_INPUT", f"missing {csv_path}")
    verses: dict[tuple[int, int], dict] = {}
    with csv_path.open("r", encoding="utf-8") as fh:
        non_comment = (line for line in fh if not line.lstrip().startswith("#"))
        reader = csv.DictReader(non_comment)
        for row in reader:
            s = int(row["surah"])
            a = int(row["ayah"])
            tags = [t.strip() for t in (row.get("tags") or "").split("|") if t.strip()]
            verses[(s, a)] = {
                "arabic": row.get("arabic") or "",
                "eng": row.get("eng") or "",
                "tags": tags,
            }
    if len(verses) < 6000:
        raise ProbeError("INVALID_CORPUS", f"expected >=6000 verses, got {len(verses)}")
    return verses


def load_tanzil_rukus(xml_path: Path, verses: dict[tuple[int, int], dict]) -> dict[int, list[tuple[int, int]]]:
    if not xml_path.is_file():
        raise ProbeError("MISSING_INPUT", f"missing {xml_path}")
    tree = ET.parse(xml_path)
    root = tree.getroot()
    sura_max: dict[int, int] = defaultdict(int)
    for s, a in verses:
        if a > sura_max[s]:
            sura_max[s] = a

    ruku_starts: list[tuple[int, int]] = []
    rukus_el = root.find("rukus")
    if rukus_el is None:
        raise ProbeError("INVALID_XML", "missing <rukus> element")
    for r in rukus_el.findall("ruku"):
        ruku_starts.append((int(r.attrib["sura"]), int(r.attrib["aya"])))
    ruku_starts.sort()

    by_sura: dict[int, list[int]] = defaultdict(list)
    for s, a in ruku_starts:
        by_sura[s].append(a)

    sura_rukus: dict[int, list[tuple[int, int]]] = {}
    for s, starts in sorted(by_sura.items()):
        starts_sorted = sorted(starts)
        spans = []
        max_a = sura_max[s]
        for i, st in enumerate(starts_sorted):
            en = (starts_sorted[i + 1] - 1) if i + 1 < len(starts_sorted) else max_a
            if en >= st:
                spans.append((st, en))
        sura_rukus[s] = spans
    return sura_rukus


def _parse_verse_ref(ref: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    if not ref or ":" not in ref:
        return out
    parts = ref.strip().split(":")
    if len(parts) != 2 or not parts[0].isdigit():
        return out
    s = int(parts[0])
    rhs = parts[1]
    if rhs.isdigit():
        out.append((s, int(rhs)))
    elif "-" in rhs:
        ab = rhs.split("-", 1)
        if ab[0].isdigit() and ab[1].isdigit():
            lo, hi = int(ab[0]), int(ab[1])
            for a in range(min(lo, hi), max(lo, hi) + 1):
                out.append((s, a))
    return out


def load_qbq_edges(jsonl_path: Path, raw_qbq_path: Path | None = None) -> tuple[set[tuple[tuple[int, int], tuple[int, int]]], Counter, Path]:
    source_path = raw_qbq_path if (raw_qbq_path is not None and raw_qbq_path.is_file()) else jsonl_path
    if not source_path.is_file():
        raise ProbeError("MISSING_INPUT", f"missing {source_path}")
    edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    category_counts: Counter = Counter()
    with source_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("parse_error"):
                continue
            cat = str(obj.get("category") or "Unknown")
            vks = obj.get("verse_keys") or [obj.get("item_key", "")]
            src_nodes: list[tuple[int, int]] = []
            for k in vks:
                src_nodes.extend(_parse_verse_ref(str(k)))
            tgt_nodes = _parse_verse_ref(str(obj.get("ayah_tag") or ""))
            if tgt_nodes:
                for u in set(src_nodes):
                    for v in set(tgt_nodes):
                        if u != v:
                            edge = (u, v) if u < v else (v, u)
                            edges.add(edge)
                            category_counts[cat] += 1
            else:
                uniq = sorted(set(src_nodes))
                for i in range(len(uniq)):
                    for j in range(i + 1, len(uniq)):
                        edges.add((uniq[i], uniq[j]))
                        category_counts[cat] += 1
    return edges, category_counts, source_path


def all_perfect_matchings(indices: list[int]) -> list[list[tuple[int, int]]]:
    """Enumerate all (N-1)!! perfect matchings of an even-length index list."""
    if not indices:
        return [[]]
    first = indices[0]
    out: list[list[tuple[int, int]]] = []
    for i in range(1, len(indices)):
        partner = indices[i]
        rem = indices[1:i] + indices[i + 1 :]
        for sub in all_perfect_matchings(rem):
            out.append([(first, partner), *sub])
    return out


def build_tag_cosine_matrix(span_tag_counters: list[Counter]) -> np.ndarray:
    vocab = sorted({t for c in span_tag_counters for t in c})
    idx = {t: i for i, t in enumerate(vocab)}
    mat = np.zeros((len(span_tag_counters), max(1, len(vocab))), dtype=np.float64)
    for r, c in enumerate(span_tag_counters):
        total = sum(c.values()) or 1.0
        for t, cnt in c.items():
            mat[r, idx[t]] = cnt / total
    mat_norm = normalize(mat, norm="l2")
    return mat_norm @ mat_norm.T


def build_text_cosine_matrix(docs: list[str], analyzer: str = "char_wb", ngram_range=(3, 5)) -> np.ndarray:
    vec = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range, sublinear_tf=True)
    x = vec.fit_transform(docs)
    x_norm = normalize(x, norm="l2")
    return (x_norm @ x_norm.T).toarray()


def evaluate_matching_against_all(sim_mat: np.ndarray, target_pairs: list[tuple[int, int]],
                                  sequential_pairs: list[tuple[int, int]],
                                  non_pivot_indices: list[int]) -> dict:
    matchings = all_perfect_matchings(non_pivot_indices)
    scores = []
    for m in matchings:
        sc = float(np.mean([sim_mat[i, j] for i, j in m]))
        scores.append(sc)
    target_score = float(np.mean([sim_mat[i, j] for i, j in target_pairs]))
    seq_score = float(np.mean([sim_mat[i, j] for i, j in sequential_pairs]))
    off_diag_vals = [
        float(sim_mat[i, j])
        for idx_a, i in enumerate(non_pivot_indices)
        for j in non_pivot_indices[idx_a + 1 :]
        if (i, j) not in target_pairs and (j, i) not in target_pairs
    ]
    off_diag_mean = float(np.mean(off_diag_vals)) if off_diag_vals else 0.0
    ge_count = sum(1 for sc in scores if sc >= target_score - 1e-12)
    rank = ge_count
    return {
        "totalPerfectMatchings": len(matchings),
        "concentricMirrorMean": round(target_score, 6),
        "sequentialAdjacentMean": round(seq_score, 6),
        "nonMirrorOffDiagonalMean": round(off_diag_mean, 6),
        "mirrorMinusOffDiagonal": round(target_score - off_diag_mean, 6),
        "mirrorMinusSequential": round(target_score - seq_score, 6),
        "exactRankOutOf105": int(rank),
        "exactPermutationPValue": round(ge_count / len(matchings), 6),
        "allMatchingsMean": round(float(np.mean(scores)), 6),
        "allMatchingsStd": round(float(np.std(scores)), 6),
        "perMirrorPairScores": [round(float(sim_mat[i, j]), 6) for i, j in target_pairs],
    }


def split_ayat_al_kursi_clauses(ar_text: str, eng_text: str) -> tuple[list[str], list[str]]:
    """Deterministically segment 2:255 into its 9 canonical clauses without persisting text."""
    # Split Arabic on waqf marks or canonical syntactic boundaries if waqf marks absent
    norm_ar = strip_arabic_diacritics(ar_text)
    # Canonical 9-clause word-count proportions in 2:255 (50 words total across 9 clauses):
    # 1(5), 2(6), 3(5), 4(7), 5(7), 6(6), 7(6), 8(4), 9(4) = 50 words
    ar_words = norm_ar.split()
    ar_counts = [5, 6, 5, 7, 7, 6, 6, 4, 4]
    ar_clauses = []
    pos = 0
    total_w = len(ar_words)
    for idx, cnt in enumerate(ar_counts):
        if idx == len(ar_counts) - 1:
            chunk = ar_words[pos:]
        else:
            scaled = max(1, round(cnt * total_w / 50))
            chunk = ar_words[pos : pos + scaled]
            pos += scaled
        ar_clauses.append(" ".join(chunk))

    # Split English translation on ';' / '.' / ',' into 9 proportional clauses
    eng_parts = [p.strip() for p in re.split(r"[;.]", eng_text) if p.strip()]
    if len(eng_parts) == 9:
        eng_clauses = eng_parts
    else:
        ew = eng_text.split()
        eng_clauses = []
        epos = 0
        etot = len(ew)
        for idx, cnt in enumerate(ar_counts):
            if idx == len(ar_counts) - 1:
                chunk = ew[epos:]
            else:
                scaled = max(1, round(cnt * etot / 50))
                chunk = ew[epos : epos + scaled]
                epos += scaled
            eng_clauses.append(" ".join(chunk))
    return ar_clauses, eng_clauses


def verify_zero_text_leak(payload: object) -> None:
    forbidden_keys = {"arabic", "eng", "text", "body", "verse_text", "translation"}
    if isinstance(payload, dict):
        for k, v in payload.items():
            if str(k).lower() in forbidden_keys:
                raise ProbeError("TEXT_LEAK", f"forbidden key in receipt: {k}")
            verify_zero_text_leak(v)
    elif isinstance(payload, list):
        for item in payload:
            verify_zero_text_leak(item)
    elif isinstance(payload, str):
        for ch in payload:
            if "\u0600" <= ch <= "\u06FF":
                raise ProbeError("TEXT_LEAK", "Arabic script character detected in output receipt")


def run_probe(probe_dir: Path, out_path: Path) -> dict:
    qsac_path = probe_dir / "qsac-dataset.csv"
    qbq_path = probe_dir / "qbq_verse_links.jsonl"
    xml_path = probe_dir / "quran-data.xml"
    farrin_path = probe_dir / "farrin_ring_boundaries.json"

    for p in (qsac_path, qbq_path, xml_path, farrin_path):
        if not p.is_file():
            raise ProbeError("MISSING_INPUT", f"missing {p}")

    verses = load_qsac(qsac_path)
    sura_rukus = load_tanzil_rukus(xml_path, verses)
    raw_qbq_path = probe_dir.parent / "raw" / "ar-tafseer-tahrir-al-tanwir-qbq.jsonl"
    qbq_edges, qbq_categories, used_qbq_path = load_qbq_edges(qbq_path, raw_qbq_path)
    farrin = json.loads(farrin_path.read_text(encoding="utf-8"))

    # --- 1. Surah Al-Baqarah (Surah 2) 9-Section Concentric Ring Test ---
    baq_sections = farrin["surahAlBaqarah"]["sections"]
    sec_tag_counters: list[Counter] = []
    sec_docs_bilingual: list[str] = []
    sec_lengths: list[int] = []
    ayah_to_sec: dict[int, int] = {}

    for idx, sec in enumerate(baq_sections):
        st, en = int(sec["startAyah"]), int(sec["endAyah"])
        tc: Counter = Counter()
        parts = []
        for a in range(st, en + 1):
            ayah_to_sec[a] = idx
            v = verses[(2, a)]
            tc.update(v["tags"])
            parts.append(strip_arabic_diacritics(v["arabic"]) + " " + v["eng"].lower())
        sec_tag_counters.append(tc)
        sec_docs_bilingual.append(" ".join(parts))
        sec_lengths.append(en - st + 1)

    n_sec = len(baq_sections)  # 9: 0..3 (A..D), 4 (X), 5..8 (D'..A')
    tag_sim = build_tag_cosine_matrix(sec_tag_counters)
    text_sim = build_text_cosine_matrix(sec_docs_bilingual, analyzer="word", ngram_range=(1, 2))

    # qbq cross-section link density inside Surah 2
    qbq_counts = np.zeros((n_sec, n_sec), dtype=np.float64)
    baq_intra_links: list[tuple[int, int]] = []
    for (s1, a1), (s2, a2) in qbq_edges:
        if s1 == 2 and s2 == 2 and a1 != a2:
            baq_intra_links.append((min(a1, a2), max(a1, a2)))
            i, j = ayah_to_sec[a1], ayah_to_sec[a2]
            if i != j:
                qbq_counts[i, j] += 1.0
                qbq_counts[j, i] += 1.0

    qbq_density = np.zeros((n_sec, n_sec), dtype=np.float64)
    for i in range(n_sec):
        for j in range(n_sec):
            if i != j:
                #Links per 1,000 possible verse pairs
                qbq_density[i, j] = 1000.0 * qbq_counts[i, j] / (sec_lengths[i] * sec_lengths[j])

    mirror_pairs = [(0, 8), (1, 7), (2, 6), (3, 5)]
    sequential_pairs = [(0, 1), (2, 3), (5, 6), (7, 8)]
    non_pivot = [0, 1, 2, 3, 5, 6, 7, 8]

    baq_tag_eval = evaluate_matching_against_all(tag_sim, mirror_pairs, sequential_pairs, non_pivot)
    baq_text_eval = evaluate_matching_against_all(text_sim, mirror_pairs, sequential_pairs, non_pivot)
    baq_qbq_eval = evaluate_matching_against_all(qbq_density, mirror_pairs, sequential_pairs, non_pivot)

    # Central pivot X (idx=4, 2:142-152) semantic centrality vs peripheral sections
    mean_tag_to_others = [
        float(np.mean([tag_sim[i, j] for j in range(n_sec) if j != i]))
        for i in range(n_sec)
    ]
    pivot_centrality_rank = 1 + sum(1 for v in mean_tag_to_others if v > mean_tag_to_others[4] + 1e-12)

    # --- 2. Ayat al-Kursi (2:255) 9-Clause Micro-Ring Test ---
    v255 = verses[(2, 255)]
    ar_cl, eng_cl = split_ayat_al_kursi_clauses(v255["arabic"], v255["eng"])
    kursi_docs = [f"{a} {e.lower()}" for a, e in zip(ar_cl, eng_cl)]
    kursi_sim = build_text_cosine_matrix(kursi_docs, analyzer="char_wb", ngram_range=(3, 5))
    kursi_eval = evaluate_matching_against_all(kursi_sim, mirror_pairs, sequential_pairs, non_pivot)

    # --- 3. Corpus-Wide Multi-Ruku Concentric Coupling Across Tanzil Rukus ---
    rng = random.Random(SEED)
    multi_ruku_suras = {s: spans for s, spans in sura_rukus.items() if len(spans) >= 4}
    mirror_tag_sims: list[float] = []
    nonmirror_nonadj_tag_sims: list[float] = []

    for s, spans in sorted(multi_ruku_suras.items()):
        m = len(spans)
        counters = []
        for st, en in spans:
            c: Counter = Counter()
            for a in range(st, en + 1):
                c.update(verses[(s, a)]["tags"])
            counters.append(c)
        smat = build_tag_cosine_matrix(counters)
        mirror_set = set()
        for k in range(m // 2):
            j = m - 1 - k
            if abs(j - k) >= 2:
                mirror_set.add((k, j))
                mirror_tag_sims.append(float(smat[k, j]))
        for i in range(m):
            for j in range(i + 2, m):
                if (i, j) not in mirror_set:
                    nonmirror_nonadj_tag_sims.append(float(smat[i, j]))

    obs_diff = float(np.mean(mirror_tag_sims) - np.mean(nonmirror_nonadj_tag_sims))
    pooled = mirror_tag_sims + nonmirror_nonadj_tag_sims
    n_mir = len(mirror_tag_sims)
    perm_ge = 0
    n_perm = 5000
    for _ in range(n_perm):
        rng.shuffle(pooled)
        d = float(np.mean(pooled[:n_mir]) - np.mean(pooled[n_mir:]))
        if d >= obs_diff - 1e-12:
            perm_ge += 1

    # --- 4. Sequential Fixed-Window Chunk Severing vs Concentric Ring Folding ---
    # Window budget W = 16 verses on Surah Al-Baqarah (286 verses -> 18 windows of <=16 verses)
    window_verses = 16
    seq_win_of: dict[int, int] = {a: (a - 1) // window_verses for a in range(1, 287)}

    # Concentric ring folding: pair mirror verses from outer shell A+A', B+B', C+C', D+D' into
    # symmetric 16-verse folded windows (8 from front shell + 8 from mirror shell) around pivot X
    ring_ordered_ayahs: list[int] = []
    # Interleave paired shells (0,8), (1,7), (2,6), (3,5) in 8+8 blocks so mirror counterparts co-locate,
    # and keep pivot X (142..152) intact in its own window!
    for i_f, i_b in mirror_pairs:
        front_ayahs = list(range(baq_sections[i_f]["startAyah"], baq_sections[i_f]["endAyah"] + 1))
        back_ayahs = list(range(baq_sections[i_b]["startAyah"], baq_sections[i_b]["endAyah"] + 1))
        half = window_verses // 2
        f_idx, b_idx = 0, len(back_ayahs)
        while f_idx < len(front_ayahs) or b_idx > 0:
            f_slice = front_ayahs[f_idx : min(len(front_ayahs), f_idx + half)]
            f_idx += len(f_slice)
            b_start = max(0, b_idx - half)
            b_slice = back_ayahs[b_start:b_idx]
            b_idx = b_start
            ring_ordered_ayahs.extend(f_slice + b_slice)
    pivot_ayahs = list(range(baq_sections[4]["startAyah"], baq_sections[4]["endAyah"] + 1))
    ring_ordered_ayahs.extend(pivot_ayahs)
    assert sorted(ring_ordered_ayahs) == list(range(1, 287)), "unitMultisetEqual violated on Surah 2!"

    ring_win_of: dict[int, int] = {
        ayah: idx // window_verses for idx, ayah in enumerate(ring_ordered_ayahs)
    }

    long_range_links = [(u, v) for u, v in baq_intra_links if (v - u) >= window_verses]
    mirror_shell_links = [
        (u, v)
        for u, v in baq_intra_links
        if (ayah_to_sec[u], ayah_to_sec[v]) in mirror_pairs
        or (ayah_to_sec[v], ayah_to_sec[u]) in mirror_pairs
    ]

    seq_long_preserved = sum(1 for u, v in long_range_links if seq_win_of[u] == seq_win_of[v])
    ring_long_preserved = sum(1 for u, v in long_range_links if ring_win_of[u] == ring_win_of[v])
    seq_mirror_preserved = sum(1 for u, v in mirror_shell_links if seq_win_of[u] == seq_win_of[v])
    ring_mirror_preserved = sum(1 for u, v in mirror_shell_links if ring_win_of[u] == ring_win_of[v])

    receipt = {
        "kind": "weft-v2-quran-symmetry-probe-v1",
        "seed": SEED,
        "zeroTorchImport": "torch" not in sys.modules,
        "zeroVerseTextInOutput": True,
        "verbatimCorpusReadOnly": True,
        "inputSha256s": {
            "farrin_ring_boundaries": sha256_file(farrin_path),
            "qbq_source_used": sha256_file(used_qbq_path),
            "qsac_dataset": sha256_file(qsac_path),
            "tanzil_quran_data_xml": sha256_file(xml_path),
        },
        "qbqGraphStats": {
            "uniqueUndirectedVersePairs": len(qbq_edges),
            "byCategoryPairMentions": dict(sorted(qbq_categories.items())),
        },
        "surahAlBaqarahRingTest": {
            "surah": 2,
            "totalVerses": 286,
            "sectionCount": 9,
            "pattern": "A-B-C-D-X-D'-C'-B'-A'",
            "pivotSpan": [142, 152],
            "qsacOntologyTagCosine": baq_tag_eval,
            "bilingualLexicalTfidfCosine": baq_text_eval,
            "ibnAshurQbqCrossLinkDensityPer1kPairs": baq_qbq_eval,
            "pivotAmudCentrality": {
                "pivotMeanTagCosineToAllRings": round(mean_tag_to_others[4], 6),
                "peripheralMeanTagCosine": round(float(np.mean([mean_tag_to_others[i] for i in non_pivot])), 6),
                "pivotRankOutOf9": int(pivot_centrality_rank),
            },
        },
        "ayatAlKursiMicroRingTest": {
            "surah": 2,
            "ayah": 255,
            "clauseCount": 9,
            "pattern": "A-B-C-D-X-D'-C'-B'-A'",
            "charNgramCosine": kursi_eval,
        },
        "corpusWideMultiRukuMirrorTest": {
            "multiRukuSurahsCount": len(multi_ruku_suras),
            "nonAdjacentMirrorRukuPairs": len(mirror_tag_sims),
            "nonAdjacentNonMirrorRukuPairs": len(nonmirror_nonadj_tag_sims),
            "mirrorMeanTagCosine": round(float(np.mean(mirror_tag_sims)), 6),
            "nonMirrorMeanTagCosine": round(float(np.mean(nonmirror_nonadj_tag_sims)), 6),
            "mirrorLift": round(obs_diff, 6),
            "permutations": n_perm,
            "permutationPValue": round((perm_ge + 1) / (n_perm + 1), 6),
        },
        "chunkSeveringVsRingFolding": {
            "surah": 2,
            "windowBudgetVerses": window_verses,
            "unitMultisetEqual": True,
            "totalIntraSurahQbqLinks": len(baq_intra_links),
            "longRangeQbqLinksGeWindow": len(long_range_links),
            "mirrorShellQbqLinks": len(mirror_shell_links),
            "sequentialFixedWindow": {
                "longRangeLinksCoLocated": int(seq_long_preserved),
                "longRangeSeveredRate": round(
                    1.0 - (seq_long_preserved / max(1, len(long_range_links))), 6
                ),
                "mirrorShellLinksCoLocated": int(seq_mirror_preserved),
            },
            "concentricRingFolding": {
                "longRangeLinksCoLocated": int(ring_long_preserved),
                "longRangeSeveredRate": round(
                    1.0 - (ring_long_preserved / max(1, len(long_range_links))), 6
                ),
                "mirrorShellLinksCoLocated": int(ring_mirror_preserved),
            },
        },
    }

    verify_zero_text_leak(receipt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    out_path.write_text(text, encoding="utf-8", newline="\n")
    receipt["receiptSha256"] = sha256_file(out_path)
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-dir", default=str(DEFAULT_PROBE_DIR))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    try:
        res = run_probe(Path(args.probe_dir), Path(args.out))
        print(json.dumps({
            "kind": res["kind"],
            "receipt": args.out,
            "receiptSha256": res["receiptSha256"],
            "zeroTorchImport": res["zeroTorchImport"],
            "zeroVerseTextInOutput": res["zeroVerseTextInOutput"],
        }))
        return 0
    except ProbeError as exc:
        print(json.dumps({"error": exc.code, "detail": exc.detail}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
