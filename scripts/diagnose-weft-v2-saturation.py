#!/usr/bin/env python3
"""CPU-only saturation, implied pre-sigmoid logit, and Reading A/B diagnostics.

Reads existing exhaustive pairwise score pools (`results/weft-hierarchy-inputs-v5`
and `results/weft-se-scores-sqa`) together with curated v5 splits and SE metadata,
then writes a fail-closed, deterministic JSON receipt with zero raw unit text.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

V5_PROFILES = ("hospital-network", "municipal-office", "regional-logistics")
QUANTILE_PROBS = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999)
QUANTILE_NAMES = ("p01", "p05", "p10", "p25", "p50", "p75", "p90", "p95", "p99", "p999")
UNIT_TYPE_NAMES = ("question", "answer", "comment")
UNIT_TYPE_TO_ID = {name: idx for idx, name in enumerate(UNIT_TYPE_NAMES)}
FORBIDDEN_KEYS = {"text", "textA", "textB", "textPreview"}
EXEMPT_NOTE_KEYS = {"symmetrizedMeanSigmoidNote"}


class DiagnosisError(Exception):
    """Base typed exception for fail-closed script errors."""

    code = "diagnosis_error"


class MissingInputError(DiagnosisError):
    code = "missing_input"


class CorruptInputError(DiagnosisError):
    code = "corrupt_input"


class SchemaValidationError(DiagnosisError):
    code = "schema_validation"


class SafetyLeakError(DiagnosisError):
    code = "safety_leak"


def sha256_file(path: Path) -> str:
    """Compute streaming SHA-256 hex digest of a file."""
    if not path.is_file():
        raise MissingInputError(f"Required file not found: {path}")
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def load_json_checked(path: Path) -> Any:
    """Load and parse JSON file fail-closed."""
    if not path.is_file():
        raise MissingInputError(f"Required JSON file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise CorruptInputError(f"Failed to parse JSON {path}: {exc}") from exc


def doc_key(doc_id: str, text: str) -> str:
    """Canonical unit key matching prepare-weft-hierarchy-inputs.py."""
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    return f"{doc_id}#{digest}"


def pack_pair_ids(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pack unordered index pairs into sorted-canonical uint64 keys."""
    lo = np.minimum(a, b).astype(np.uint64)
    hi = np.maximum(a, b).astype(np.uint64)
    return (lo << np.uint64(32)) | hi


def load_npz_checked(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load pairs.npz and validate array presence, lengths, indices, and scores."""
    if not path.is_file():
        raise MissingInputError(f"Required NPZ file not found: {path}")
    try:
        npz = np.load(path, allow_pickle=False)
    except Exception as exc:
        raise CorruptInputError(f"Failed to load NPZ {path}: {exc}") from exc
    try:
        required = ("unitKeys", "a", "b", "linkScore")
        missing = [k for k in required if k not in npz.files]
        if missing:
            raise SchemaValidationError(f"{path} missing arrays: {missing}")
        unit_keys = np.asarray(npz["unitKeys"])
        a = np.asarray(npz["a"], dtype=np.int64)
        b = np.asarray(npz["b"], dtype=np.int64)
        scores = np.asarray(npz["linkScore"], dtype=np.float32)
    finally:
        npz.close()

    if not (len(a) == len(b) == len(scores)):
        raise SchemaValidationError(
            f"{path} array length mismatch: a={len(a)}, b={len(b)}, linkScore={len(scores)}"
        )
    if len(scores) > 0:
        if np.any(a < 0) or np.any(b < 0) or np.any(a >= len(unit_keys)) or np.any(b >= len(unit_keys)):
            raise SchemaValidationError(f"{path} contains out-of-range unit indices")
        if not np.all(np.isfinite(scores)):
            raise CorruptInputError(f"{path} contains non-finite linkScore values")
        if float(np.min(scores)) < -1e-6 or float(np.max(scores)) > 1.0 + 1e-6:
            raise SchemaValidationError(
                f"{path} linkScore out of [0,1]: min={float(np.min(scores))}, max={float(np.max(scores))}"
            )
    return unit_keys, a, b, scores


def compute_logit_saturation(scores: np.ndarray) -> dict[str, Any]:
    """Compute implied pre-sigmoid logit quantiles and saturation fractions."""
    n = int(len(scores))
    if n == 0:
        return {
            "count": 0,
            "float32ExactOneCount": 0,
            "float32ExactOneShare": 0.0,
            "clip1e7CeilingCount": 0,
            "clip1e7CeilingShare": 0.0,
            "f32EpsLogitGe16_6Count": 0,
            "f32EpsLogitGe16_6Share": 0.0,
            "moderateHighLogit3to10Count": 0,
            "moderateHighLogit3to10Share": 0.0,
            "highNonClippedLogit10to16_6Count": 0,
            "highNonClippedLogit10to16_6Share": 0.0,
            "logit0to3Count": 0,
            "logit0to3Share": 0.0,
            "logitLt0Count": 0,
            "logitLt0Share": 0.0,
            "scoreQuantiles": None,
            "clip1e7LogitQuantiles": None,
        }

    s64 = scores.astype(np.float64)
    p_1e7 = np.clip(s64, 1e-7, 1.0 - 1e-7)
    logit_1e7 = np.log(p_1e7 / (1.0 - p_1e7))

    half_ulp = 0.5 * float(np.finfo(np.float32).eps)
    p_f32 = np.clip(s64, half_ulp, 1.0 - half_ulp)
    logit_f32 = np.log(p_f32 / (1.0 - p_f32))

    eq_one = scores == np.float32(1.0)
    ceil_1e7 = s64 >= (1.0 - 1e-7)
    ge_16_6 = logit_f32 >= 16.6
    in_10_16_6 = (logit_f32 >= 10.0) & (logit_f32 < 16.6)
    in_3_10 = (logit_f32 >= 3.0) & (logit_f32 < 10.0)
    in_0_3 = (logit_f32 >= 0.0) & (logit_f32 < 3.0)
    lt_0 = logit_f32 < 0.0

    s_qs = np.quantile(s64, QUANTILE_PROBS)
    l_qs = np.quantile(logit_1e7, QUANTILE_PROBS)

    score_quantiles = {name: float(val) for name, val in zip(QUANTILE_NAMES, s_qs)}
    score_quantiles["min"] = float(np.min(s64))
    score_quantiles["max"] = float(np.max(s64))
    score_quantiles["mean"] = float(np.mean(s64))

    logit_quantiles = {name: float(val) for name, val in zip(QUANTILE_NAMES, l_qs)}
    logit_quantiles["min"] = float(np.min(logit_1e7))
    logit_quantiles["max"] = float(np.max(logit_1e7))
    logit_quantiles["mean"] = float(np.mean(logit_1e7))

    return {
        "count": n,
        "float32ExactOneCount": int(np.sum(eq_one)),
        "float32ExactOneShare": float(np.mean(eq_one)),
        "clip1e7CeilingCount": int(np.sum(ceil_1e7)),
        "clip1e7CeilingShare": float(np.mean(ceil_1e7)),
        "f32EpsLogitGe16_6Count": int(np.sum(ge_16_6)),
        "f32EpsLogitGe16_6Share": float(np.mean(ge_16_6)),
        "moderateHighLogit3to10Count": int(np.sum(in_3_10)),
        "moderateHighLogit3to10Share": float(np.mean(in_3_10)),
        "highNonClippedLogit10to16_6Count": int(np.sum(in_10_16_6)),
        "highNonClippedLogit10to16_6Share": float(np.mean(in_10_16_6)),
        "logit0to3Count": int(np.sum(in_0_3)),
        "logit0to3Share": float(np.mean(in_0_3)),
        "logitLt0Count": int(np.sum(lt_0)),
        "logitLt0Share": float(np.mean(lt_0)),
        "scoreQuantiles": score_quantiles,
        "clip1e7LogitQuantiles": logit_quantiles,
    }


def _band_row(mask: np.ndarray, is_pos: np.ndarray, total_pos: int, total_neg: int) -> dict[str, Any]:
    total = int(np.sum(mask))
    pos = int(np.sum(mask & is_pos))
    neg = total - pos
    return {
        "totalPairs": total,
        "sameThreadPositives": pos,
        "sameThemeCrossThreadNegatives": neg,
        "falseMergeShareOfBand": float(neg / total) if total else None,
        "precision": float(pos / total) if total else None,
        "positiveRecall": float(pos / total_pos) if total_pos else None,
        "falseMergeRateOfAllNegs": float(neg / total_neg) if total_neg else None,
    }


def compute_band_decomposition(scores: np.ndarray, is_pos: np.ndarray) -> dict[str, Any]:
    """Decompose threshold bands and 20-bin histogram into positives vs negatives."""
    total_pairs = int(len(scores))
    total_pos = int(np.sum(is_pos))
    total_neg = total_pairs - total_pos

    bands = {
        "eq_1_0": scores == np.float32(1.0),
        "ge_0_99": scores >= np.float32(0.99),
        "ge_0_95": scores >= np.float32(0.95),
        "ge_0_50": scores >= np.float32(0.50),
        "in_0_45_0_55": (scores >= np.float32(0.45)) & (scores < np.float32(0.55)),
        "in_0_95_0_99": (scores >= np.float32(0.95)) & (scores < np.float32(0.99)),
        "in_0_99_1_00": (scores >= np.float32(0.99)) & (scores < np.float32(1.0)),
        "lt_0_45": scores < np.float32(0.45),
    }

    bin_edges = np.linspace(0.0, 1.0, 21, dtype=np.float64)
    pos_hist, _ = np.histogram(scores[is_pos], bins=bin_edges)
    neg_hist, _ = np.histogram(scores[~is_pos], bins=bin_edges)

    return {
        "totalPairs": total_pairs,
        "totalPositives": total_pos,
        "totalNegatives": total_neg,
        "positiveRate": float(total_pos / total_pairs) if total_pairs else None,
        "bands": {k: _band_row(m, is_pos, total_pos, total_neg) for k, m in bands.items()},
        "histogram20": {
            "edges": [round(float(x), 4) for x in bin_edges],
            "positives": [int(x) for x in pos_hist],
            "negatives": [int(x) for x in neg_hist],
        },
    }


def summarize_split(scores: np.ndarray, is_pos: np.ndarray) -> dict[str, Any]:
    """Bundle band decomposition and positive/negative logit distributions."""
    return {
        "decomposition": compute_band_decomposition(scores, is_pos),
        "logits": {
            "all": compute_logit_saturation(scores),
            "positives": compute_logit_saturation(scores[is_pos]),
            "negatives": compute_logit_saturation(scores[~is_pos]),
        },
    }


def index_curated_v5_pairs(v5_pairs_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Index curated v5 train.jsonl.gz and eval.jsonl pairs by canonical unit keys."""
    if not v5_pairs_dir.is_dir():
        raise MissingInputError(f"v5 pairs directory not found: {v5_pairs_dir}")

    files = [("train", v5_pairs_dir / "train.jsonl.gz"), ("eval", v5_pairs_dir / "eval.jsonl")]
    digests: dict[str, str] = {}
    records: dict[str, dict[str, Any]] = {"train": defaultdict(list), "eval": defaultdict(list)}

    for split_name, path in files:
        digests[f"v5_pairs_{split_name}"] = sha256_file(path)
        opener = gzip.open if path.suffix == ".gz" else open
        try:
            with opener(path, "rt", encoding="utf-8") as fh:
                for line in fh:
                    row = json.loads(line)
                    prov = row["provenance"]
                    ka = doc_key(prov["docIds"][0], row["textA"])
                    kb = doc_key(prov["docIds"][1], row["textB"])
                    records[split_name][row["pairType"]].append(
                        (ka, kb, row["label"], prov["themes"][0], prov["themes"][1])
                    )
        except (OSError, json.JSONDecodeError, KeyError, IndexError) as exc:
            raise CorruptInputError(f"Corrupt record in {path}: {exc}") from exc
    return records, digests


def analyze_v5_profile(
    profile: str,
    v5_hier_dir: Path,
    curated_records: dict[str, dict[str, list[tuple[str, str, str, str, str]]]],
) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
    """Analyze one v5 synthetic exhaustive pool and match curated pairs into it."""
    units_path = v5_hier_dir / f"{profile}-units.json"
    threads_path = v5_hier_dir / f"{profile}-threads.json"
    pairs_path = v5_hier_dir / f"{profile}-pairs.npz"

    digests = {
        f"{profile}_units": sha256_file(units_path),
        f"{profile}_threads": sha256_file(threads_path),
        f"{profile}_pairs": sha256_file(pairs_path),
    }

    units_obj = load_json_checked(units_path)
    threads_map = load_json_checked(threads_path)
    unit_keys_npz, a, b, scores = load_npz_checked(pairs_path)

    unit_to_idx = {str(k): idx for idx, k in enumerate(unit_keys_npz)}
    unit_theme_by_idx: list[str] = [""] * len(unit_keys_npz)
    for item in units_obj["units"]:
        idx = unit_to_idx.get(item["key"])
        if idx is not None:
            unit_theme_by_idx[idx] = str(item["theme"])

    unique_threads = sorted(set(threads_map.values()))
    thread_to_id = {th: i for i, th in enumerate(unique_threads)}
    unit_thread_ids = np.array(
        [thread_to_id.get(threads_map.get(str(k), ""), -1) for k in unit_keys_npz],
        dtype=np.int32,
    )

    if np.any(unit_thread_ids < 0):
        raise SchemaValidationError(f"{profile}: missing thread mapping for one or more units")

    is_pos = unit_thread_ids[a] == unit_thread_ids[b]
    full_summary = summarize_split(scores, is_pos)

    packed_npz = pack_pair_ids(a, b)
    order = np.argsort(packed_npz)
    packed_sorted = packed_npz[order]

    curated_matched_indices: set[int] = set()
    curated_neg_themes: set[str] = set()
    curated_by_split: dict[str, dict[str, Any]] = {"train": {}, "eval": {}}
    curated_raw_scores: dict[str, dict[str, np.ndarray]] = {"train": {}, "eval": {}}

    for split_name in ("train", "eval"):
        for pair_type, entries in sorted(curated_records[split_name].items()):
            matched_npz_idx: list[int] = []
            same_theme_count = 0
            in_units_count = 0
            for ka, kb, _label, t_a, t_b in entries:
                ia = unit_to_idx.get(ka)
                ib = unit_to_idx.get(kb)
                if ia is None or ib is None:
                    continue
                in_units_count += 1
                if t_a != t_b:
                    continue
                same_theme_count += 1
                key64 = np.uint64((min(ia, ib) << 32) | max(ia, ib))
                pos_idx = int(np.searchsorted(packed_sorted, key64))
                if pos_idx < len(packed_sorted) and packed_sorted[pos_idx] == key64:
                    orig_idx = int(order[pos_idx])
                    matched_npz_idx.append(orig_idx)
                    curated_matched_indices.add(orig_idx)
                    if "negative" in pair_type:
                        curated_neg_themes.add(unit_theme_by_idx[ia])
            if matched_npz_idx:
                idx_arr = np.asarray(matched_npz_idx, dtype=np.int64)
                pt_scores = scores[idx_arr]
                curated_raw_scores[split_name][pair_type] = pt_scores
                curated_by_split[split_name][pair_type] = {
                    "matchedPairs": len(matched_npz_idx),
                    "bothInHierUnits": in_units_count,
                    "sameThemeAndInHierUnits": same_theme_count,
                    "sameThreadInThreadsJson": int(np.sum(is_pos[idx_arr])),
                    "logits": compute_logit_saturation(pt_scores),
                }

    seen_mask = np.zeros(len(scores), dtype=bool)
    if curated_matched_indices:
        seen_mask[list(curated_matched_indices)] = True
    unseen_neg_mask = (~is_pos) & (~seen_mask)

    theme_match_unit_mask = np.array([t in curated_neg_themes for t in unit_theme_by_idx], dtype=bool)
    unseen_theme_matched_neg_mask = unseen_neg_mask & theme_match_unit_mask[a] & theme_match_unit_mask[b]

    unseen_neg_scores = scores[unseen_neg_mask]
    unseen_tm_neg_scores = scores[unseen_theme_matched_neg_mask]

    profile_report = {
        "unitCount": int(len(unit_keys_npz)),
        "threadCount": int(len(unique_threads)),
        "summary": full_summary,
        "curatedMatchedInNpz": curated_by_split,
        "unseenExhaustiveNegatives": {
            "allThemes": compute_logit_saturation(unseen_neg_scores),
            "curatedNegativeThemesOnly": {
                "themeCount": len(curated_neg_themes),
                "stats": compute_logit_saturation(unseen_tm_neg_scores),
            },
        },
    }
    raw_arrays = {
        "scores": scores,
        "is_pos": is_pos,
        "curated_scores": curated_raw_scores,
        "unseen_neg_scores": unseen_neg_scores,
        "unseen_theme_matched_neg_scores": unseen_tm_neg_scores,
    }
    return profile_report, digests, raw_arrays


def analyze_se_corpus(se_corpus_dir: Path, se_scores_dir: Path) -> tuple[dict[str, Any], dict[str, str]]:
    """Analyze Stack Exchange exhaustive score pool, split cuts, and unit-type tail."""
    units_path = se_corpus_dir / "units.json"
    threads_path = se_corpus_dir / "threads.json"
    splits_path = se_corpus_dir / "splits.json"
    pairs_path = se_scores_dir / "pairs.npz"
    pairs_receipt_path = se_scores_dir / "pairs-receipt.json"

    digests = {
        "se_units": sha256_file(units_path),
        "se_threads": sha256_file(threads_path),
        "se_splits": sha256_file(splits_path),
        "se_pairs": sha256_file(pairs_path),
        "se_pairs_receipt": sha256_file(pairs_receipt_path),
    }

    units = load_json_checked(units_path)
    threads = load_json_checked(threads_path)
    splits = load_json_checked(splits_path)
    pairs_receipt = load_json_checked(pairs_receipt_path)
    unit_keys_npz, a, b, scores = load_npz_checked(pairs_path)

    eval_thread_set = set(splits["evalThreadKeys"])
    train_thread_set = set(splits["trainThreadKeys"])
    thread_keys_sorted = sorted(threads.keys())
    thread_to_id = {tk: i for i, tk in enumerate(thread_keys_sorted)}

    n_units = len(unit_keys_npz)
    unit_thread_ids = np.empty(n_units, dtype=np.int32)
    unit_is_eval = np.empty(n_units, dtype=bool)
    unit_type_ids = np.empty(n_units, dtype=np.int8)

    for idx, k_raw in enumerate(unit_keys_npz):
        k = str(k_raw)
        u = units.get(k)
        if u is None:
            raise SchemaValidationError(f"SE pairs.npz unitKey missing from units.json: {k}")
        th_key = u["thread"]
        th_id = thread_to_id.get(th_key)
        if th_id is None:
            raise SchemaValidationError(f"SE unit {k} references missing thread {th_key}")
        unit_thread_ids[idx] = th_id
        if th_key in eval_thread_set:
            unit_is_eval[idx] = True
        elif th_key in train_thread_set:
            unit_is_eval[idx] = False
        else:
            raise SchemaValidationError(f"SE thread {th_key} absent from both trainThreadKeys and evalThreadKeys")
        utype = u["type"]
        if utype not in UNIT_TYPE_TO_ID:
            raise SchemaValidationError(f"Unknown SE unit type {utype}")
        unit_type_ids[idx] = UNIT_TYPE_TO_ID[utype]

    is_pos = unit_thread_ids[a] == unit_thread_ids[b]
    eval_a = unit_is_eval[a]
    eval_b = unit_is_eval[b]

    split_masks = {
        "all": np.ones(len(scores), dtype=bool),
        "trainOnly": (~eval_a) & (~eval_b),
        "evalOnly": eval_a & eval_b,
        "crossSplit": eval_a ^ eval_b,
    }
    split_summaries = {name: summarize_split(scores[m], is_pos[m]) for name, m in split_masks.items()}

    ta = unit_type_ids[a]
    tb = unit_type_ids[b]
    lo_t = np.minimum(ta, tb)
    hi_t = np.maximum(ta, tb)

    unit_type_breakdown: dict[str, dict[str, Any]] = {"all": {}, "evalOnly": {}}
    for scope_name, scope_mask in (("all", split_masks["all"]), ("evalOnly", split_masks["evalOnly"])):
        for i in range(len(UNIT_TYPE_NAMES)):
            for j in range(i, len(UNIT_TYPE_NAMES)):
                pair_label = f"{UNIT_TYPE_NAMES[i]}-{UNIT_TYPE_NAMES[j]}"
                m = scope_mask & (lo_t == i) & (hi_t == j)
                sub_s = scores[m]
                sub_p = is_pos[m]
                pos_s = sub_s[sub_p]
                neg_s = sub_s[~sub_p]
                n_pos = int(len(pos_s))
                n_neg = int(len(neg_s))
                pos_ge95 = int(np.sum(pos_s >= np.float32(0.95))) if n_pos else 0
                neg_ge95 = int(np.sum(neg_s >= np.float32(0.95))) if n_neg else 0
                pos_eq1 = int(np.sum(pos_s == np.float32(1.0))) if n_pos else 0
                neg_eq1 = int(np.sum(neg_s == np.float32(1.0))) if n_neg else 0
                pos_ge50 = int(np.sum(pos_s >= np.float32(0.50))) if n_pos else 0
                neg_ge50 = int(np.sum(neg_s >= np.float32(0.50))) if n_neg else 0
                neg_mid = int(np.sum((neg_s >= np.float32(0.45)) & (neg_s < np.float32(0.55)))) if n_neg else 0
                unit_type_breakdown[scope_name][pair_label] = {
                    "totalPairs": int(len(sub_s)),
                    "positives": n_pos,
                    "negatives": n_neg,
                    "meanScorePos": float(np.mean(pos_s)) if n_pos else None,
                    "meanScoreNeg": float(np.mean(neg_s)) if n_neg else None,
                    "pos_eq_1_0": pos_eq1,
                    "neg_eq_1_0": neg_eq1,
                    "pos_ge_0_95": pos_ge95,
                    "neg_ge_0_95": neg_ge95,
                    "pos_ge_0_50": pos_ge50,
                    "neg_ge_0_50": neg_ge50,
                    "neg_in_0_45_0_55": neg_mid,
                    "falseMergeShareAt_1_0": float(neg_eq1 / (pos_eq1 + neg_eq1)) if (pos_eq1 + neg_eq1) else None,
                    "falseMergeShareAt_0_95": float(neg_ge95 / (pos_ge95 + neg_ge95)) if (pos_ge95 + neg_ge95) else None,
                    "falseMergeRateNeg_ge_0_95": float(neg_ge95 / n_neg) if n_neg else None,
                    "falseMergeRateNeg_eq_1_0": float(neg_eq1 / n_neg) if n_neg else None,
                }

    se_report = {
        "modelSha256": pairs_receipt.get("modelSha256"),
        "scorerMode": pairs_receipt.get("scorerMode"),
        "unitCount": int(n_units),
        "threadCount": int(len(threads)),
        "trainThreadCount": int(len(train_thread_set)),
        "evalThreadCount": int(len(eval_thread_set)),
        "splits": split_summaries,
        "unitTypeBreakdown": unit_type_breakdown,
    }
    return se_report, digests


def build_reading_ab_summary(
    per_profile_raw: dict[str, dict[str, Any]],
    gate34_path: Path,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Compare curated same-theme negatives against exhaustive cross-thread negatives."""
    gate34_digest = sha256_file(gate34_path)
    gate34 = load_json_checked(gate34_path)
    per_type_eval = gate34.get("gate3", {}).get("perTypeBoundaryComposition", {})

    curated_train_types: dict[str, list[np.ndarray]] = defaultdict(list)
    curated_eval_types: dict[str, list[np.ndarray]] = defaultdict(list)
    unseen_all_parts: list[np.ndarray] = []
    unseen_tm_parts: list[np.ndarray] = []

    for prof_data in per_profile_raw.values():
        unseen_all_parts.append(prof_data["unseen_neg_scores"])
        unseen_tm_parts.append(prof_data["unseen_theme_matched_neg_scores"])
        for pt, arr in prof_data["curated_scores"]["train"].items():
            curated_train_types[pt].append(arr)
        for pt, arr in prof_data["curated_scores"]["eval"].items():
            curated_eval_types[pt].append(arr)

    curated_train_stats = {
        pt: compute_logit_saturation(np.concatenate(parts))
        for pt, parts in sorted(curated_train_types.items())
    }
    curated_eval_stats = {
        pt: compute_logit_saturation(np.concatenate(parts))
        for pt, parts in sorted(curated_eval_types.items())
    }

    neg_train_parts: list[np.ndarray] = []
    for pt in (
        "source-disjoint-near-topic-negative",
        "compliance-near-requirement-negative",
        "private-unit-cross-negative",
        "non-knowledge-negative",
        "non-knowledge-vs-knowledge-negative",
    ):
        if pt in curated_train_types:
            neg_train_parts.extend(curated_train_types[pt])

    curated_concat = np.concatenate(neg_train_parts) if neg_train_parts else np.array([], dtype=np.float32)
    unseen_concat = np.concatenate(unseen_all_parts) if unseen_all_parts else np.array([], dtype=np.float32)
    unseen_tm_concat = np.concatenate(unseen_tm_parts) if unseen_tm_parts else np.array([], dtype=np.float32)

    curated_same_theme_neg_pool = compute_logit_saturation(curated_concat)
    unseen_all_stats = compute_logit_saturation(unseen_concat)
    unseen_tm_stats = compute_logit_saturation(unseen_tm_concat)

    cur_p50 = curated_same_theme_neg_pool["scoreQuantiles"]["p50"] if curated_same_theme_neg_pool["count"] else 0.0
    exh_p50 = unseen_all_stats["scoreQuantiles"]["p50"] if unseen_all_stats["count"] else 0.0
    cur_fmr95 = float(np.mean(curated_concat >= np.float32(0.95))) if len(curated_concat) else 0.0
    exh_fmr95 = float(np.mean(unseen_concat >= np.float32(0.95))) if len(unseen_concat) else 0.0
    cur_fmr50 = float(np.mean(curated_concat >= np.float32(0.50))) if len(curated_concat) else 0.0
    exh_fmr50 = float(np.mean(unseen_concat >= np.float32(0.50))) if len(unseen_concat) else 0.0

    if exh_fmr95 - cur_fmr95 >= 0.05 or exh_fmr50 - cur_fmr50 >= 0.10:
        verdict = "reading_a_narrow_curated_boundary"
    elif cur_fmr95 >= 0.15 and abs(exh_fmr95 - cur_fmr95) < 0.05:
        verdict = "reading_b_eval_bucket_unrepresentative_or_shared_failure"
    else:
        verdict = "mixed_or_inconclusive"

    return {
        "verdict": verdict,
        "curatedTrainSameThemeMatched": curated_train_stats,
        "curatedTrainSameThemeNegativesCombined": curated_same_theme_neg_pool,
        "curatedEvalSameThemeMatchedInHierNpz": curated_eval_stats,
        "curatedEvalGate34PerTypeBoundaryComposition": per_type_eval,
        "unseenExhaustiveSameThemeNegativesAll": unseen_all_stats,
        "unseenExhaustiveSameThemeNegativesCuratedThemesOnly": unseen_tm_stats,
        "comparisonDeltas": {
            "curatedTrainSameThemeNeg_ge_0_50_share": cur_fmr50,
            "unseenExhaustiveSameThemeNeg_ge_0_50_share": exh_fmr50,
            "delta_ge_0_50": float(exh_fmr50 - cur_fmr50),
            "curatedTrainSameThemeNeg_ge_0_95_share": cur_fmr95,
            "unseenExhaustiveSameThemeNeg_ge_0_95_share": exh_fmr95,
            "delta_ge_0_95": float(exh_fmr95 - cur_fmr95),
            "curatedTrainSameThemeNeg_eq_1_0_share": curated_same_theme_neg_pool["float32ExactOneShare"],
            "unseenExhaustiveSameThemeNeg_eq_1_0_share": unseen_all_stats["float32ExactOneShare"],
            "curatedTrainSameThemeNeg_score_p50": cur_p50,
            "unseenExhaustiveSameThemeNeg_score_p50": exh_p50,
        },
    }, {"v5_gate34_diagnosis": gate34_digest}


def assert_no_text_leak(obj: Any, path: str = "root") -> None:
    """Fail-closed check ensuring zero raw unit text or forbidden keys enter receipts."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_KEYS:
                raise SafetyLeakError(f"Forbidden text field {k} at {path}")
            if k in EXEMPT_NOTE_KEYS:
                continue
            assert_no_text_leak(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            assert_no_text_leak(item, f"{path}[{idx}]")
    elif isinstance(obj, str) and len(obj) > 120:
        raise SafetyLeakError(f"Unexpected long string ({len(obj)} chars) at {path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CPU-only Weft v2 saturation & Reading A/B diagnostics")
    parser.add_argument("--mode", choices=("plan", "run"), default="run")
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--v5-hier-dir", type=Path, default=Path("results/weft-hierarchy-inputs-v5"))
    parser.add_argument("--v5-pairs-dir", type=Path, default=Path("results/weft-training-pairs-fullscale-live-v5"))
    parser.add_argument("--v5-gate34-path", type=Path, default=Path("results/weft-v5-gate34-diagnosis.json"))
    parser.add_argument("--se-corpus-dir", type=Path, default=Path("results/weft-se-corpus-sqa"))
    parser.add_argument("--se-scores-dir", type=Path, default=Path("results/weft-se-scores-sqa"))
    parser.add_argument("--out", type=Path, default=Path("results/weft-v2-saturation-diagnosis/receipt.json"))
    return parser.parse_args(argv)


def run_diagnosis(args: argparse.Namespace) -> dict[str, Any]:
    """Execute full CPU-only diagnostic pipeline and return receipt payload."""
    _ = np.random.default_rng(args.seed)

    required_files = [
        args.v5_pairs_dir / "train.jsonl.gz",
        args.v5_pairs_dir / "eval.jsonl",
        args.v5_gate34_path,
        args.se_corpus_dir / "units.json",
        args.se_corpus_dir / "threads.json",
        args.se_corpus_dir / "splits.json",
        args.se_scores_dir / "pairs.npz",
        args.se_scores_dir / "pairs-receipt.json",
    ]
    for prof in V5_PROFILES:
        required_files.extend(
            [
                args.v5_hier_dir / f"{prof}-units.json",
                args.v5_hier_dir / f"{prof}-threads.json",
                args.v5_hier_dir / f"{prof}-pairs.npz",
            ]
        )

    for req in required_files:
        if not req.is_file():
            raise MissingInputError(f"Required input file missing: {req}")

    if args.mode == "plan":
        return {
            "kind": "weft-v2-saturation-diagnosis-plan",
            "mode": "plan",
            "seed": args.seed,
            "cudaVisibleDevices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "v5Profiles": list(V5_PROFILES),
            "inputsVerifiedCount": len(required_files),
            "outPath": str(args.out),
        }

    curated_records, all_digests = index_curated_v5_pairs(args.v5_pairs_dir)

    v5_profile_reports: dict[str, Any] = {}
    v5_raw: dict[str, dict[str, Any]] = {}
    v5_scores_all: list[np.ndarray] = []
    v5_is_pos_all: list[np.ndarray] = []

    for prof in V5_PROFILES:
        rep, prof_digests, raw = analyze_v5_profile(prof, args.v5_hier_dir, curated_records)
        v5_profile_reports[prof] = rep
        v5_raw[prof] = raw
        all_digests.update(prof_digests)
        v5_scores_all.append(raw["scores"])
        v5_is_pos_all.append(raw["is_pos"])

    v5_combined_summary = summarize_split(np.concatenate(v5_scores_all), np.concatenate(v5_is_pos_all))
    reading_ab, gate_digests = build_reading_ab_summary(v5_raw, args.v5_gate34_path)
    all_digests.update(gate_digests)

    se_report, se_digests = analyze_se_corpus(args.se_corpus_dir, args.se_scores_dir)
    all_digests.update(se_digests)

    payload: dict[str, Any] = {
        "kind": "weft-v2-saturation-diagnosis",
        "seed": args.seed,
        "cpuOnly": True,
        "symmetrizedMeanSigmoidNote": (
            "pair scores in pairs.npz are float32 0.5*(sigmoid(logit_ab)+sigmoid(logit_ba)); "
            "implied logits invert clip(p, 1e-7, 1-1e-7) and float32 half-ULP (1-5.96e-8 -> logit 16.6355)"
        ),
        "inputSha256s": dict(sorted(all_digests.items())),
        "v5": {
            "combined": v5_combined_summary,
            "perProfile": v5_profile_reports,
        },
        "readingAB": reading_ab,
        "se": se_report,
    }
    assert_no_text_leak(payload)
    payload_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["payloadSha256"] = hashlib.sha256(payload_bytes).hexdigest()
    return payload


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = run_diagnosis(args)
        if args.mode == "plan":
            print(json.dumps(result, indent=2))
            return 0
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = args.out.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        tmp_path.replace(args.out)
        print(
            json.dumps(
                {
                    "status": "ok",
                    "out": str(args.out),
                    "payloadSha256": result["payloadSha256"],
                    "v5TotalPairs": result["v5"]["combined"]["decomposition"]["totalPairs"],
                    "seTotalPairs": result["se"]["splits"]["all"]["decomposition"]["totalPairs"],
                    "readingABVerdict": result["readingAB"]["verdict"],
                }
            )
        )
        return 0
    except DiagnosisError as exc:
        print(json.dumps({"error": exc.code, "detail": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
