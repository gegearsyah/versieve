#!/usr/bin/env python3
"""Paired bootstrap and Holm-Bonferroni statistics for Stack Exchange LoRA arms.

CPU-only, read-only over downstream benchmark directories, and zero raw text in
the emitted JSON receipt or stdout.

Auto-discovers completed canonical `{model}-{arm}` directories under --bench-dir
(requiring both predictions.jsonl and benchmark-receipt.json covering all eval
questions), verifies exact per-question Token-F1 parity against each arm's
benchmark-receipt.json within --max-f1-diff (default 1e-5), and computes:
  - Per-arm Token-F1 mean, standard error, exact-match rate, and 10,000-resample
    bootstrap 95% CIs (seed=20261203)
  - Within-model pairwise arm contrasts (mean delta, paired Cohen's d_z,
    10,000-resample paired bootstrap 95% CI, two-sided Rademacher sign-flip
    permutation p-value, and Holm-Bonferroni adjusted p-values per-model and
    across all within-model tests)
  - Cross-model matched-arm comparisons (e.g., lfm3 vs qwen15 on shared arms)
  - Stratified breakdowns by thread unit count (n<=2 vs n=3..4 vs n>=5),
    question type, answer count, and theme eval volume.

Fail-closed: missing benchmark/question/thread files, zero completed arms,
invalid configuration, duplicate/unknown prediction IDs, or F1 parity mismatch
exceeding --max-f1-diff raises a typed WeftLoraStatsError, prints JSON error
to stderr, writes nothing, and exits with code 2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

DEFAULT_BENCH_DIR = "results/weft-se-bench-sqa"
DEFAULT_EVAL_QUESTIONS = "results/weft-se-evalq-sqa/eval-questions.jsonl"
DEFAULT_THREADS_JSON = "results/weft-se-corpus-sqa/threads.json"
DEFAULT_OUT = "results/weft-v2-ring-lora-stats/receipt.json"
DEFAULT_MODELS = ("qwen15", "lfm3")
DEFAULT_ARMS = ("ring-center", "ring-edge", "weft", "theme-control", "random")
DEFAULT_RESAMPLES = 10_000
DEFAULT_SEED = 20261203
DEFAULT_MAX_F1_DIFF = 1e-5
BOOTSTRAP_BATCH_SIZE = 1000


# ---------------------------------------------------------------------------
# Typed fail-closed errors
# ---------------------------------------------------------------------------

class WeftLoraStatsError(Exception):
    code = "WEFT_LORA_STATS_ERROR"

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class BenchDirMissing(WeftLoraStatsError):
    code = "WEFT_LORA_STATS_BENCH_DIR_MISSING"


class EvalQuestionsMissing(WeftLoraStatsError):
    code = "WEFT_LORA_STATS_EVAL_QUESTIONS_MISSING"


class ThreadsMissing(WeftLoraStatsError):
    code = "WEFT_LORA_STATS_THREADS_MISSING"


class InputUnreadable(WeftLoraStatsError):
    code = "WEFT_LORA_STATS_INPUT_UNREADABLE"


class NoCompletedArms(WeftLoraStatsError):
    code = "WEFT_LORA_STATS_NO_COMPLETED_ARMS"


class ReceiptMismatch(WeftLoraStatsError):
    code = "WEFT_LORA_STATS_RECEIPT_MISMATCH"


class InvalidConfig(WeftLoraStatsError):
    code = "WEFT_LORA_STATS_INVALID_CONFIG"


# ---------------------------------------------------------------------------
# IO & hashing helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def load_jsonl(path: Path) -> list[dict]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise InputUnreadable(f"{path} is unreadable: {exc}")
    rows = []
    for idx, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise InputUnreadable(f"{path}:{idx} malformed JSON: {exc}")
        if not isinstance(row, dict):
            raise InputUnreadable(f"{path}:{idx} expected JSON object")
        rows.append(row)
    return rows


def load_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InputUnreadable(f"{path} is unreadable JSON: {exc}")
    if not isinstance(data, dict):
        raise InputUnreadable(f"{path} expected JSON object")
    return data


# ---------------------------------------------------------------------------
# Exact Token-F1 / Exact-Match matching scripts/run-weft-se-benchmark.py
# ---------------------------------------------------------------------------

def normalize_tokens(text: str) -> list[str]:
    lowered = str(text or "").lower()
    stripped = "".join(
        ch for ch in lowered if not unicodedata.category(ch).startswith("P")
    )
    return stripped.split()


def token_f1(prediction: str, expected: str) -> float:
    pred = normalize_tokens(prediction)
    ref = normalize_tokens(expected)
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0
    counts = Counter(ref)
    overlap = 0
    for tok in pred:
        if counts[tok] > 0:
            counts[tok] -= 1
            overlap += 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(ref)
    return 2.0 * precision * recall / (precision + recall)


def exact_match(prediction: str, expected: str) -> bool:
    return normalize_tokens(prediction) == normalize_tokens(expected)


# ---------------------------------------------------------------------------
# Non-text closed stratum extractors
# ---------------------------------------------------------------------------

def classify_question_type(question_text: str) -> str:
    title = (question_text or "").splitlines()[0].strip().lower()
    words = re.findall(r"[a-z]+", title)
    if not words:
        return "topic_or_declarative"
    w0 = words[0]
    prefix_words = set(words[:6])
    if w0 == "how" or "how to" in title[:25]:
        return "how_to_procedural"
    if w0 in ("why", "what", "which", "difference", "when", "where"):
        return "explanatory_conceptual"
    if w0 in ("is", "are", "can", "could", "should", "do", "does", "will", "would", "has", "have"):
        return "verification_yes_no"
    if (
        w0 in ("unable", "error", "exception", "failed", "failing", "not", "getting",
               "issue", "problem", "fix", "cannot", "cant")
        or bool(prefix_words & {"error", "exception", "failed", "unable", "issue", "timeout"})
    ):
        return "troubleshooting_error"
    return "topic_or_declarative"


def bucket_thread_unit_count(unit_count: int) -> str:
    if unit_count <= 2:
        return "n_le_2"
    if unit_count <= 4:
        return "n_3_to_4"
    return "n_ge_5"


def bucket_answer_count(answer_count: int) -> str:
    if answer_count <= 1:
        return "single_answer_1"
    return "multi_answer_ge_2"


def bucket_theme_eval_volume(theme_count: int) -> str:
    if theme_count >= 20:
        return "high_volume_theme_ge_20"
    if theme_count >= 8:
        return "mid_volume_theme_8_to_19"
    return "tail_volume_theme_lt_8"


# ---------------------------------------------------------------------------
# Statistical inference helpers (deterministic & vectorized)
# ---------------------------------------------------------------------------

def deterministic_subseed(base_seed: int, *parts: str) -> int:
    payload = "|".join([str(base_seed), *parts]).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little")


def bootstrap_mean_ci(
    values: np.ndarray,
    resamples: int,
    seed: int,
) -> tuple[float, float, float]:
    n = int(values.shape[0])
    if n == 0:
        return 0.0, 0.0, 0.0
    std_err = float(np.std(values, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    rng = np.random.default_rng(seed)
    boot_means = np.empty(resamples, dtype=np.float64)
    pos = 0
    while pos < resamples:
        batch = min(BOOTSTRAP_BATCH_SIZE, resamples - pos)
        idx = rng.integers(0, n, size=(batch, n))
        boot_means[pos:pos + batch] = values[idx].mean(axis=1)
        pos += batch
    low, high = np.percentile(boot_means, [2.5, 97.5])
    return float(low), float(high), std_err


def paired_contrast_stats(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    resamples: int,
    seed: int,
) -> dict:
    """Compute paired bootstrap CI and two-sided sign-flip permutation p-value."""
    n = int(scores_a.shape[0])
    if n == 0 or scores_a.shape != scores_b.shape:
        raise InvalidConfig("paired arrays must have identical non-zero length")

    diff = scores_a - scores_b
    mean_a = float(np.mean(scores_a))
    mean_b = float(np.mean(scores_b))
    obs_delta = float(np.mean(diff))
    rel_gain_pct = ((obs_delta / mean_b) * 100.0) if abs(mean_b) > 1e-12 else None

    std_delta = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    se_delta = std_delta / math.sqrt(n) if n > 1 else 0.0
    cohens_dz = (obs_delta / std_delta) if std_delta > 1e-12 else 0.0
    paired_z = (obs_delta / se_delta) if se_delta > 1e-12 else 0.0

    rng_boot = np.random.default_rng(seed)
    boot_deltas = np.empty(resamples, dtype=np.float64)
    pos = 0
    while pos < resamples:
        batch = min(BOOTSTRAP_BATCH_SIZE, resamples - pos)
        idx = rng_boot.integers(0, n, size=(batch, n))
        boot_deltas[pos:pos + batch] = diff[idx].mean(axis=1)
        pos += batch
    ci_low, ci_high = np.percentile(boot_deltas, [2.5, 97.5])
    prob_gt_0 = float(np.mean(boot_deltas > 0.0))

    # Two-sided Rademacher sign-flip randomization test for paired differences.
    # Under H0 (exchangeable pair differences), flipping signs preserves null
    # distribution of sample mean; min achievable p-value is 1 / (resamples + 1).
    rng_perm = np.random.default_rng(seed ^ 0x9E3779B97F4A7C15)
    abs_obs = abs(obs_delta)
    extreme_count = 0
    pos = 0
    while pos < resamples:
        batch = min(BOOTSTRAP_BATCH_SIZE, resamples - pos)
        signs = rng_perm.choice((-1.0, 1.0), size=(batch, n))
        perm_means = (signs * diff).mean(axis=1)
        extreme_count += int(np.sum(np.abs(perm_means) >= abs_obs - 1e-12))
        pos += batch
    perm_p = float((1 + extreme_count) / (resamples + 1))

    return {
        "n": n,
        "meanA": round(mean_a, 6),
        "meanB": round(mean_b, 6),
        "meanDelta": round(obs_delta, 6),
        "relativeGainPct": round(rel_gain_pct, 4) if rel_gain_pct is not None else None,
        "stdDelta": round(std_delta, 6),
        "stdErrorDelta": round(se_delta, 6),
        "cohensDz": round(cohens_dz, 6),
        "pairedZStat": round(paired_z, 4),
        "boot95CiLow": round(float(ci_low), 6),
        "boot95CiHigh": round(float(ci_high), 6),
        "bootProbDeltaGt0": round(prob_gt_0, 6),
        "permTwoSidedPValue": round(perm_p, 8),
    }


def apply_holm_bonferroni(records: list[dict], raw_key: str, out_key: str) -> None:
    """Apply step-down Holm-Bonferroni adjustment in-place on a list of dicts."""
    m = len(records)
    if m == 0:
        return
    indexed = sorted(enumerate(records), key=lambda item: float(item[1][raw_key]))
    running_max = 0.0
    for rank_idx, (orig_idx, rec) in enumerate(indexed):
        factor = m - rank_idx
        adjusted = min(1.0, float(rec[raw_key]) * factor)
        running_max = max(running_max, adjusted)
        records[orig_idx][out_key] = round(running_max, 8)


# ---------------------------------------------------------------------------
# Loading, validation, and discovery
# ---------------------------------------------------------------------------

def load_eval_metadata(
    eval_questions_path: Path,
    threads_path: Path,
) -> tuple[list[dict], str, str]:
    if not eval_questions_path.is_file():
        raise EvalQuestionsMissing(f"eval-questions missing: {eval_questions_path}")
    if not threads_path.is_file():
        raise ThreadsMissing(f"threads.json missing: {threads_path}")

    eq_rows = load_jsonl(eval_questions_path)
    if not eq_rows:
        raise EvalQuestionsMissing(f"eval-questions is empty: {eval_questions_path}")

    threads = load_json(threads_path)
    theme_counts = Counter(str(r.get("theme", "")) for r in eq_rows)

    records: list[dict] = []
    seen_ids: set[str] = set()
    for row in eq_rows:
        qid = str(row.get("id", "")).strip()
        if not qid:
            raise InputUnreadable(f"{eval_questions_path}: question row missing 'id'")
        if qid in seen_ids:
            raise InputUnreadable(f"{eval_questions_path}: duplicate question id {qid!r}")
        seen_ids.add(qid)

        tkey = str(row.get("threadKey", "")).strip()
        thread = threads.get(tkey)
        if not isinstance(thread, dict):
            raise InputUnreadable(
                f"{threads_path}: missing thread metadata for threadKey {tkey!r}"
            )
        unit_count = len(thread.get("unitKeys", []))
        answer_count = int(thread.get("answerCount", 0))
        theme = str(row.get("theme", ""))
        records.append({
            "id": qid,
            "expectedAnswer": str(row.get("expectedAnswer", "")),
            "theme": theme,
            "threadUnitCount": unit_count,
            "answerCount": answer_count,
            "strata": {
                "threadUnitCountBucket": bucket_thread_unit_count(unit_count),
                "questionType": classify_question_type(str(row.get("question", ""))),
                "answerCountBucket": bucket_answer_count(answer_count),
                "themeEvalVolumeBucket": bucket_theme_eval_volume(theme_counts[theme]),
            },
        })

    return records, sha256_file(eval_questions_path), sha256_file(threads_path)


def discover_arms(
    bench_dir: Path,
    eval_records: list[dict],
    models: tuple[str, ...],
    arms: tuple[str, ...],
    max_f1_diff: float,
) -> tuple[dict[tuple[str, str], dict], list[dict], list[dict]]:
    if not bench_dir.is_dir():
        raise BenchDirMissing(f"bench dir missing: {bench_dir}")

    expected_ids = [r["id"] for r in eval_records]
    expected_by_id = {r["id"]: r["expectedAnswer"] for r in eval_records}
    expected_set = set(expected_ids)

    canonical_map = {f"{m}-{a}": (m, a) for m in models for a in arms}
    completed: dict[tuple[str, str], dict] = {}
    pending_incomplete: list[dict] = []
    ignored_dirs: list[dict] = []

    for child in sorted(bench_dir.iterdir(), key=lambda p: p.name):
        if not child.is_dir():
            continue
        name = child.name
        if name not in canonical_map:
            ignored_dirs.append({"dirName": name, "reason": "non_canonical_or_superseded"})
            continue

        model, arm = canonical_map[name]
        pred_path = child / "predictions.jsonl"
        rec_path = child / "benchmark-receipt.json"
        if not (pred_path.is_file() and rec_path.is_file()):
            pred_count = 0
            if pred_path.is_file():
                pred_count = sum(
                    1 for line in pred_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                )
            pending_incomplete.append({
                "dirName": name,
                "model": model,
                "arm": arm,
                "hasPredictions": pred_path.is_file(),
                "hasReceipt": rec_path.is_file(),
                "predictionRowCount": pred_count,
            })
            continue

        receipt = load_json(rec_path)
        preds = load_jsonl(pred_path)
        pred_by_id: dict[str, str] = {}
        for row in preds:
            pid = str(row.get("id", "")).strip()
            if pid not in expected_set:
                raise ReceiptMismatch(
                    f"{pred_path}: unknown question id {pid!r} absent from eval-questions"
                )
            if pid in pred_by_id:
                raise ReceiptMismatch(f"{pred_path}: duplicate prediction id {pid!r}")
            pred_by_id[pid] = str(row.get("prediction", ""))

        if len(pred_by_id) != len(expected_ids):
            pending_incomplete.append({
                "dirName": name,
                "model": model,
                "arm": arm,
                "hasPredictions": True,
                "hasReceipt": True,
                "predictionRowCount": len(pred_by_id),
                "expectedQuestionCount": len(expected_ids),
                "reason": "incomplete_question_count",
            })
            continue

        f1_arr = np.array(
            [token_f1(pred_by_id[qid], expected_by_id[qid]) for qid in expected_ids],
            dtype=np.float64,
        )
        em_arr = np.array(
            [1.0 if exact_match(pred_by_id[qid], expected_by_id[qid]) else 0.0 for qid in expected_ids],
            dtype=np.float64,
        )

        calc_mean = round(float(np.mean(f1_arr)), 6)
        rec_mean = receipt.get("meanTokenF1")
        if rec_mean is None:
            raise ReceiptMismatch(f"{rec_path}: missing 'meanTokenF1'")
        f1_diff = abs(calc_mean - float(rec_mean))
        if f1_diff > max_f1_diff:
            raise ReceiptMismatch(
                f"{name}: computed meanTokenF1={calc_mean} differs from receipt "
                f"meanTokenF1={rec_mean} by {f1_diff:.8f} > {max_f1_diff}"
            )

        rec_count = receipt.get("questionCount")
        if rec_count != len(expected_ids):
            raise ReceiptMismatch(
                f"{name}: receipt questionCount={rec_count} != eval count {len(expected_ids)}"
            )

        completed[(model, arm)] = {
            "dirName": name,
            "model": model,
            "arm": arm,
            "f1": f1_arr,
            "em": em_arr,
            "receiptMeanTokenF1": float(rec_mean),
            "calcMeanTokenF1": calc_mean,
            "f1ParityDiff": round(f1_diff, 9),
            "predictionsSha256": sha256_file(pred_path),
            "receiptSha256": sha256_file(rec_path),
        }

    if not completed:
        raise NoCompletedArms(f"no completed canonical arms found in {bench_dir}")

    return completed, pending_incomplete, ignored_dirs


# ---------------------------------------------------------------------------
# Analysis pipeline
# ---------------------------------------------------------------------------

def build_pairwise_list(
    completed: dict[tuple[str, str], dict],
    models: tuple[str, ...],
    arms_priority: tuple[str, ...],
    indices: np.ndarray | None,
    resamples: int,
    seed: int,
    stratum_tag: str,
) -> list[dict]:
    results: list[dict] = []
    for model in models:
        avail_arms = [a for a in arms_priority if (model, a) in completed]
        for i in range(len(avail_arms)):
            for j in range(i + 1, len(avail_arms)):
                arm_a, arm_b = avail_arms[i], avail_arms[j]
                scores_a = completed[(model, arm_a)]["f1"]
                scores_b = completed[(model, arm_b)]["f1"]
                if indices is not None:
                    scores_a = scores_a[indices]
                    scores_b = scores_b[indices]
                sub_seed = deterministic_subseed(seed, stratum_tag, model, arm_a, arm_b)
                stats = paired_contrast_stats(scores_a, scores_b, resamples, sub_seed)
                results.append({
                    "model": model,
                    "armA": arm_a,
                    "armB": arm_b,
                    "contrastName": f"{model}: {arm_a} - {arm_b}",
                    **stats,
                })
    return results


def run_analysis(args) -> dict:
    started = time.perf_counter()
    if args.resamples < 100:
        raise InvalidConfig(f"--resamples must be >= 100, got {args.resamples}")
    if args.max_f1_diff < 0:
        raise InvalidConfig(f"--max-f1-diff must be >= 0, got {args.max_f1_diff}")

    models = tuple(m.strip() for m in args.models.split(",") if m.strip())
    arms_priority = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    if not models or not arms_priority:
        raise InvalidConfig("--models and --arms must be non-empty")

    bench_dir = Path(args.bench_dir)
    eval_path = Path(args.eval_questions)
    threads_path = Path(args.threads_json)

    eval_records, eval_sha, threads_sha = load_eval_metadata(eval_path, threads_path)
    completed, pending_incomplete, ignored_dirs = discover_arms(
        bench_dir=bench_dir,
        eval_records=eval_records,
        models=models,
        arms=arms_priority,
        max_f1_diff=args.max_f1_diff,
    )

    # Per-arm summary on full eval set
    arm_summaries = []
    for model in models:
        for arm in arms_priority:
            if (model, arm) not in completed:
                continue
            entry = completed[(model, arm)]
            sub_seed = deterministic_subseed(args.seed, "arm_ci", model, arm)
            ci_low, ci_high, std_err = bootstrap_mean_ci(entry["f1"], args.resamples, sub_seed)
            arm_summaries.append({
                "dirName": entry["dirName"],
                "model": model,
                "arm": arm,
                "questionCount": int(entry["f1"].shape[0]),
                "meanTokenF1": entry["calcMeanTokenF1"],
                "receiptMeanTokenF1": entry["receiptMeanTokenF1"],
                "f1ParityDiff": entry["f1ParityDiff"],
                "exactMatchRate": round(float(np.mean(entry["em"])), 6),
                "stdError": round(std_err, 6),
                "boot95CiLow": round(ci_low, 6),
                "boot95CiHigh": round(ci_high, 6),
                "predictionsSha256": entry["predictionsSha256"],
                "receiptSha256": entry["receiptSha256"],
            })

    # Overall within-model pairwise contrasts + Holm-Bonferroni (global & per-model)
    within_model = build_pairwise_list(
        completed=completed,
        models=models,
        arms_priority=arms_priority,
        indices=None,
        resamples=args.resamples,
        seed=args.seed,
        stratum_tag="overall",
    )
    apply_holm_bonferroni(within_model, "permTwoSidedPValue", "pHolmAllWithinModel")
    for model in models:
        sub_list = [r for r in within_model if r["model"] == model]
        apply_holm_bonferroni(sub_list, "permTwoSidedPValue", "pHolmPerModel")
    for r in within_model:
        r["significantAt05HolmAll"] = bool(r["pHolmAllWithinModel"] < 0.05)
        r["significantAt05HolmPerModel"] = bool(r["pHolmPerModel"] < 0.05)

    # Cross-model matched-arm contrasts (e.g., lfm3 - qwen15 on shared arms)
    cross_model = []
    if len(models) >= 2:
        for i in range(len(models)):
            for j in range(i + 1, len(models)):
                m_high, m_low = models[j], models[i]  # default order: second minus first (lfm3 - qwen15)
                for arm in arms_priority:
                    if (m_high, arm) in completed and (m_low, arm) in completed:
                        sub_seed = deterministic_subseed(args.seed, "cross_model", m_high, m_low, arm)
                        stats = paired_contrast_stats(
                            completed[(m_high, arm)]["f1"],
                            completed[(m_low, arm)]["f1"],
                            args.resamples,
                            sub_seed,
                        )
                        cross_model.append({
                            "modelA": m_high,
                            "modelB": m_low,
                            "arm": arm,
                            "contrastName": f"{m_high} - {m_low} ({arm})",
                            **stats,
                        })
        apply_holm_bonferroni(cross_model, "permTwoSidedPValue", "pHolmCrossModel")
        for r in cross_model:
            r["significantAt05Holm"] = bool(r["pHolmCrossModel"] < 0.05)

    # Stratified breakdowns across the 4 structural dimensions
    stratum_dimensions = (
        ("threadUnitCountBucket", ("n_le_2", "n_3_to_4", "n_ge_5")),
        ("questionType", (
            "how_to_procedural",
            "explanatory_conceptual",
            "verification_yes_no",
            "troubleshooting_error",
            "topic_or_declarative",
        )),
        ("answerCountBucket", ("single_answer_1", "multi_answer_ge_2")),
        ("themeEvalVolumeBucket", (
            "high_volume_theme_ge_20",
            "mid_volume_theme_8_to_19",
            "tail_volume_theme_lt_8",
        )),
    )

    stratified_breakdowns: dict[str, dict] = {}
    for dim_name, bucket_order in stratum_dimensions:
        bucket_indices: dict[str, np.ndarray] = {}
        for bname in bucket_order:
            idxs = [idx for idx, rec in enumerate(eval_records) if rec["strata"][dim_name] == bname]
            if idxs:
                bucket_indices[bname] = np.array(idxs, dtype=np.int64)

        strata_summary = {b: int(arr.shape[0]) for b, arr in bucket_indices.items()}
        per_arm_means: dict[str, dict] = {}
        dim_comparisons: list[dict] = []

        for bname, arr in bucket_indices.items():
            arm_dict: dict[str, dict] = {}
            for model in models:
                for arm in arms_priority:
                    if (model, arm) not in completed:
                        continue
                    entry = completed[(model, arm)]
                    sub_f1 = entry["f1"][arr]
                    sub_em = entry["em"][arr]
                    arm_dict[entry["dirName"]] = {
                        "n": int(arr.shape[0]),
                        "meanTokenF1": round(float(np.mean(sub_f1)), 6),
                        "exactMatchRate": round(float(np.mean(sub_em)), 6),
                    }
            per_arm_means[bname] = arm_dict

            comps = build_pairwise_list(
                completed=completed,
                models=models,
                arms_priority=arms_priority,
                indices=arr,
                resamples=args.resamples,
                seed=args.seed,
                stratum_tag=f"{dim_name}:{bname}",
            )
            for c in comps:
                c["stratum"] = bname
                dim_comparisons.append(c)

        apply_holm_bonferroni(dim_comparisons, "permTwoSidedPValue", "pHolmWithinDimension")
        for c in dim_comparisons:
            c["significantAt05HolmDimension"] = bool(c["pHolmWithinDimension"] < 0.05)

        stratified_breakdowns[dim_name] = {
            "strataSummary": strata_summary,
            "perArmMeans": per_arm_means,
            "withinModelComparisons": dim_comparisons,
        }

    elapsed = round(time.perf_counter() - started, 3)
    return {
        "kind": "weft-v2-ring-lora-stats-v1",
        "seed": args.seed,
        "resamples": args.resamples,
        "maxF1DiffThreshold": args.max_f1_diff,
        "inputs": {
            "benchDir": str(bench_dir),
            "evalQuestions": str(eval_path),
            "evalQuestionsSha256": eval_sha,
            "evalQuestionCount": len(eval_records),
            "threadsJson": str(threads_path),
            "threadsJsonSha256": threads_sha,
        },
        "armOrderPriority": list(arms_priority),
        "discoveredArms": arm_summaries,
        "pendingOrIncompleteArms": pending_incomplete,
        "ignoredDirectories": ignored_dirs,
        "withinModelComparisons": within_model,
        "crossModelMatchedArmComparisons": cross_model,
        "stratifiedBreakdowns": stratified_breakdowns,
        "runtime": {
            "elapsedSec": elapsed,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cudaVisibleDevices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "ompNumThreads": os.environ.get("OMP_NUM_THREADS"),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Paired bootstrap & Holm-Bonferroni stats for SE LoRA arms (CPU-only)."
    )
    parser.add_argument("--bench-dir", default=DEFAULT_BENCH_DIR)
    parser.add_argument("--eval-questions", default=DEFAULT_EVAL_QUESTIONS)
    parser.add_argument("--threads-json", default=DEFAULT_THREADS_JSON)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS))
    parser.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    parser.add_argument("--max-f1-diff", type=float, default=DEFAULT_MAX_F1_DIFF)
    args = parser.parse_args(argv)

    try:
        receipt = run_analysis(args)
        out_path = Path(args.out)
        write_json(out_path, receipt)
        summary = {
            "kind": receipt["kind"],
            "out": str(out_path),
            "discoveredArmCount": len(receipt["discoveredArms"]),
            "withinModelComparisonCount": len(receipt["withinModelComparisons"]),
            "pendingIncompleteCount": len(receipt["pendingOrIncompleteArms"]),
            "elapsedSec": receipt["runtime"]["elapsedSec"],
        }
        print(json.dumps(summary, sort_keys=True))
        return 0
    except WeftLoraStatsError as exc:
        print(json.dumps({"error": exc.code, "detail": exc.detail}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
