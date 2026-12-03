#!/usr/bin/env python3
"""Train the Weft v2 multi-domain generalist specialist over cached frozen MiniLM features.

Drop-in compatible with `scripts/export-weft-quantized.py` (`<30 MB` int4 ONNX) and
`scripts/evaluate-weft-v5-gates.py` via identical `WeftSpecialist` architecture and
`model.pt` / `tokenizer/` / `manifest.json` layout.

Key v2 upgrades over `train-weft-specialist.py`:
1. Unique-text frozen `all-MiniLM-L6-v2` packed fp16 feature cache (`--cache-dir`),
   skipping redundant base-encoder passes across epochs and ablations.
2. Fail-closed held-out leakage guard across all 4 benchmark eval files.
3. Domain-balanced & ring-stratified sampling across `live-v5`, `se-sqa`, `enron-edrm`,
   and `ubuntu-irc`.
4. Decoupled anti-saturation BCE + Concentric Ring Margin (`ring 0 > ring 1/2 > ring 3`)
   + CrossCLR + Evidence KL + same-label Frozen-MiniLM Ranking Preservation loss.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import platform
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
TRAINER_PATH = ROOT / "scripts" / "train-weft-specialist.py"
DEFAULT_BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

DEFAULT_V5_TRAIN = ROOT / "results" / "weft-training-pairs-fullscale-live-v5" / "train.jsonl.gz"
DEFAULT_DIET_TRAIN = Path("D:/weft-v2-corpora/weft-v2-ring-diet/train.jsonl")
DEFAULT_HELDOUT_FILES = (
    ROOT / "results" / "weft-training-pairs-fullscale-live-v5" / "heldout-eval.jsonl",
    ROOT / "results" / "weft-se-pairs-crosstheme-sqa" / "eval.jsonl",
    Path("D:/weft-v2-corpora/ubuntu-irc/heldout_test_eval.jsonl"),
    Path("D:/weft-v2-corpora/swe-bench-lite/test_eval_pairs.jsonl"),
)
DEFAULT_VAL_FILES = (
    ("synthetic-v5", ROOT / "results" / "weft-training-pairs-fullscale-live-v5" / "eval.jsonl"),
    ("ring-diet", Path("D:/weft-v2-corpora/weft-v2-ring-diet/eval.jsonl")),
)
DEFAULT_CACHE_DIR = Path("D:/weft-v2-corpora/minilm-cache")
DEFAULT_OUT_MODEL_DIR = ROOT / "models" / "weft-v2-generalist"
DEFAULT_RECEIPT = ROOT / "results" / "weft-v2-generalist-training" / "receipt.json"
FORBIDDEN_KEYS = {"text", "textA", "textB", "textPreview"}


class GeneralistTrainError(Exception):
    """Base typed error for fail-closed CLI behavior."""

    code = "WEFT_V2_TRAIN_ERROR"


class InputMissingError(GeneralistTrainError):
    code = "INPUT_MISSING"


class CorruptDataError(GeneralistTrainError):
    code = "CORRUPT_DATA"


class DataLeakageError(GeneralistTrainError):
    code = "DATA_LEAKAGE_DETECTED"


class RuntimeUnavailableError(GeneralistTrainError):
    code = "RUNTIME_UNAVAILABLE"


class CheckpointCompatError(GeneralistTrainError):
    code = "CHECKPOINT_COMPAT_ERROR"


class SafetyLeakError(GeneralistTrainError):
    code = "SAFETY_LEAK"


def sha256_file(path: Path) -> str:
    """Compute streaming SHA-256 hex digest of a file."""
    if not path.is_file():
        raise InputMissingError(f"Required file missing: {path}")
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def text_digest(text: str) -> str:
    """Canonical 16-hex prefix SHA-256 for deduplication and leak checks."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load_trainer_module(path: Path = TRAINER_PATH) -> Any:
    """Load scripts/train-weft-specialist.py without duplicating build_model/losses."""
    if not path.is_file():
        raise InputMissingError(f"Canonical trainer script missing: {path}")
    spec = importlib.util.spec_from_file_location("weft_trainer", path)
    if spec is None or spec.loader is None:
        raise CorruptDataError(f"Failed loading module spec: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _infer_domain_and_ring(row: dict[str, Any], default_domain: str) -> tuple[str, int]:
    """Normalize domain name and concentric ring tier (0=pos, 1=peer, 2=hard, 3=far)."""
    prov = row.get("provenance", {})
    domain = str(prov.get("source") or default_domain)
    label = str(row["label"])
    if label == "positive":
        return domain, 0
    if "ring" in prov and prov["ring"] is not None:
        ring = int(prov["ring"])
        if ring in (1, 2, 3):
            return domain, ring
    themes = prov.get("themes")
    if isinstance(themes, list) and len(themes) == 2 and str(themes[0]) == str(themes[1]):
        return domain, 2
    return domain, 3


def load_heldout_index(heldout_paths: list[Path]) -> tuple[set[tuple[str, str]], set[str], dict[str, str]]:
    """Collect held-out unordered pair digests and unit text digests for leak checks."""
    pair_hashes: set[tuple[str, str]] = set()
    text_hashes: set[str] = set()
    digests: dict[str, str] = {}
    for path in heldout_paths:
        digests[path.name] = sha256_file(path)
        try:
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    ha = text_digest(str(row["textA"]))
                    hb = text_digest(str(row["textB"]))
                    text_hashes.add(ha)
                    text_hashes.add(hb)
                    pair_hashes.add((min(ha, hb), max(ha, hb)))
        except (OSError, json.JSONDecodeError, KeyError) as exc:
            raise CorruptDataError(f"Malformed heldout file {path}: {exc}") from exc
    return pair_hashes, text_hashes, digests


def load_and_merge_pairs(
    source_specs: list[tuple[str, Path]],
    heldout_pairs: set[tuple[str, str]],
    heldout_texts: set[str],
    filter_heldout_texts: bool = True,
    max_pairs: int | None = None,
    filter_heldout_pairs: bool = False,
    exclude_domains: frozenset[str] = frozenset(),
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, str]]:
    """Load training pairs across JSONL/JSONL.GZ sources with strict leak checks.

    Training sources keep `filter_heldout_pairs=False` (an exact held-out pair fails
    closed). Validation sources pass True so overlapping rows are dropped and counted.
    """
    merged: list[dict[str, Any]] = []
    source_digests: dict[str, str] = {}
    filtered_text_rows = 0
    filtered_pair_rows = 0
    excluded_rows = 0
    domain_ring_counts: Counter[tuple[str, int]] = Counter()

    per_source_cap = max(1, max_pairs // len(source_specs)) if max_pairs is not None else None
    for default_domain, path in source_specs:
        source_digests[f"{default_domain}:{path.name}"] = sha256_file(path)
        opener = gzip.open if path.suffix == ".gz" else open
        src_count = 0
        try:
            with opener(path, "rt", encoding="utf-8") as fh:
                for lineno, line in enumerate(fh, 1):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    t_a = str(row["textA"])
                    t_b = str(row["textB"])
                    ha = text_digest(t_a)
                    hb = text_digest(t_b)
                    if (min(ha, hb), max(ha, hb)) in heldout_pairs:
                        if filter_heldout_pairs:
                            filtered_pair_rows += 1
                            continue
                        raise DataLeakageError(
                            f"Training pair overlaps held-out eval pair at {path.name}:{lineno}"
                        )
                    if ha in heldout_texts or hb in heldout_texts:
                        if filter_heldout_texts:
                            filtered_text_rows += 1
                            continue
                        raise DataLeakageError(
                            f"Training unit text overlaps held-out eval text at {path.name}:{lineno}"
                        )
                    prov = row.get("provenance", {})
                    themes = prov.get("themes")
                    if not isinstance(themes, list) or len(themes) != 2:
                        raise CorruptDataError(f"{path.name}:{lineno} provenance.themes must have 2 entries")
                    domain, ring = _infer_domain_and_ring(row, default_domain)
                    if domain in exclude_domains:
                        excluded_rows += 1
                        continue
                    merged.append(
                        {
                            "anchor": t_a,
                            "candidate": t_b,
                            "label": 1.0 if str(row["label"]) == "positive" else 0.0,
                            "ring": ring,
                            "domain": domain,
                            "anchorTheme": str(themes[0]),
                            "candidateTheme": str(themes[1]),
                        }
                    )
                    domain_ring_counts[(domain, ring)] += 1
                    src_count += 1
                    if per_source_cap is not None and src_count >= per_source_cap:
                        break
        except GeneralistTrainError:
            raise
        except (OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
            raise CorruptDataError(f"Failed parsing {path}: {exc}") from exc

    if not merged:
        raise CorruptDataError("Merged training pair pool is empty after filtering")

    stats = {
        "totalPairs": len(merged),
        "filteredHeldoutTextRows": filtered_text_rows,
        "filteredHeldoutPairRows": filtered_pair_rows,
        "excludedDomainRows": excluded_rows,
        "byDomainAndRing": {f"{d}_ring{r}": c for (d, r), c in sorted(domain_ring_counts.items())},
    }
    return merged, stats, source_digests


def build_or_load_feature_cache(
    unique_texts: list[str],
    base_model: Any,
    tokenizer: Any,
    cache_dir: Path,
    base_model_id: str,
    max_length: int,
    encode_batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    """Encode unique texts once with frozen base into packed fp16 memmap + mean_cos."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    text_hashes = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in unique_texts]
    fp_hash = hashlib.sha256(
        json.dumps(
            {
                "baseModelId": base_model_id,
                "maxLength": max_length,
                "hiddenSize": int(base_model.config.hidden_size),
                "numTexts": len(unique_texts),
                "textHashes": text_hashes,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    meta_path = cache_dir / "meta.json"
    hidden_path = cache_dir / "hidden_fp16.bin"
    offsets_path = cache_dir / "offsets.npy"
    lengths_path = cache_dir / "lengths.npy"
    cos_path = cache_dir / "mean_cos_fp32.npy"

    if (
        meta_path.is_file()
        and hidden_path.is_file()
        and offsets_path.is_file()
        and lengths_path.is_file()
        and cos_path.is_file()
    ):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("fingerprintSha256") == fp_hash:
            return {
                "cacheHit": True,
                "fingerprintSha256": fp_hash,
                "numTexts": int(meta["numTexts"]),
                "totalTokens": int(meta["totalTokens"]),
                "hiddenSize": int(meta["hiddenSize"]),
                "hiddenPath": hidden_path,
                "offsets": np.load(offsets_path),
                "lengths": np.load(lengths_path),
                "meanCos": np.load(cos_path),
            }

    hidden_size = int(base_model.config.hidden_size)
    n_texts = len(unique_texts)
    lengths = np.empty(n_texts, dtype=np.int32)
    mean_cos = np.empty((n_texts, hidden_size), dtype=np.float32)

    tmp_hidden = cache_dir / f"hidden_fp16.tmp-{os.getpid()}"
    base_model.eval()
    total_tokens = 0
    with tmp_hidden.open("wb") as bin_fh, torch.no_grad():
        for start in range(0, n_texts, encode_batch_size):
            batch = unique_texts[start : start + encode_batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc_dev = {k: v.to(device) for k, v in enc.items()}
            if device.type == "cuda":
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    h = base_model(**enc_dev).last_hidden_state
            else:
                h = base_model(**enc_dev).last_hidden_state
            mask_bool = enc_dev["attention_mask"].bool()
            mask_f = mask_bool.unsqueeze(-1).float()
            pooled = (h.float() * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1e-9)
            normed = F.normalize(pooled, p=2, dim=-1).cpu().numpy().astype(np.float32)

            b_len = len(batch)
            mean_cos[start : start + b_len] = normed
            seq_lens = mask_bool.sum(dim=1).cpu().numpy().astype(np.int32)
            h_fp16 = h.half().cpu().numpy()
            for row_i in range(b_len):
                tok_len = int(seq_lens[row_i])
                lengths[start + row_i] = tok_len
                bin_fh.write(np.ascontiguousarray(h_fp16[row_i, :tok_len]).tobytes())
                total_tokens += tok_len
            done = start + b_len
            if n_texts >= 2000 and (done == n_texts or (done // encode_batch_size) % 40 == 0):
                print(f"[cache] encoded {done}/{n_texts} unique texts", file=sys.stderr, flush=True)

    offsets = np.zeros(n_texts + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])

    tmp_hidden.replace(hidden_path)
    np.save(offsets_path, offsets)
    np.save(lengths_path, lengths)
    np.save(cos_path, mean_cos)
    meta = {
        "fingerprintSha256": fp_hash,
        "baseModelId": base_model_id,
        "maxLength": max_length,
        "numTexts": n_texts,
        "totalTokens": int(total_tokens),
        "hiddenSize": hidden_size,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return {
        "cacheHit": False,
        "fingerprintSha256": fp_hash,
        "numTexts": n_texts,
        "totalTokens": int(total_tokens),
        "hiddenSize": hidden_size,
        "hiddenPath": hidden_path,
        "offsets": offsets,
        "lengths": lengths,
        "meanCos": mean_cos,
    }


def gather_cached_batch(
    hidden_mm: np.memmap,
    offsets: np.ndarray,
    lengths: np.ndarray,
    text_indices: np.ndarray,
    hidden_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Slice packed variable-length hidden states into a padded batch tensor."""
    batch_len = len(text_indices)
    max_seq = int(np.max(lengths[text_indices]))
    buf = np.zeros((batch_len, max_seq, hidden_size), dtype=np.float16)
    mask_np = np.zeros((batch_len, max_seq), dtype=bool)
    for row_i, tid in enumerate(text_indices):
        seq_len = int(lengths[tid])
        off = int(offsets[tid])
        buf[row_i, :seq_len] = hidden_mm[off : off + seq_len]
        mask_np[row_i, :seq_len] = True
    h_t = torch.from_numpy(buf).to(device=device, dtype=torch.float32)
    m_t = torch.from_numpy(mask_np).to(device=device)
    return h_t, m_t


def build_domain_balanced_batches(
    pair_domains: list[str],
    pair_rings: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
    steps_per_epoch: int | None = None,
) -> list[np.ndarray]:
    """Build domain-balanced, ring-stratified pair index batches for one epoch."""
    by_dom_ring: dict[str, dict[int, np.ndarray]] = defaultdict(dict)
    dom_buckets: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for idx, (dom, ring) in enumerate(zip(pair_domains, pair_rings.tolist())):
        dom_buckets[dom][ring].append(idx)
    domains = sorted(dom_buckets.keys())
    for dom in domains:
        for ring, idxs in dom_buckets[dom].items():
            by_dom_ring[dom][ring] = np.asarray(idxs, dtype=np.int64)

    n_dom = len(domains)
    per_dom = max(2, batch_size // n_dom)
    if steps_per_epoch is None:
        steps_per_epoch = max(1, len(pair_domains) // (per_dom * n_dom))

    batches: list[np.ndarray] = []
    for _ in range(steps_per_epoch):
        parts: list[np.ndarray] = []
        for dom in domains:
            ring_map = by_dom_ring[dom]
            has_pos = 0 in ring_map
            hard_rings = [r for r in (1, 2) if r in ring_map]
            has_far = 3 in ring_map

            n_pos = max(1, int(round(per_dom * 0.40))) if has_pos else 0
            n_rem = per_dom - n_pos
            if hard_rings and has_far:
                n_hard = max(1, n_rem // 2)
                n_far = max(0, n_rem - n_hard)
            elif hard_rings:
                n_hard, n_far = n_rem, 0
            else:
                n_hard, n_far = 0, n_rem

            if n_pos > 0:
                parts.append(rng.choice(ring_map[0], size=n_pos, replace=len(ring_map[0]) < n_pos))
            if n_hard > 0:
                hard_pool = np.concatenate([ring_map[r] for r in hard_rings])
                parts.append(rng.choice(hard_pool, size=n_hard, replace=len(hard_pool) < n_hard))
            if n_far > 0 and has_far:
                parts.append(rng.choice(ring_map[3], size=n_far, replace=len(ring_map[3]) < n_far))

        batch = np.concatenate(parts)
        rng.shuffle(batch)
        batches.append(batch)
    return batches


def compute_generalist_loss(
    model: Any,
    trainer_mod: Any,
    h_a: torch.Tensor,
    m_a: torch.Tensor,
    h_b: torch.Tensor,
    m_b: torch.Tensor,
    cos_sim: torch.Tensor,
    labels: torch.Tensor,
    rings: torch.Tensor,
    same_theme: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute decoupled anti-saturation + ring-margin + ranking-preservation loss."""
    sal_a = model.evidence(h_a).squeeze(-1).masked_fill(~m_a, -1e9).softmax(dim=-1)
    pooled_a = (h_a * sal_a.unsqueeze(-1)).sum(dim=1)
    theme_a = F.normalize(model.theme(pooled_a), dim=-1)

    sal_b = model.evidence(h_b).squeeze(-1).masked_fill(~m_b, -1e9).softmax(dim=-1)
    pooled_b = (h_b * sal_b.unsqueeze(-1)).sum(dim=1)
    theme_b = F.normalize(model.theme(pooled_b), dim=-1)

    logits_ab = model.link_logits(pooled_a, pooled_b)
    logits_ba = model.link_logits(pooled_b, pooled_a)
    logits = 0.5 * (logits_ab + logits_ba)

    zero = logits.sum() * 0.0

    # 1. Smoothed BCE + logit L2 anti-saturation regularizer
    eps = args.label_smoothing
    smooth_targets = labels * (1.0 - eps) + 0.5 * eps
    link_bce = F.binary_cross_entropy_with_logits(logits, smooth_targets)
    logit_reg = args.logit_l2_weight * logits.pow(2).mean()

    # 2. Concentric Ring Margin: z_pos > z_ring12 + m02 and z_pos > z_ring3 + m03
    pos_mask = rings == 0
    hard_mask = (rings == 1) | (rings == 2)
    far_mask = rings == 3
    ring_margin = zero
    if bool(pos_mask.any()) and bool(hard_mask.any()):
        z_p = logits[pos_mask].unsqueeze(1)
        z_h = logits[hard_mask].unsqueeze(0)
        ring_margin = ring_margin + F.relu(args.ring_margin_hard - (z_p - z_h)).mean()
    if bool(pos_mask.any()) and bool(far_mask.any()):
        z_p = logits[pos_mask].unsqueeze(1)
        z_f = logits[far_mask].unsqueeze(0)
        ring_margin = ring_margin + F.relu(args.ring_margin_far - (z_p - z_f)).mean()

    # 3. CrossCLR theme alignment
    if len(labels) >= 2:
        contrast = trainer_mod.crossclr_loss(
            theme_a,
            theme_b,
            same_theme,
            args.temperature,
            args.hard_negative_top_k,
            args.hub_power,
            args.positive_weight,
        )
    else:
        contrast = zero

    # 4. Token Evidence KL on positive pairs
    pos_rows = labels > 0.5
    if bool(pos_rows.any()):
        ev_loss = trainer_mod.evidence_kl(
            sal_b[pos_rows],
            h_b[pos_rows],
            m_b[pos_rows],
            pooled_a[pos_rows],
        )
    else:
        ev_loss = zero

    # 5. Same-label Frozen-MiniLM Ranking-Preservation Margin (never contradicts pos > neg)
    rank_loss = zero
    if len(labels) >= 2:
        half = len(labels) // 2
        if half > 0:
            cos_1, cos_2 = cos_sim[:half], cos_sim[half : 2 * half]
            z_1, z_2 = logits[:half], logits[half : 2 * half]
            y_1, y_2 = labels[:half], labels[half : 2 * half]
            same_lab = y_1 == y_2
            # Orient so i has higher cosine than j by > margin_gap
            swap = cos_2 > cos_1
            cos_hi = torch.where(swap, cos_2, cos_1)
            cos_lo = torch.where(swap, cos_1, cos_2)
            z_hi = torch.where(swap, z_2, z_1)
            z_lo = torch.where(swap, z_1, z_2)
            active = same_lab & ((cos_hi - cos_lo) > args.backbone_cos_slack)
            if bool(active.any()):
                gap = (cos_hi[active] - cos_lo[active] - args.backbone_cos_slack).detach()
                rank_loss = F.relu(gap - args.backbone_logit_scale * (z_hi[active] - z_lo[active])).mean()

    total = (
        link_bce
        + logit_reg
        + args.ring_margin_weight * ring_margin
        + args.contrastive_weight * contrast
        + args.evidence_weight * ev_loss
        + args.backbone_margin_weight * rank_loss
    )
    metrics = {
        "loss": float(total.detach()),
        "linkBce": float(link_bce.detach()),
        "logitReg": float(logit_reg.detach()),
        "ringMargin": float(ring_margin.detach()),
        "crossclr": float(contrast.detach()),
        "evidence": float(ev_loss.detach()),
        "backboneRank": float(rank_loss.detach()),
    }
    return total, metrics


def _max_f1_sweep(labels: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    """Tie-grouped max-F1 sweep plus step-wise PR-AUC over one labelled score set."""
    n_pos = int(labels.sum())
    out: dict[str, Any] = {"pairs": int(len(labels)), "positives": n_pos}
    if n_pos == 0 or n_pos == len(labels):
        out.update({"f1": None, "precision": None, "recall": None, "threshold": None, "prAuc": None})
        return out
    order = np.argsort(-scores, kind="mergesort")
    y = labels[order]
    s = scores[order]
    ends = np.append(np.where(np.diff(s) != 0)[0], len(s) - 1)
    tp = np.cumsum(y)[ends].astype(np.float64)
    pred = (ends + 1).astype(np.float64)
    fp = pred - tp
    fn = n_pos - tp
    f1 = 2.0 * tp / np.maximum(1.0, 2.0 * tp + fp + fn)
    k = int(np.argmax(f1))
    recalls = tp / n_pos
    precisions = tp / pred
    pr_auc = float(np.sum((recalls - np.concatenate(([0.0], recalls[:-1]))) * precisions))
    out.update(
        {
            "f1": float(f1[k]),
            "precision": float(precisions[k]),
            "recall": float(recalls[k]),
            "threshold": float(s[ends[k]]),
            "prAuc": pr_auc,
        }
    )
    return out


def calibrate_val_threshold(
    model: Any,
    tokenizer: Any,
    val_pairs: list[dict[str, Any]],
    max_length: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    """Score filtered validation pairs with symmetric sigmoid and pick the max-F1 threshold."""
    unique_texts = sorted({p["anchor"] for p in val_pairs} | {p["candidate"] for p in val_pairs})
    idx = {t: i for i, t in enumerate(unique_texts)}
    model.eval()
    chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(unique_texts), batch_size):
            enc = model.encode(tokenizer, unique_texts[start : start + batch_size], max_length, device)
            chunks.append(enc["pooled"].float().cpu())
        pooled = torch.cat(chunks, dim=0)
        ai = torch.tensor([idx[p["anchor"]] for p in val_pairs], dtype=torch.long)
        cj = torch.tensor([idx[p["candidate"]] for p in val_pairs], dtype=torch.long)
        scores_parts: list[np.ndarray] = []
        for start in range(0, len(val_pairs), 4096):
            sl = slice(start, start + 4096)
            pa, pb = pooled[ai[sl]], pooled[cj[sl]]
            fwd = model.link_logits(pa, pb).sigmoid()
            bwd = model.link_logits(pb, pa).sigmoid()
            scores_parts.append((0.5 * (fwd + bwd)).numpy().astype(np.float64))
    scores = np.concatenate(scores_parts)
    labels = np.array([p["label"] > 0.5 for p in val_pairs], dtype=bool)
    domains = np.array([p["domain"] for p in val_pairs])

    overall = _max_f1_sweep(labels, scores)
    per_domain = {d: _max_f1_sweep(labels[domains == d], scores[domains == d]) for d in sorted(set(domains.tolist()))}
    return {
        "thresholdSelection": "max-F1 sweep on held-out-filtered multi-domain validation pairs",
        "valThreshold": overall["threshold"],
        "overall": overall,
        "perDomain": per_domain,
        "scoreSaturation": {
            "eq_1_0": float(np.mean(scores >= 1.0)),
            "ge_0_99": float(np.mean(scores >= 0.99)),
            "negatives_ge_0_95": float(np.mean(scores[~labels] >= 0.95)) if (~labels).any() else None,
        },
    }


def save_compatible_checkpoint(
    model: Any,
    tokenizer: Any,
    out_model_dir: Path,
    base_model_id: str,
    base_digest: str,
    args: argparse.Namespace,
    data_stats: dict[str, Any],
    cache_info: dict[str, Any],
    val_calibration: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Save drop-in model.pt, tokenizer/, and manifest.json compatible with export-weft-quantized.py."""
    out_model_dir.mkdir(parents=True, exist_ok=True)
    tok_dir = out_model_dir / "tokenizer"
    tokenizer.save_pretrained(str(tok_dir))

    if not (tok_dir / "tokenizer.json").is_file() or not (tok_dir / "tokenizer_config.json").is_file():
        raise CheckpointCompatError(f"Tokenizer save missing required JSON files in {tok_dir}")

    model_pt = out_model_dir / "model.pt"
    tmp_pt = out_model_dir / f"model.pt.tmp-{os.getpid()}"
    torch.save(model.state_dict(), tmp_pt)
    tmp_pt.replace(model_pt)
    model_sha = sha256_file(model_pt)

    manifest = {
        "kind": "weft-specialist",
        "schemaVersion": 1,
        "ticket": "W5-v2-generalist",
        "modelSha256": model_sha,
        "baseEncoder": {
            "digest": base_digest,
            "license": "Apache-2.0",
            "modelId": base_model_id,
        },
        "environment": {
            "device": str(args.device),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
        "hyperparameters": {
            "architecture": "MiniLM-L6 encoder + anchor-set pooling + link-logit MLP + theme projection + token evidence head",
            "batchSize": args.batch_size,
            "epochs": args.epochs,
            "gradClip": args.grad_clip,
            "hardNegativeTopK": args.hard_negative_top_k,
            "headHidden": 256,
            "hubPower": args.hub_power,
            "labelSmoothing": args.label_smoothing,
            "learningRateBase": 0.0,
            "learningRateHeads": args.lr_heads,
            "logitL2Weight": args.logit_l2_weight,
            "lossWeights": {
                "backboneMargin": args.backbone_margin_weight,
                "crossclrContrastive": args.contrastive_weight,
                "evidenceProxy": args.evidence_weight,
                "linkBce": 1.0,
                "ringMargin": args.ring_margin_weight,
            },
            "maxLength": args.max_length,
            "optimizer": "AdamW",
            "positiveWeight": args.positive_weight,
            "ringMarginFar": args.ring_margin_far,
            "ringMarginHard": args.ring_margin_hard,
            "temperature": args.temperature,
            "themeDim": 128,
            "weightDecay": args.weight_decay,
        },
        "trainingData": {
            "cacheFingerprintSha256": cache_info["fingerprintSha256"],
            "stats": data_stats,
        },
        "seeds": {"run": args.seed},
    }
    if val_calibration is not None:
        manifest["valThreshold"] = val_calibration.get("valThreshold")
        manifest["thresholdSelection"] = val_calibration.get("thresholdSelection")
    (out_model_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return model_sha, sha256_file(tok_dir / "tokenizer.json")


def assert_no_text_leak(obj: Any, path: str = "root") -> None:
    """Ensure zero raw text or forbidden keys enter receipts."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_KEYS:
                raise SafetyLeakError(f"Forbidden key {k} at {path}")
            assert_no_text_leak(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            assert_no_text_leak(item, f"{path}[{idx}]")
    elif isinstance(obj, str) and len(obj) > 200:
        raise SafetyLeakError(f"Unexpected long string ({len(obj)} chars) at {path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train Weft v2 multi-domain generalist specialist")
    ap.add_argument("--mode", choices=("plan", "dry-run", "train"), default="plan")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--v5-train", type=Path, default=DEFAULT_V5_TRAIN)
    ap.add_argument("--diet-train", type=Path, default=DEFAULT_DIET_TRAIN)
    ap.add_argument("--heldout-files", nargs="+", type=Path, default=list(DEFAULT_HELDOUT_FILES))
    ap.add_argument(
        "--val-files",
        nargs="*",
        type=Path,
        default=None,
        help="Validation JSONL files for threshold calibration (train mode defaults to v5 eval + ring-diet eval)",
    )
    ap.add_argument("--max-val-pairs", type=int, default=None)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--out-model-dir", type=Path, default=DEFAULT_OUT_MODEL_DIR)
    ap.add_argument("--receipt-out", type=Path, default=DEFAULT_RECEIPT)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--encode-batch-size", type=int, default=512)
    ap.add_argument("--steps-per-epoch", type=int, default=None)
    ap.add_argument("--max-pairs", type=int, default=None)
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--lr-heads", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--label-smoothing", type=float, default=0.02)
    ap.add_argument("--logit-l2-weight", type=float, default=1e-4)
    ap.add_argument("--ring-margin-weight", type=float, default=0.30)
    ap.add_argument("--ring-margin-hard", type=float, default=2.0)
    ap.add_argument("--ring-margin-far", type=float, default=4.0)
    ap.add_argument("--contrastive-weight", type=float, default=0.50)
    ap.add_argument("--evidence-weight", type=float, default=0.20)
    ap.add_argument("--backbone-margin-weight", type=float, default=0.25)
    ap.add_argument("--backbone-cos-slack", type=float, default=0.05)
    ap.add_argument("--backbone-logit-scale", type=float, default=0.25)
    ap.add_argument("--temperature", type=float, default=0.07)
    ap.add_argument("--hard-negative-top-k", type=int, default=3)
    ap.add_argument("--hub-power", type=float, default=0.5)
    ap.add_argument("--positive-weight", type=float, default=1.5)
    ap.add_argument("--num-threads", type=int, default=2)
    ap.add_argument("--strict-text-leak", action="store_true")
    ap.add_argument("--exclude-domain", nargs="*", default=[], help="Domains dropped from train and val (leave-one-corpus-out)")
    ap.add_argument("--extra-train", nargs="*", type=Path, default=[], help="Extra training pair JSONL files (domain from provenance.source)")
    return ap.parse_args(argv)


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    """Execute plan, dry-run, or full cached generalist training fail-closed."""
    seed_everything(args.seed)
    torch.set_num_threads(args.num_threads)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeUnavailableError("Requested --device cuda, but torch.cuda.is_available() is False")

    source_specs = [("synthetic-v5", args.v5_train), ("ring-diet", args.diet_train)]
    source_specs += [(p.parent.name or "extra", p) for p in args.extra_train]
    for _, src_path in source_specs:
        if not src_path.is_file():
            raise InputMissingError(f"Training source missing: {src_path}")
    for hp in args.heldout_files:
        if not hp.is_file():
            raise InputMissingError(f"Held-out leakage check file missing: {hp}")

    if args.val_files is None:
        val_specs = list(DEFAULT_VAL_FILES) if args.mode == "train" else []
    else:
        val_specs = [(vp.parent.name or "val", vp) for vp in args.val_files]
    for _, vp in val_specs:
        if not vp.is_file():
            raise InputMissingError(f"Validation file missing: {vp}")

    if args.mode == "plan":
        return {
            "kind": "weft-v2-generalist-training-plan",
            "mode": "plan",
            "seed": args.seed,
            "device": args.device,
            "cudaAvailable": bool(torch.cuda.is_available()),
            "sources": {name: str(p) for name, p in source_specs},
            "valFiles": [str(p) for _, p in val_specs],
            "heldoutCheckedCount": len(args.heldout_files),
            "cacheDir": str(args.cache_dir),
            "outModelDir": str(args.out_model_dir),
            "receiptOut": str(args.receipt_out),
        }

    heldout_pairs, heldout_texts, heldout_digests = load_heldout_index(args.heldout_files)
    max_pairs = args.max_pairs if args.max_pairs is not None else (64 if args.mode == "dry-run" else None)
    pairs, data_stats, source_digests = load_and_merge_pairs(
        source_specs,
        heldout_pairs=heldout_pairs,
        heldout_texts=heldout_texts,
        filter_heldout_texts=not args.strict_text_leak,
        max_pairs=max_pairs,
        exclude_domains=frozenset(args.exclude_domain),
    )

    unique_texts = sorted({p["anchor"] for p in pairs} | {p["candidate"] for p in pairs})
    text_to_id = {t: i for i, t in enumerate(unique_texts)}
    anchor_ids = np.array([text_to_id[p["anchor"]] for p in pairs], dtype=np.int64)
    cand_ids = np.array([text_to_id[p["candidate"]] for p in pairs], dtype=np.int64)
    pair_labels = np.array([p["label"] for p in pairs], dtype=np.float32)
    pair_rings = np.array([p["ring"] for p in pairs], dtype=np.int64)
    pair_domains = [p["domain"] for p in pairs]
    all_themes = sorted({p["anchorTheme"] for p in pairs} | {p["candidateTheme"] for p in pairs})
    theme_to_id = {th: i for i, th in enumerate(all_themes)}
    anchor_theme_ids = np.array([theme_to_id[p["anchorTheme"]] for p in pairs], dtype=np.int32)
    cand_theme_ids = np.array([theme_to_id[p["candidateTheme"]] for p in pairs], dtype=np.int32)

    trainer_mod = load_trainer_module()
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    base = AutoModel.from_pretrained(args.base_model, local_files_only=True)
    device = torch.device(args.device)
    base_dev = base.to(device)
    base_digest = hashlib.sha256(
        b"".join(p.detach().cpu().numpy().tobytes()[:256] for p in list(base.parameters())[:4])
    ).hexdigest()

    t_cache0 = time.perf_counter()
    cache_info = build_or_load_feature_cache(
        unique_texts=unique_texts,
        base_model=base_dev,
        tokenizer=tokenizer,
        cache_dir=args.cache_dir,
        base_model_id=args.base_model,
        max_length=args.max_length,
        encode_batch_size=args.encode_batch_size,
        device=device,
    )
    cache_sec = time.perf_counter() - t_cache0

    # Rebuild pristine CPU base on target device for trainable WeftSpecialist wrapper; base stays frozen
    model = trainer_mod.build_model(base, 128, 256).to(device)
    for param in model.base.parameters():
        param.requires_grad = False
    head_params = [p for n, p in model.named_parameters() if not n.startswith("base.")]
    optimizer = torch.optim.AdamW(head_params, lr=args.lr_heads, weight_decay=args.weight_decay)

    hidden_mm = np.memmap(
        cache_info["hiddenPath"],
        dtype=np.float16,
        mode="r",
        shape=(cache_info["totalTokens"], cache_info["hiddenSize"]),
    )
    offsets = cache_info["offsets"]
    lengths = cache_info["lengths"]
    mean_cos = cache_info["meanCos"]

    rng = np.random.default_rng(args.seed)
    epochs = 2 if args.mode == "dry-run" and args.epochs > 2 else args.epochs
    history: list[dict[str, Any]] = []
    model.train()
    t_train0 = time.perf_counter()

    for epoch in range(epochs):
        batches = build_domain_balanced_batches(
            pair_domains=pair_domains,
            pair_rings=pair_rings,
            batch_size=args.batch_size,
            rng=rng,
            steps_per_epoch=args.steps_per_epoch,
        )
        totals: Counter[str] = Counter()
        seen = 0
        for b_idx in batches:
            aid = anchor_ids[b_idx]
            cid = cand_ids[b_idx]
            h_a, m_a = gather_cached_batch(hidden_mm, offsets, lengths, aid, cache_info["hiddenSize"], device)
            h_b, m_b = gather_cached_batch(hidden_mm, offsets, lengths, cid, cache_info["hiddenSize"], device)
            cos_sim_np = np.sum(mean_cos[aid] * mean_cos[cid], axis=1).astype(np.float32)
            cos_sim = torch.from_numpy(cos_sim_np).to(device)
            labels_t = torch.from_numpy(pair_labels[b_idx]).to(device)
            rings_t = torch.from_numpy(pair_rings[b_idx]).to(device)
            same_theme_np = anchor_theme_ids[b_idx][:, None] == cand_theme_ids[b_idx][None, :]
            same_theme_t = torch.from_numpy(same_theme_np).to(device)

            optimizer.zero_grad()
            loss, step_metrics = compute_generalist_loss(
                model=model,
                trainer_mod=trainer_mod,
                h_a=h_a,
                m_a=m_a,
                h_b=h_b,
                m_b=m_b,
                cos_sim=cos_sim,
                labels=labels_t,
                rings=rings_t,
                same_theme=same_theme_t,
                args=args,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head_params, args.grad_clip)
            optimizer.step()

            bs = len(b_idx)
            for mk, mv in step_metrics.items():
                totals[mk] += mv * bs
            seen += bs

        ep_row = {"epoch": epoch + 1, **{k: totals[k] / max(1, seen) for k in sorted(totals)}}
        history.append(ep_row)
        print(
            f"[train] epoch {epoch + 1}/{epochs} "
            + " ".join(f"{k}={v:.4f}" for k, v in ep_row.items() if k != "epoch"),
            file=sys.stderr,
            flush=True,
        )

    train_sec = time.perf_counter() - t_train0
    del hidden_mm

    model_cpu = model.cpu()

    val_calibration: dict[str, Any] | None = None
    val_stats: dict[str, Any] | None = None
    val_digests: dict[str, str] = {}
    if val_specs:
        val_pairs, val_stats, val_digests = load_and_merge_pairs(
            val_specs,
            heldout_pairs=heldout_pairs,
            heldout_texts=heldout_texts,
            filter_heldout_texts=True,
            max_pairs=args.max_val_pairs,
            filter_heldout_pairs=True,
            exclude_domains=frozenset(args.exclude_domain),
        )
        t_val0 = time.perf_counter()
        val_calibration = calibrate_val_threshold(
            model=model_cpu,
            tokenizer=tokenizer,
            val_pairs=val_pairs,
            max_length=args.max_length,
            batch_size=args.encode_batch_size,
            device=torch.device("cpu"),
        )
        val_calibration["elapsedSec"] = round(time.perf_counter() - t_val0, 4)
        print(
            f"[val] threshold={val_calibration['valThreshold']} "
            f"f1={val_calibration['overall']['f1']} prAuc={val_calibration['overall']['prAuc']}",
            file=sys.stderr,
            flush=True,
        )

    model_sha, tok_sha = save_compatible_checkpoint(
        model=model_cpu,
        tokenizer=tokenizer,
        out_model_dir=args.out_model_dir,
        base_model_id=args.base_model,
        base_digest=base_digest,
        args=args,
        data_stats=data_stats,
        cache_info=cache_info,
        val_calibration=val_calibration,
    )

    receipt: dict[str, Any] = {
        "kind": "weft-v2-generalist-training",
        "mode": args.mode,
        "seed": args.seed,
        "device": args.device,
        "modelSha256": model_sha,
        "tokenizerSha256": tok_sha,
        "baseDigest": base_digest,
        "cacheHit": cache_info["cacheHit"],
        "cacheFingerprintSha256": cache_info["fingerprintSha256"],
        "uniqueTextCount": cache_info["numTexts"],
        "cachedTotalTokens": cache_info["totalTokens"],
        "cacheElapsedSec": round(cache_sec, 4),
        "trainElapsedSec": round(train_sec, 4),
        "excludedDomains": list(args.exclude_domain),
        "dataStats": data_stats,
        "valDataStats": val_stats,
        "valCalibration": val_calibration,
        "trainingHyperparameters": {
            "epochs": epochs,
            "stepsPerEpoch": args.steps_per_epoch,
            "batchSize": args.batch_size,
            "lrHeads": args.lr_heads,
            "numThreads": args.num_threads,
        },
        "inputSha256s": {
            **source_digests,
            **{f"val:{k}": v for k, v in val_digests.items()},
            **{f"heldout:{k}": v for k, v in heldout_digests.items()},
        },
        "history": history,
    }
    assert_no_text_leak(receipt)
    det_subset = {
        k: v
        for k, v in receipt.items()
        if k not in ("cacheHit", "cacheElapsedSec", "trainElapsedSec")
    }
    if isinstance(det_subset.get("valCalibration"), dict):
        det_subset["valCalibration"] = {k: v for k, v in det_subset["valCalibration"].items() if k != "elapsedSec"}
    receipt["determinismSha256"] = hashlib.sha256(
        json.dumps(det_subset, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    receipt_bytes = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    receipt["payloadSha256"] = hashlib.sha256(receipt_bytes).hexdigest()
    return receipt


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        res = run_pipeline(args)
        if args.mode == "plan":
            print(json.dumps(res, indent=2))
            return 0
        args.receipt_out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.receipt_out.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        tmp.replace(args.receipt_out)
        print(
            json.dumps(
                {
                    "status": "ok",
                    "mode": args.mode,
                    "outModelDir": str(args.out_model_dir),
                    "receiptOut": str(args.receipt_out),
                    "modelSha256": res["modelSha256"],
                    "valThreshold": (res.get("valCalibration") or {}).get("valThreshold"),
                    "payloadSha256": res["payloadSha256"],
                }
            )
        )
        return 0
    except GeneralistTrainError as exc:
        print(json.dumps({"error": exc.code, "detail": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
