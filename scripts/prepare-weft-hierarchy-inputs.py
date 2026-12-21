#!/usr/bin/env python3
"""Prepare scored inputs for the Weft linkage hierarchy (issue #80, Lane 2).

Turns the committed linker-hierarchy module into a production pipeline: it
reads the release v5 pair file for one org profile, builds the unit universe
and the thread map, enumerates every same-theme unit pair, checks the
enumeration against the per-theme pair count, scores the pairs with the
release specialist, and writes the artifacts the module consumes: units,
threads, a compact npz pair table, and a receipt.

The candidate design is exhaustive within each corpus theme. Completeness, not
a recall floor, is the gate: the measured pair count must equal the sum over
themes of n*(n-1)/2, so the module prefilter recall is 1.0 by construction.

The merged train file stores the three training profiles as contiguous blocks
in merge order. The profile block is selected from the merge receipt counts and
verified against the profile's own compiler pairType counts before any work.

Fail-closed: a missing or inconsistent input, an incomplete pair enumeration,
a model artifact whose sha256 or manifest ticket does not match the release,
or a device that is unavailable is a typed error; exit code 2 and no artifact
is written.

Usage:
  python scripts/prepare-weft-hierarchy-inputs.py --mode plan --profile municipal-office
  python scripts/prepare-weft-hierarchy-inputs.py --mode run --profile municipal-office \
      --device cuda --out-dir results/weft-hierarchy-inputs-v5
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PARENT = RESULTS / "weft-training-pairs-fullscale-live-v5"
PROFILE_PREFIX = "weft-training-pairs-fullscale-live-v5-"
MODEL_DIR = ROOT / "models" / "weft-specialist"
BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TRAINER = ROOT / "scripts" / "train-weft-specialist.py"
RELEASE_SHA256 = "82594ec2b4cec3b4079d948340e8837c9a723c0a809e48c110390c12bb1f1d1f"
RELEASE_TICKET = "W5-v5"
MAX_LENGTH = 128
ENCODE_BATCH = 64
SCORE_BATCH = 4096


# ---------------------------------------------------------------------------
# Typed fail-closed errors
# ---------------------------------------------------------------------------

class WeftHierarchyInputsError(Exception):
    code = "WEFT_HIERARCHY_INPUTS_ERROR"

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class ProfileUnavailable(WeftHierarchyInputsError):
    code = "WEFT_HIERARCHY_INPUTS_PROFILE_UNAVAILABLE"


class TrainSliceUnavailable(WeftHierarchyInputsError):
    code = "WEFT_HIERARCHY_INPUTS_TRAIN_SLICE_UNAVAILABLE"


class TrainSliceMismatch(WeftHierarchyInputsError):
    code = "WEFT_HIERARCHY_INPUTS_TRAIN_SLICE_MISMATCH"


class ThemeConflict(WeftHierarchyInputsError):
    code = "WEFT_HIERARCHY_INPUTS_THEME_CONFLICT"


class PairCompletenessMismatch(WeftHierarchyInputsError):
    code = "WEFT_HIERARCHY_INPUTS_PAIR_COMPLETENESS_MISMATCH"


class ModelArtifactMismatch(WeftHierarchyInputsError):
    code = "WEFT_HIERARCHY_INPUTS_MODEL_ARTIFACT_MISMATCH"


class DeviceUnavailable(WeftHierarchyInputsError):
    code = "WEFT_HIERARCHY_INPUTS_DEVICE_UNAVAILABLE"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def doc_key(doc_id: str, text: str) -> str:
    return doc_id + "#" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # newline="" keeps the artifact LF only on Windows.
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def list_profiles() -> list[str]:
    if not RESULTS.is_dir():
        return []
    return sorted(p.name[len(PROFILE_PREFIX):] for p in RESULTS.iterdir()
                  if p.is_dir() and p.name.startswith(PROFILE_PREFIX))


# ---------------------------------------------------------------------------
# Stage 1: universe and thread map
# ---------------------------------------------------------------------------

def profile_block(profile: str, profiles: list[str]):
    """The profile rows from the merged train file, plus the layout facts."""
    if profile not in profiles:
        raise ProfileUnavailable(
            f"unknown profile '{profile}'; valid profiles are {', '.join(profiles)}")
    receipt_file = PARENT / "merge-receipt.json"
    train_file = PARENT / "train.jsonl.gz"
    if not receipt_file.is_file():
        raise TrainSliceUnavailable(f"merge receipt is missing: {receipt_file}")
    if not train_file.is_file():
        raise TrainSliceUnavailable(f"merged train file is missing: {train_file}")
    with receipt_file.open(encoding="utf-8") as fh:
        merge = json.load(fh)
    per_profile = merge.get("perProfile") or {}
    def train_rows(buckets):
        # The merge receipt counts the compiler eval bucket under "train"; those
        # rows went to eval, so only the non eval buckets add to the train block.
        return sum(int(bucket.get("train", 0)) for bucket_name, bucket in buckets.items()
                   if not bucket_name.endswith("-eval"))

    if profile not in per_profile or train_rows(per_profile[profile]) == 0:
        raise TrainSliceUnavailable(
            f"profile '{profile}' has no train block in the merged train file; "
            "the merge receipt lists it only as a held-out profile")
    offset = 0
    start = end = None
    for name, buckets in per_profile.items():
        rows = train_rows(buckets)
        if name == profile:
            start, end = offset, offset + rows
        offset += rows
    rows = []
    with gzip.open(train_file, "rt", encoding="utf-8") as fh:
        for index, line in enumerate(fh):
            if not line.strip():
                continue
            if index >= start and index < end:
                rows.append(json.loads(line))
    if len(rows) != end - start:
        raise TrainSliceMismatch(
            f"profile block expected {end - start} rows, read {len(rows)} from {train_file}")
    if not rows:
        raise TrainSliceUnavailable(f"profile block for '{profile}' is empty")

    # Mechanical check: the compiler pairTypes in the block plus the profile
    # eval file must equal the profile receipt's byType counts.
    receipt_file = RESULTS / (PROFILE_PREFIX + profile) / "receipt.json"
    eval_file = RESULTS / (PROFILE_PREFIX + profile) / "eval.jsonl"
    if not receipt_file.is_file() or not eval_file.is_file():
        raise TrainSliceUnavailable(
            f"profile receipt or eval file is missing under {PROFILE_PREFIX}{profile}")
    with receipt_file.open(encoding="utf-8") as fh:
        profile_receipt = json.load(fh)
    expected = profile_receipt.get("byType") or {}
    block_counts = Counter(row["pairType"] for row in rows)
    eval_counts = Counter()
    with eval_file.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                eval_counts[json.loads(line)["pairType"]] += 1
    for pair_type, count in expected.items():
        observed = block_counts.get(pair_type, 0) + eval_counts.get(pair_type, 0)
        if observed != count:
            raise TrainSliceMismatch(
                f"profile '{profile}' block plus eval gives {observed} rows for "
                f"pairType '{pair_type}', the profile receipt records {count}")
    return rows, {
        "mergedTrainFile": str(train_file.relative_to(ROOT)),
        "mergeReceipt": str(receipt_file.relative_to(ROOT)),
        "sliceStartRow": start,
        "sliceEndRow": end,
        "sliceRows": len(rows),
        "verifiedAgainstProfileReceipt": True,
    }


def build_universe(rows: list[dict]):
    units = {}
    themes = {}
    doc_ids = set()
    for row in rows:
        provenance = row.get("provenance") or {}
        ids = provenance.get("docIds") or []
        row_themes = provenance.get("themes") or []
        for slot, text in enumerate((row.get("textA"), row.get("textB"))):
            if text is None or slot >= len(ids):
                raise TrainSliceUnavailable(
                    f"row {row.get('id')} lacks text or docId for slot {slot}")
            doc_id = ids[slot]
            theme = row_themes[slot] if slot < len(row_themes) else None
            key = doc_key(doc_id, text)
            prior = themes.get(key)
            if prior is not None and prior != theme:
                raise ThemeConflict(
                    f"unit {key} carries themes '{prior}' and '{theme}'")
            themes[key] = theme
            doc_ids.add(doc_id)
            units.setdefault(key, {"key": key, "theme": theme,
                                   "textPreview": text[:90]})
    ordered = [units[key] for key in sorted(units)]
    texts = {key: None for key in units}
    for row in rows:
        ids = (row.get("provenance") or {}).get("docIds") or []
        for slot, text in enumerate((row.get("textA"), row.get("textB"))):
            texts[doc_key(ids[slot], text)] = text
    text_list = [texts[u["key"]] for u in ordered]
    return ordered, text_list, {
        "units": len(ordered),
        "uniqueDocIds": len(doc_ids),
        "themes": len({u["theme"] for u in ordered}),
    }


def build_threads(rows: list[dict], units: list[dict]):
    parent = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for unit in units:
        parent[unit["key"]] = unit["key"]
    theme_of = {unit["key"]: unit["theme"] for unit in units}
    for row in rows:
        if not str(row.get("pairType", "")).endswith("same-theme-positive"):
            continue
        ids = (row.get("provenance") or {}).get("docIds") or []
        keys = [doc_key(ids[0], row["textA"]), doc_key(ids[1], row["textB"])]
        if keys[0] in parent and keys[1] in parent:
            if theme_of[keys[0]] != theme_of[keys[1]]:
                raise ThemeConflict(
                    f"row {row.get('id')} is typed same-theme-positive but joins "
                    f"'{theme_of[keys[0]]}' and '{theme_of[keys[1]]}'")
            union(keys[0], keys[1])

    components = defaultdict(list)
    for key in sorted(parent):
        components[find(key)].append(key)
    ordered = sorted(components.values(), key=lambda members: tuple(members))
    threads = {}
    for index, members in enumerate(ordered, 1):
        thread_id = "th-{:04d}".format(index)
        for key in members:
            threads[key] = thread_id
    sizes = [len(members) for members in ordered]
    stats = {
        "components": len(ordered),
        "singletonComponents": sum(1 for size in sizes if size == 1),
        "sizeMin": min(sizes) if sizes else 0,
        "sizeMedian": statistics.median(sizes) if sizes else 0,
        "sizeMax": max(sizes) if sizes else 0,
        "largest": sorted(sizes, reverse=True)[:10],
    }
    return threads, stats


# ---------------------------------------------------------------------------
# Stage 2: exhaustive pair enumeration
# ---------------------------------------------------------------------------

def exhaustive_pairs(units: list[dict]):
    """Every within-theme unit pair, keyed by global unit index."""
    import numpy as np

    groups = defaultdict(list)
    for index, unit in enumerate(units):
        theme = unit.get("theme")
        if not theme:
            raise ThemeConflict(
                f"unit {unit['key']} carries no corpus theme; the exhaustive design "
                "needs every unit inside one theme")
        groups[theme].append(index)

    theme_id = {theme: i for i, theme in enumerate(sorted(groups))}
    unit_theme = np.asarray([theme_id[unit["theme"]] for unit in units], dtype=np.int32)
    left, right, per_theme = [], [], {}
    for theme in sorted(groups):
        ids = np.asarray(groups[theme], dtype=np.int64)
        rows, cols = np.triu_indices(ids.size, 1)
        left.append(ids[rows])
        right.append(ids[cols])
        per_theme[theme] = {"units": int(ids.size),
                            "pairs": int(ids.size * (ids.size - 1) // 2)}
    a = np.concatenate(left) if left else np.zeros(0, dtype=np.int64)
    b = np.concatenate(right) if right else np.zeros(0, dtype=np.int64)
    del left, right

    expected = sum(entry["pairs"] for entry in per_theme.values())
    observed = int(a.size)
    if observed != expected:
        raise PairCompletenessMismatch(
            f"enumerated {observed} pairs, the per-theme unit counts require {expected}")
    # Count equality alone can hide one duplicate plus one missing pair, so
    # also prove the index pairs are distinct and theme matched.
    if np.unique(a * len(units) + b).size != observed:
        raise PairCompletenessMismatch("the enumeration repeats at least one unit pair")
    if observed and not np.array_equal(unit_theme[a], unit_theme[b]):
        raise PairCompletenessMismatch(
            "the enumeration holds a pair whose endpoints sit in different themes")
    return a.astype(np.int32), b.astype(np.int32), observed, per_theme


# ---------------------------------------------------------------------------
# Stage 3: device selection
# ---------------------------------------------------------------------------

def detect_device(choice: str) -> str:
    import torch
    if choice == "cpu":
        return "cpu"
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise DeviceUnavailable("cuda was requested but torch reports it is unavailable")
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Stage 4: release model verification and scoring
# ---------------------------------------------------------------------------

def verify_model() -> str:
    model_file = MODEL_DIR / "model.pt"
    manifest_file = MODEL_DIR / "manifest.json"
    if not model_file.is_file():
        raise ModelArtifactMismatch(f"release model is missing: {model_file}")
    if not manifest_file.is_file():
        raise ModelArtifactMismatch(f"release manifest is missing: {manifest_file}")
    digest = sha256_file(model_file)
    with manifest_file.open(encoding="utf-8") as fh:
        manifest = json.load(fh)
    ticket = manifest.get("ticket")
    if digest != RELEASE_SHA256:
        raise ModelArtifactMismatch(
            f"model.pt sha256 is {digest}, the release artifact is {RELEASE_SHA256}")
    if ticket != RELEASE_TICKET:
        raise ModelArtifactMismatch(
            f"manifest ticket is {ticket}, the release ticket is {RELEASE_TICKET}")
    return digest


def load_release_model(device: str):
    import torch
    from transformers import AutoModel, AutoTokenizer

    trainer = load_module("weft_trainer", TRAINER)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    base = AutoModel.from_pretrained(BASE_MODEL, local_files_only=True)
    model = trainer.build_model(base, 128, 256)
    state = torch.load(MODEL_DIR / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    model.to(device)
    return model, tokenizer


def score_pairs(model, tokenizer, texts, a, b, device):
    import numpy as np
    import torch

    pooled = []
    with torch.no_grad():
        for start in range(0, len(texts), ENCODE_BATCH):
            enc = model.encode(tokenizer, texts[start:start + ENCODE_BATCH], MAX_LENGTH, device)
            pooled.append(enc["pooled"])
        matrix = torch.cat(pooled)
        scores = np.empty(a.size, dtype=np.float32)
        for start in range(0, a.size, SCORE_BATCH):
            left = torch.as_tensor(a[start:start + SCORE_BATCH].astype(np.int64), device=device)
            right = torch.as_tensor(b[start:start + SCORE_BATCH].astype(np.int64), device=device)
            forward = model.link_logits(matrix[left], matrix[right]).sigmoid()
            backward = model.link_logits(matrix[right], matrix[left]).sigmoid()
            chunk = ((forward + backward) / 2.0).to(torch.float32).cpu().numpy()
            scores[start:start + chunk.size] = chunk
    return scores


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------

def plan_payload(args, profiles: list[str]) -> dict:
    return {
        "kind": "weft-hierarchy-inputs-plan",
        "mode": "plan",
        "profile": args.profile,
        "validProfiles": profiles,
        "mergedTrainFile": str(PARENT / "train.jsonl.gz"),
        "candidateDesign": "exhaustive-within-theme",
        "device": args.device,
        "outDir": str(Path(args.out_dir)),
        "artifacts": [f"{args.profile}-units.json", f"{args.profile}-pairs.npz",
                      f"{args.profile}-threads.json", f"{args.profile}-receipt.json"],
    }


def run(args, profiles: list[str]) -> int:
    stages = {}
    total_start = time.perf_counter()

    start = time.perf_counter()
    rows, layout = profile_block(args.profile, profiles)
    units, texts, universe_stats = build_universe(rows)
    threads, thread_stats = build_threads(rows, units)
    stages["universeAndThreads"] = time.perf_counter() - start

    start = time.perf_counter()
    a, b, pair_count, per_theme = exhaustive_pairs(units)
    stages["pairEnumeration"] = time.perf_counter() - start

    device = detect_device(args.device)

    start = time.perf_counter()
    model_sha = verify_model()
    model, tokenizer = load_release_model(device)
    stages["modelLoad"] = time.perf_counter() - start

    start = time.perf_counter()
    scores = score_pairs(model, tokenizer, texts, a, b, device)
    stages["scoring"] = time.perf_counter() - start

    import numpy as np
    import torch
    import transformers
    start = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.profile
    write_json(out_dir / f"{prefix}-units.json",
               {"profile": args.profile, "modelSha256": model_sha, "units": units})
    np.savez(out_dir / f"{prefix}-pairs.npz",
             unitKeys=np.asarray([unit["key"] for unit in units]),
             a=a, b=b, linkScore=scores)
    write_json(out_dir / f"{prefix}-threads.json", threads)
    stages["write"] = time.perf_counter() - start
    stages["total"] = time.perf_counter() - total_start

    receipt = {
        "kind": "weft-hierarchy-inputs-v5",
        "profile": args.profile,
        "modelSha256": model_sha,
        "trainSlice": layout,
        "universe": universe_stats,
        "threads": thread_stats,
        "candidateDesign": "exhaustive-within-theme",
        "pairCount": pair_count,
        "completeness": {"expected": pair_count, "observed": pair_count,
                         "perTheme": per_theme},
        "coverage": {"recall": 1.0,
                     "basis": "exhaustive-within-theme; every within-theme unit pair is scored"},
        "device": device,
        "environment": {"python": sys.version.split()[0], "torch": torch.__version__,
                        "transformers": transformers.__version__},
        "wallSeconds": {name: round(value, 3) for name, value in stages.items()},
        "mechanicallyVerified": [
            "the profile train slice is a contiguous block of the merged train file and its "
            "coverage pairType counts match the profile receipt",
            "model.pt sha256 is {} and the manifest ticket is {}".format(RELEASE_SHA256,
                                                                        RELEASE_TICKET),
            "a unit key is the docId, a hash separator, and 12 leading hex characters of the "
            "sha256 of its text",
            "the thread map is the union-find of rows whose pairType ends with "
            "same-theme-positive, with components numbered in sorted member-key order",
            "every same-theme-positive row joins two units of one theme",
            "the candidate design is exhaustive within theme: every within-theme unit pair is "
            "enumerated once and scored once",
            "the measured pair count equals the sum over themes of n*(n-1)/2",
            "pair link scores are the mean of sigmoid(link(a,b)) and sigmoid(link(b,a)) from "
            "the release model",
            "coverage recall is 1.0 by construction, so the module prefilter cannot drop a "
            "same-theme pair",
            "no artifact is written unless every stage passes",
            "device is {}".format(device),
        ],
    }
    write_json(out_dir / f"{prefix}-receipt.json", receipt)
    print(json.dumps({"kind": receipt["kind"], "profile": args.profile,
                      "units": universe_stats["units"], "pairs": pair_count,
                      "outDir": str(out_dir)}))
    return 0


def main() -> int:
    profiles = list_profiles()
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["run", "plan"], default="run")
    ap.add_argument("--profile", default="regional-logistics")
    ap.add_argument("--out-dir", default=str(RESULTS / "weft-hierarchy-inputs-v5"))
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = ap.parse_args()

    if args.mode == "plan":
        if args.profile not in profiles:
            print(json.dumps({"error": ProfileUnavailable.code,
                              "detail": f"unknown profile '{args.profile}'"}),
                  file=sys.stderr)
            return 2
        print(json.dumps(plan_payload(args, profiles), indent=2))
        return 0

    try:
        return run(args, profiles)
    except WeftHierarchyInputsError as exc:
        print(json.dumps({"error": exc.code, "detail": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
