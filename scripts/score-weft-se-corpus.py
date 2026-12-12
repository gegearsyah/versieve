#!/usr/bin/env python3
"""Score every same-theme Stack Exchange unit pair for the Weft assembly (#83).

A thin GPU scorer: it reads the corpus units, enumerates every within-theme
unit pair exactly once (both train and eval side, so assembly can filter
later), scores each with the SE specialist's link head as
0.5*(sigmoid(link(a,b)) + sigmoid(link(b,a))), and writes the npz pair table
the assembly module consumes plus a sidecar receipt. Model loading and batching
mirror scripts/prepare-weft-hierarchy-inputs.py; only the score batch size is
parameterized here.

Fail-closed: a missing or unreadable corpus, a missing model or manifest, a
manifest whose kind is not "weft-specialist", or an absent CUDA device is a
typed error; exit code 2 and no artifact is written.

Usage:
  python scripts/score-weft-se-corpus.py --corpus-dir <dir> --model-dir <dir> \
      --out <file.npz> [--batch-size 8192]
  python scripts/score-weft-se-corpus.py --corpus-dir <dir> --mode plan
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TRAINER = ROOT / "scripts" / "train-weft-specialist.py"
MAX_LENGTH = 128
ENCODE_BATCH = 64


# ---------------------------------------------------------------------------
# Typed fail-closed errors
# ---------------------------------------------------------------------------

class WeftSeScoresError(Exception):
    code = "WEFT_SE_SCORES_ERROR"

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class CorpusNotFound(WeftSeScoresError):
    code = "WEFT_SE_SCORES_CORPUS_NOT_FOUND"


class CorpusUnreadable(WeftSeScoresError):
    code = "WEFT_SE_SCORES_CORPUS_UNREADABLE"


class ModelDirMissing(WeftSeScoresError):
    code = "WEFT_SE_SCORES_MODEL_DIR_MISSING"


class ManifestKindMismatch(WeftSeScoresError):
    code = "WEFT_SE_SCORES_MANIFEST_KIND_MISMATCH"


class DeviceUnavailable(WeftSeScoresError):
    code = "WEFT_SE_SCORES_DEVICE_UNAVAILABLE"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def load_corpus(corpus_dir: str):
    base = Path(corpus_dir)
    if not base.is_dir() or not (base / "units.json").is_file():
        raise CorpusNotFound(f"corpus directory {base} is missing units.json")
    try:
        units = json.loads((base / "units.json").read_text(encoding="utf-8"))
        receipt_hash = sha256_file(base / "receipt.json") if (base / "receipt.json").is_file() else None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CorpusUnreadable(f"corpus is unreadable: {exc}")
    return units, receipt_hash


def enumerate_pairs(keys: list[str], theme_of: dict):
    """Every within-theme unit pair, keyed by global unit index (prepare pattern)."""
    import numpy as np

    groups = defaultdict(list)
    for index, key in enumerate(keys):
        theme = theme_of[key]
        if not theme:
            raise CorpusUnreadable(f"unit {key} carries no theme; exhaustive pairs need one")
        groups[theme].append(index)

    left, right, per_theme = [], [], {}
    for theme in sorted(groups):
        ids = np.asarray(groups[theme], dtype=np.int64)
        rows, cols = np.triu_indices(ids.size, 1)
        left.append(ids[rows])
        right.append(ids[cols])
        per_theme[theme] = {"units": int(ids.size), "pairs": int(ids.size * (ids.size - 1) // 2)}
    a = np.concatenate(left) if left else np.zeros(0, dtype=np.int64)
    b = np.concatenate(right) if right else np.zeros(0, dtype=np.int64)
    return a.astype(np.int32), b.astype(np.int32), sum(e["pairs"] for e in per_theme.values()), per_theme


def verify_model_dir(model_dir: str):
    base = Path(model_dir)
    model_file = base / "model.pt"
    manifest_file = base / "manifest.json"
    missing = [str(p.name) for p in (model_file, manifest_file) if not p.is_file()]
    if missing:
        raise ModelDirMissing(
            f"model directory {base} is missing: {', '.join(missing)}")
    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ModelDirMissing(f"manifest is unreadable: {exc}")
    if manifest.get("kind") != "weft-specialist":
        raise ManifestKindMismatch(
            f"manifest kind is {manifest.get('kind')!r}, expected 'weft-specialist'")
    return sha256_file(model_file), manifest


def require_cuda() -> str:
    try:
        import torch
    except ImportError as exc:  # torch absent is the CUDA-absent case for this lane
        raise DeviceUnavailable(f"torch is unavailable: {exc}")
    if not torch.cuda.is_available():
        raise DeviceUnavailable("cuda was requested but torch reports it is unavailable")
    return "cuda"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_model(model_dir: str, manifest: dict, device: str):
    import torch
    from transformers import AutoModel, AutoTokenizer

    trainer = load_module("weft_trainer", TRAINER)
    base_id = (manifest.get("baseEncoder") or {}).get("modelId") or BASE_MODEL
    tokenizer = AutoTokenizer.from_pretrained(base_id, local_files_only=True)
    base = AutoModel.from_pretrained(base_id, local_files_only=True)
    model = trainer.build_model(base, 128, 256)
    state = torch.load(Path(model_dir) / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    model.to(device)
    return model, tokenizer


def score_pairs(model, tokenizer, texts, a, b, device, batch_size):
    # Copied from scripts/prepare-weft-hierarchy-inputs.py score_pairs; only the
    # score batch size is parameterized here.
    import numpy as np
    import torch

    pooled = []
    with torch.no_grad():
        for start in range(0, len(texts), ENCODE_BATCH):
            enc = model.encode(tokenizer, texts[start:start + ENCODE_BATCH], MAX_LENGTH, device)
            pooled.append(enc["pooled"])
        matrix = torch.cat(pooled)
        scores = np.empty(a.size, dtype=np.float32)
        for start in range(0, a.size, batch_size):
            left = torch.as_tensor(a[start:start + batch_size].astype(np.int64), device=device)
            right = torch.as_tensor(b[start:start + batch_size].astype(np.int64), device=device)
            forward = model.link_logits(matrix[left], matrix[right]).sigmoid()
            backward = model.link_logits(matrix[right], matrix[left]).sigmoid()
            chunk = ((forward + backward) / 2.0).to(torch.float32).cpu().numpy()
            scores[start:start + chunk.size] = chunk
    return scores


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def run(args) -> int:
    units, corpus_hash = load_corpus(args.corpus_dir)
    keys = sorted(units)
    theme_of = {key: units[key].get("theme") for key in keys}

    if args.mode == "plan":
        _a, _b, pair_count, per_theme = enumerate_pairs(keys, theme_of)
        print(json.dumps({
            "kind": "weft-se-scores-plan",
            "mode": "plan",
            "corpusDir": args.corpus_dir,
            "modelDir": args.model_dir,
            "out": args.out,
            "unitCount": len(keys),
            "themeCount": len(per_theme),
            "pairCount": pair_count,
            "perTheme": per_theme,
        }, sort_keys=True))
        return 0

    model_sha, manifest = verify_model_dir(args.model_dir)
    device = require_cuda()

    a, b, pair_count, per_theme = enumerate_pairs(keys, theme_of)
    texts = [units[key]["text"] for key in keys]
    model, tokenizer = load_model(args.model_dir, manifest, device)
    scores = score_pairs(model, tokenizer, texts, a, b, device, args.batch_size)

    import numpy as np

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, unitKeys=np.asarray(keys), a=a, b=b, linkScore=scores)
    receipt_file = out.with_name(out.stem + "-receipt.json")
    receipt = {
        "kind": "weft-se-scores-v1",
        "modelSha256": model_sha,
        "corpusReceiptSha256": corpus_hash,
        "unitCount": len(keys),
        "themeCount": len(per_theme),
        "pairCount": pair_count,
        "perTheme": per_theme,
        "linkScore": "0.5*(sigmoid(link(a,b))+sigmoid(link(b,a)))",
        "device": device,
        "args": {
            "corpusDir": args.corpus_dir,
            "modelDir": args.model_dir,
            "out": args.out,
            "batchSize": args.batch_size,
        },
    }
    write_json(receipt_file, receipt)
    print(json.dumps({"kind": receipt["kind"], "pairs": pair_count,
                      "out": str(out), "receipt": str(receipt_file)}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", required=True)
    parser.add_argument("--model-dir", default=str(ROOT / "models" / "weft-se-specialist"))
    parser.add_argument("--out", default=str(ROOT / "results" / "weft-se-scores-v1" / "pairs.npz"))
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--mode", choices=["run", "plan"], default="run")
    args = parser.parse_args()
    try:
        return run(args)
    except WeftSeScoresError as exc:
        print(json.dumps({"error": exc.code, "detail": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
