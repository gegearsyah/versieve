#!/usr/bin/env python3
"""Weft theme tree builder (graph-aware vs stitched A/B prep).

Per org profile, builds an agglomerative theme tree over the unique chunk
texts pulled from that profile's v5 training pair file, using frozen-base raw
mean-pooled embeddings (the same encoding as the OOD bank build in
export-weft-quantized.py). The receipt lands in results/weft-theme-tree-v5-<profile>.json
and feeds the graph-aware vs stitched A/B (issue #78).

Fail-closed: pair rows citing a docId absent from the corpus, a missing base
encoder snapshot, a collapsed finest rung (fewer clusters than known corpus
themes, with no coarser rescue possible), or an operative finest rung without
a parent rung are typed errors; exit code 2, and nothing is written on failure.

Usage:
  python scripts/build-weft-theme-tree.py --mode plan
  python scripts/build-weft-theme-tree.py --profile regional-logistics
  python scripts/build-weft-theme-tree.py --profile regional-logistics \
      --embeddings results/weft-theme-tree-v5-regional-logistics.embeddings.tmp.npz
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.cluster import AgglomerativeClustering

ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SEED = 20261130
LADDER = [0.9, 0.75, 0.6]
LINKAGES = ("complete", "average")
MAX_LENGTH = 128
BATCH_SIZE = 64


# ---------------------------------------------------------------------------
# Typed fail-closed errors
# ---------------------------------------------------------------------------

class WeftThemeTreeError(Exception):
    code = "WEFT_THEME_TREE_ERROR"

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class PairFileUnavailable(WeftThemeTreeError):
    code = "WEFT_THEME_TREE_PAIR_FILE_UNAVAILABLE"


class CorpusUnavailable(WeftThemeTreeError):
    code = "WEFT_THEME_TREE_CORPUS_UNAVAILABLE"


class DocUnavailable(WeftThemeTreeError):
    code = "WEFT_THEME_TREE_DOC_UNAVAILABLE"


class BaseEncoderUnavailable(WeftThemeTreeError):
    code = "WEFT_BASE_ENCODER_UNAVAILABLE"


class EmbeddingMismatch(WeftThemeTreeError):
    code = "WEFT_THEME_TREE_EMBEDDING_MISMATCH"


class W6Collapse(WeftThemeTreeError):
    code = "WEFT_THEME_TREE_W6_COLLAPSE"


class NoParentLevel(WeftThemeTreeError):
    code = "WEFT_THEME_TREE_NO_PARENT_LEVEL"


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def doc_key(doc_id: str, text: str) -> str:
    # 12 hex chars is long enough to keep distinct chunk texts collision-free at profile scale.
    return doc_id + "#" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def load_universe(pair_file: Path, corpus_file: Path):
    if not pair_file.is_file():
        raise PairFileUnavailable(f"pair file is missing: {pair_file}")
    if not corpus_file.is_file():
        raise CorpusUnavailable(f"corpus file is missing: {corpus_file}")
    with corpus_file.open(encoding="utf-8") as fh:
        corpus = json.load(fh)
    docs_by_id = {d["id"]: d for d in corpus.get("docs", [])}
    known_themes = len({d["theme"] for d in corpus.get("docs", []) if d.get("theme")})
    keys, texts, themes, identities = [], [], [], []
    seen, doc_ids = set(), set()
    with pair_file.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for slot, text in enumerate((row["textA"], row["textB"])):
                doc_id = row["provenance"]["docIds"][slot]
                if doc_id not in docs_by_id:
                    raise DocUnavailable(
                        f"pair row {row['id']} cites docId '{doc_id}', which is absent from {corpus_file}")
                doc_ids.add(doc_id)
                key = doc_key(doc_id, text)
                if key in seen:
                    continue
                seen.add(key)
                keys.append(key)
                texts.append(text)
                themes.append(docs_by_id[doc_id].get("theme"))
                identities.append(docs_by_id[doc_id].get("identities", []))
    if not keys:
        raise PairFileUnavailable(f"pair file yielded no texts: {pair_file}")
    return {"keys": keys, "texts": texts, "themes": themes, "identities": identities,
            "docIds": sorted(doc_ids), "knownThemes": known_themes,
            "pairFile": str(pair_file), "corpusFile": str(corpus_file)}


# ---------------------------------------------------------------------------
# Embeddings (same pooled encoding as export-weft-quantized.py)
# ---------------------------------------------------------------------------

def _hub_dir() -> Path:
    base = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    return base / "hub"


def find_snapshot(repo_id: str) -> Path | None:
    d = _hub_dir() / ("models--" + repo_id.replace("/", "--"))
    ref = d / "refs" / "main"
    if not ref.exists():
        return None
    snap = d / "snapshots" / ref.read_text(encoding="utf-8").strip()
    return snap if snap.is_dir() else None


def require_base_snapshot() -> Path:
    snap = find_snapshot(BASE_MODEL)
    weight = None
    if snap is not None:
        for name in ("model.safetensors", "pytorch_model.bin"):
            p = snap / name
            if p.exists() and p.stat().st_size > 0:
                weight = p
    if snap is None or weight is None:
        raise BaseEncoderUnavailable(
            f"{BASE_MODEL} is not in the local Hugging Face cache; the builder never downloads")
    return snap


def detect_device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def raw_mean_pool(base, tokenizer, texts, device, max_length, batch_size=64):
    # Copied from export-weft-quantized.py so the tree and the OOD bank share one embedding space.
    import torch
    out = []
    base.eval()
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=max_length,
                            return_tensors="pt")
            mask = enc["attention_mask"].to(device)
            ids = {k: v.to(device) for k, v in enc.items()}
            h = base(**ids).last_hidden_state
            pooled = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
            out.append(torch.nn.functional.normalize(pooled, dim=-1).cpu())
    if not out:
        return None
    return torch.cat(out).numpy().astype("float32")


def load_matrix(args, universe):
    keys = universe["keys"]
    if args.embeddings:
        with np.load(args.embeddings, allow_pickle=False) as z:
            provided = [str(x) for x in z["docKeys"]]
            matrix = np.asarray(z["matrix"], dtype="float32")
        if matrix.shape[0] != len(provided):
            raise EmbeddingMismatch(
                f"precomputed npz carries {matrix.shape[0]} rows for {len(provided)} docKeys")
        index = {k: i for i, k in enumerate(provided)}
        missing = [k for k in keys if k not in index]
        if missing:
            raise EmbeddingMismatch(
                f"precomputed npz misses {len(missing)} universe docKeys, e.g. {missing[0]}")
        order = [index[k] for k in keys]
        return matrix[order], "precomputed npz (" + str(args.embeddings) + ")"

    snap = require_base_snapshot()
    from transformers import AutoModel, AutoTokenizer
    device = detect_device()
    tokenizer = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    base = AutoModel.from_pretrained(str(snap), local_files_only=True).to(device)
    # The tree must cluster the document texts; the docKey strings only name the rows.
    matrix = raw_mean_pool(base, tokenizer, universe["texts"], device, MAX_LENGTH, BATCH_SIZE)
    if args.save_embeddings:
        save = Path(args.save_embeddings)
        save.parent.mkdir(parents=True, exist_ok=True)
        np.savez(save, docKeys=np.asarray(keys), matrix=matrix)
    return matrix, "frozen fp32 base snapshot (" + str(snap) + ")"


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

def level_payload(threshold: float, labels, keys, with_assignments: bool) -> dict:
    sizes = sorted(Counter(labels).values())
    payload = {
        "threshold": threshold,
        "distanceThreshold": 1.0 - threshold,
        "clusterCount": len(sizes),
        "singleDocClusters": sum(1 for s in sizes if s == 1),
        "sizeMin": sizes[0],
        "sizeMedian": statistics.median(sizes),
        "sizeMax": sizes[-1],
    }
    if with_assignments:
        payload["assignments"] = [
            [keys[i] for i in range(len(labels)) if labels[i] == cluster]
            for cluster in range(len(sizes))]
    return payload


def fit_levels(matrix, keys, linkage: str):
    levels = []
    for threshold in LADDER:
        labels = AgglomerativeClustering(
            n_clusters=None, metric="cosine", linkage=linkage,
            distance_threshold=1.0 - threshold).fit_predict(matrix)
        count = int(len(set(labels)))
        # The no-merge rung itself is recorded, then the ladder walk stops for this linkage.
        if levels and count == levels[-1]["clusterCount"]:
            levels.append(level_payload(threshold, labels, keys, True))
            return levels, (f"the {threshold} rung merged nothing (cluster count stayed {count}); "
                            "later rungs skipped")
        levels.append(level_payload(threshold, labels, keys, True))
    return levels, "ladder end reached without a no-merge rung"


def operative_finest(levels, known_themes: int, profile: str) -> tuple[int, bool, str]:
    if levels[0]["clusterCount"] >= known_themes:
        return 0, False, ""
    note = (f"the 0.9 rung holds {levels[0]['clusterCount']} clusters against "
            f"{known_themes} known corpus themes; the finest rung has collapsed")
    # Cluster counts only shrink as the threshold relaxes, so a coarser rescue can never appear.
    rescue = next((i for i, lv in enumerate(levels) if lv["clusterCount"] >= known_themes), None)
    if rescue is None:
        raise W6Collapse(
            f"{profile}: {note} and no coarser rung can exceed the collapsed count "
            "(cluster counts only shrink as the threshold relaxes); the tree is mis-calibrated "
            "for this profile, raise the ladder or recalibrate the embeddings")
    return rescue, True, note


def build(profile: str, args, pair_file: Path, corpus_file: Path, out_file: Path) -> int:
    universe = load_universe(pair_file, corpus_file)
    matrix, matrix_source = load_matrix(args, universe)
    candidates, operative, full = {}, {}, {}
    for linkage in LINKAGES:
        levels, stopped = fit_levels(matrix, universe["keys"], linkage)
        operative[linkage] = operative_finest(levels, universe["knownThemes"], profile)
        full[linkage] = levels
        candidates[linkage] = {
            "levels": [{k: v for k, v in lv.items() if k != "assignments"} for lv in levels],
            "stoppedAt": stopped,
        }
    # Choice rule is pinned in the receipt; the tie goes to the default linkage.
    complete_sd = candidates["complete"]["levels"][operative["complete"][0]]["singleDocClusters"]
    average_sd = candidates["average"]["levels"][operative["average"][0]]["singleDocClusters"]
    if getattr(args, "linkage", "auto") == "auto":
        chosen = "complete" if complete_sd <= average_sd else "average"
        selection = "auto-rule"
    else:
        chosen = args.linkage
        selection = "cli-override"
    op_idx, collapsed, note = operative[chosen]
    levels = full[chosen]
    parent = op_idx + 1
    if parent >= len(levels):
        raise NoParentLevel(
            f"{profile}: the operative finest rung (index {op_idx}) has no coarser rung after it; "
            "hard negatives cannot be compiled without a parent level")
    device = detect_device()
    receipt = {
        "kind": "weft-theme-tree-v5",
        "profile": profile,
        "seed": SEED,
        "encoder": {
            "modelId": BASE_MODEL,
            "pooling": ("raw mean-pooled over the attention mask, L2-normalized, fp32 "
                        "(same encoding as the OOD bank build in export-weft-quantized.py)"),
            "maxLength": MAX_LENGTH,
            "device": device,
            "source": matrix_source,
        },
        "docUniverse": {
            "uniqueTexts": len(universe["keys"]),
            "uniqueDocIds": len(universe["docIds"]),
            "pairFile": universe["pairFile"],
            "corpusFile": universe["corpusFile"],
        },
        "knownThemes": universe["knownThemes"],
        "linkage": {
            "chosen": chosen,
            "selection": selection,
            "rule": "fewer single-document clusters at the operative finest level, tie to complete",
            "candidates": candidates,
        },
        "w6Guard": {"collapsed": collapsed, "operativeFinestLevel": op_idx, "note": note},
        "levels": levels,
        "operativeLevels": {
            "finest": op_idx,
            "parent": parent,
            "parentMergeThreshold": levels[parent]["threshold"],
        },
    }
    out_file.parent.mkdir(parents=True, exist_ok=True)
    # newline="" disables the Windows CRLF translation so the receipt ships LF only.
    with out_file.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"profile": profile, "clusters": levels[op_idx]["clusterCount"],
                      "linkage": chosen, "out": str(out_file)}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    # With pair/corpus overrides the profile is a free label; only the defaults are repo-gated.
    ap.add_argument("--profile", default="regional-logistics")
    ap.add_argument("--pair-file", default=None)
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--embeddings", default=None)
    ap.add_argument("--linkage", choices=["auto", "complete", "average"], default="auto")
    ap.add_argument("--save-embeddings", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--mode", default="run")
    args = ap.parse_args()

    pair_file = (Path(args.pair_file) if args.pair_file
                 else ROOT / "results" / f"weft-training-pairs-fullscale-live-v5-{args.profile}" / "train.jsonl")
    corpus_file = (Path(args.corpus) if args.corpus
                   else ROOT / "results" / f"weft-fullscale-live-corpus-v5-{args.profile}.tmp.json")
    out_file = (Path(args.out) if args.out
                else ROOT / "results" / f"weft-theme-tree-v5-{args.profile}.json")

    if args.mode == "plan":
        print(json.dumps({
            "kind": "weft-theme-tree-plan",
            "mode": "plan",
            "profile": args.profile,
            "seed": SEED,
            "similarityLadder": LADDER,
            "linkages": list(LINKAGES),
            "pairFile": str(pair_file),
            "corpusFile": str(corpus_file),
            "out": str(out_file),
        }, indent=2))
        return 0

    try:
        return build(args.profile, args, pair_file, corpus_file, out_file)
    except WeftThemeTreeError as exc:
        print(json.dumps({"error": exc.code, "detail": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
