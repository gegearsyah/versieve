#!/usr/bin/env python3
"""Stage multi-domain Weft v2 corpora on D: and compile the Concentric-Ring diet.

CPU-only, read-only with respect to existing repository scripts and #83 GPU
artifacts. Writes staged corpora exclusively to `--out-dir` (default
`D:/weft-v2-corpora`) and a text-free receipt to `--receipt` (default
`results/weft-v2-corpora-receipts/receipt.json`).

Staged components:
  1. Ubuntu IRC Disentanglement (CC BY 4.0): train/dev linker pairs + held-out
     test disentanglement eval pool (100% log- and thread-disjoint).
  2. MuSiQue (CC BY 4.0): verified 2-4 hop decomposition chains & distractor
     evaluation sets (`musique_ans_v1.0_dev` + `train`).
  3. SWE-bench Lite (MIT): Issue <-> Patch/Commit cross-artifact eval pairs.
  4. Open Qur'anic Structural Symmetry Probe (<50 MB, zero-training eval only):
     Tanzil `quran-data.xml` (CC BY 3.0), QSAC (CC BY 4.0),
     `quran-bil-quran-connections` (Apache 2.0), plus numeric Farrin (2010)
     surah/verse ring-boundary indices (zero modification to Arabic text).
  5. LocalView (CC BY 4.0): Harvard Dataverse codebook + `meta_localview.parquet`
     plus resumable HTTP-Range downloader manifest for the 5.48 GB transcript
     tarballs (optional `--fetch-localview-transcripts`).
  6. Upgraded Weft v2 Concentric-Ring Training Diet (`weft-v2-ring-diet/`):
     SE SQA (with Ring 1 shared-raw-tag peers separated from Ring 2 hard
     negatives and Ring 3 zero-shared-tag negatives via `Posts.xml`) +
     Enron EDRM + Ubuntu IRC train/dev pairs matching `train-weft-specialist.py`
     `load_pairs()` contract.

Fail-closed contract: typed errors, exit code 2, JSON `{error, detail}` to
stderr, zero unit text in receipts or stdout, no receipt written on failure.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

DEFAULT_SEED = 20261203
EXPECTED_SE_POSTS_SHA256 = (
    "becafe0996839c75d9c579655d3e300006410eeeb62e8668ffb7f43400630942"
)
TAG_RE = re.compile(r"<([^<>]+)>")
DIFF_FILE_RE = re.compile(r"^diff --git a/(.+?) b/(.+?)$", re.MULTILINE)

SOURCES = {
    "ubuntu_irc": {
        "name": "Ubuntu IRC Disentanglement",
        "license": "CC BY 4.0",
        "citation": "Kummerfeld et al. (ACL 2019, arXiv:1810.11118)",
        "url": "https://codeload.github.com/jkkummerfeld/irc-disentanglement/zip/refs/heads/master",
    },
    "musique": {
        "name": "MuSiQue-Ans v1.0",
        "license": "CC BY 4.0",
        "citation": "Trivedi et al. (TACL 2022, arXiv:2108.00573)",
        "urls": {
            "musique_ans_v1.0_dev.jsonl": "https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/main/musique_ans_v1.0_dev.jsonl",
            "musique_ans_v1.0_train.jsonl": "https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/main/musique_ans_v1.0_train.jsonl",
        },
    },
    "swe_bench_lite": {
        "name": "SWE-bench Lite",
        "license": "MIT",
        "citation": "Jimenez et al. (ICLR 2024, arXiv:2310.06770)",
        "urls": {
            "dev-00000-of-00001.parquet": "https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite/resolve/main/data/dev-00000-of-00001.parquet",
            "test-00000-of-00001.parquet": "https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite/resolve/main/data/test-00000-of-00001.parquet",
        },
    },
    "quran_probe": {
        "name": "Open Quranic Structural Symmetry Probe (Zero-Training Eval Only)",
        "licenses": {
            "tanzil": "CC BY 3.0 (verbatim text invariant)",
            "qsac": "CC BY 4.0",
            "quran_bil_quran": "Apache 2.0",
        },
        "urls": {
            "quran-data.xml": "https://tanzil.net/res/text/metadata/quran-data.xml",
            "qsac-dataset.csv": "https://raw.githubusercontent.com/dev-ahmadbilal/quran-semantic-annotation-corpus/master/data/qsac-dataset.csv",
            "qsac-ontology.json": "https://raw.githubusercontent.com/dev-ahmadbilal/quran-semantic-annotation-corpus/master/data/qsac-ontology.json",
            "qsac-LICENSE": "https://raw.githubusercontent.com/dev-ahmadbilal/quran-semantic-annotation-corpus/master/LICENSE",
            "ar-tafseer-tahrir-al-tanwir-qbq.jsonl": "https://huggingface.co/datasets/ShahamFarooq/quran-bil-quran-connections/resolve/main/ar-tafseer-tahrir-al-tanwir-qbq.jsonl",
        },
    },
    "localview": {
        "name": "LocalView US Public Meetings Database",
        "license": "CC BY 4.0",
        "citation": "Barari & Simko (Scientific Data 2023, DOI:10.1038/s41597-023-02044-y, DVN/NJTBEM)",
        "urls": {
            "codebook.md": "https://dataverse.harvard.edu/api/access/datafile/14077924",
            "meta_localview.parquet": "https://dataverse.harvard.edu/api/access/datafile/14470001",
            "transcripts_localview_part1.tar": "https://dataverse.harvard.edu/api/access/datafile/14470003",
            "transcripts_localview_part2.tar": "https://dataverse.harvard.edu/api/access/datafile/14470004",
            "transcripts_localview_part3.tar": "https://dataverse.harvard.edu/api/access/datafile/14470005",
        },
        "expectedBytes": {
            "codebook.md": 6387,
            "meta_localview.parquet": 36373585,
            "transcripts_localview_part1.tar": 2134446080,
            "transcripts_localview_part2.tar": 2136033280,
            "transcripts_localview_part3.tar": 1211770880,
        },
    },
}


# ---------------------------------------------------------------------------
# Typed fail-closed errors
# ---------------------------------------------------------------------------

class WeftCorporaStageError(Exception):
    code = "WEFT_CORPORA_STAGE_ERROR"

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class InsufficientDiskSpace(WeftCorporaStageError):
    code = "WEFT_CORPORA_INSUFFICIENT_DISK_SPACE"


class DownloadFailed(WeftCorporaStageError):
    code = "WEFT_CORPORA_DOWNLOAD_FAILED"


class SchemaContractBroken(WeftCorporaStageError):
    code = "WEFT_CORPORA_SCHEMA_CONTRACT_BROKEN"


class ThreadSplitLeak(WeftCorporaStageError):
    code = "WEFT_CORPORA_THREAD_SPLIT_LEAK"


class LicenseTextLeak(WeftCorporaStageError):
    code = "WEFT_CORPORA_LICENSE_TEXT_LEAK"


# ---------------------------------------------------------------------------
# Low-level IO & integrity helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _assert_no_text_keys(obj, path: Path) -> None:
    forbidden = {
        "textA", "textB", "ayah_verse_text", "problem_statement",
        "paragraphText", "paragraph_text", "patch", "explanation",
    }
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in forbidden:
                raise LicenseTextLeak(f"refusing to write unit text field '{k}' to {path}")
            _assert_no_text_keys(v, path)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_text_keys(item, path)


def write_json(path: Path, payload) -> None:
    # Guard against accidental unit text inside receipt artifacts.
    _assert_no_text_keys(payload, path)
    serialized = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(serialized + "\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def check_disk_space(target_dir: Path, min_free_gb: float) -> float:
    probe = target_dir
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    free_gb = usage.free / (1024 ** 3)
    if free_gb < min_free_gb:
        raise InsufficientDiskSpace(
            f"{probe} has {free_gb:.2f} GB free, below required {min_free_gb:.2f} GB"
        )
    return round(free_gb, 3)


def download_file(
    url: str,
    dest: Path,
    *,
    expected_bytes: int | None = None,
    resume: bool = True,
    timeout: int = 60,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        if expected_bytes is None or dest.stat().st_size == expected_bytes:
            return dest

    part = dest.with_suffix(dest.suffix + ".part")
    curl_bin = shutil.which("curl.exe") or shutil.which("curl")
    if curl_bin:
        cmd = [
            curl_bin, "-L", "--fail", "-sS",
            "--retry", "3", "--connect-timeout", "20",
            "--speed-time", "30", "--speed-limit", "1024",
            "-A", "WeftV2-CorpusStager/1.0",
            "-o", str(part),
        ]
        if resume and part.is_file() and part.stat().st_size > 0:
            cmd.extend(["-C", "-"])
        cmd.append(url)
        try:
            subprocess.run(cmd, check=True, timeout=max(600, timeout * 10))
        except subprocess.SubprocessError as exc:
            raise DownloadFailed(f"curl failed fetching {url}: {exc}") from exc
    else:
        import requests

        existing = part.stat().st_size if (resume and part.is_file()) else 0
        headers = {"User-Agent": "WeftV2-CorpusStager/1.0", "Accept-Encoding": "identity"}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"

        try:
            with requests.get(url, headers=headers, stream=True, timeout=timeout) as resp:
                if existing > 0 and resp.status_code == 200:
                    mode = "wb"
                elif existing > 0 and resp.status_code == 206:
                    mode = "ab"
                elif resp.status_code in (200, 206):
                    mode = "wb"
                else:
                    raise DownloadFailed(f"HTTP {resp.status_code} fetching {url}")

                with part.open(mode) as fh:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            fh.write(chunk)
                            fh.flush()
        except requests.RequestException as exc:
            raise DownloadFailed(f"request error fetching {url}: {exc}") from exc

    if not part.is_file() or part.stat().st_size == 0:
        raise DownloadFailed(f"empty download from {url}")
    if expected_bytes is not None and part.stat().st_size != expected_bytes:
        raise DownloadFailed(
            f"byte size mismatch for {url}: got {part.stat().st_size}, expected {expected_bytes}"
        )
    part.replace(dest)
    return dest


# ---------------------------------------------------------------------------
# 1. Ubuntu IRC Disentanglement (CC BY 4.0)
# ---------------------------------------------------------------------------

class _UnionFind:
    def __init__(self, items: list[int]):
        self.parent = {x: x for x in items}

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def parse_irc_log(
    log_stem: str,
    ascii_text: str,
    annotation_text: str,
) -> tuple[dict[str, dict], dict[str, list[str]], dict]:
    """Parse one IRC log + reply-to DAG annotation into non-system units & threads."""
    lines = ascii_text.splitlines()
    edges: list[tuple[int, int]] = []
    annotated_nodes: set[int] = set()
    for raw in annotation_text.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        parts = raw.split()
        if len(parts) < 2:
            raise SchemaContractBroken(f"{log_stem}: malformed annotation line")
        u, v = int(parts[0]), int(parts[1])
        edges.append((u, v))
        annotated_nodes.add(u)
        annotated_nodes.add(v)

    if not annotated_nodes:
        raise SchemaContractBroken(f"{log_stem}: empty annotation graph")

    uf = _UnionFind(sorted(annotated_nodes))
    for u, v in edges:
        uf.union(u, v)

    comps: dict[int, list[int]] = defaultdict(list)
    for idx in sorted(annotated_nodes):
        if idx < 0 or idx >= len(lines):
            raise SchemaContractBroken(f"{log_stem}: annotation index {idx} out of bounds")
        comps[uf.find(idx)].append(idx)

    units: dict[str, dict] = {}
    threads: dict[str, list[str]] = {}
    sys_skipped = 0

    for root in sorted(comps):
        member_indices = sorted(comps[root])
        non_sys = []
        for idx in member_indices:
            text = " ".join(lines[idx].split())
            if not text or text.startswith("==="):
                sys_skipped += 1
                continue
            non_sys.append((idx, text))
        if not non_sys:
            continue
        thread_id = f"irc-{log_stem}-{root}"
        thread_units = []
        for idx, text in non_sys:
            uid = f"{log_stem}:{idx}"
            units[uid] = {
                "id": uid,
                "log": log_stem,
                "idx": idx,
                "thread": thread_id,
                "text": text,
            }
            thread_units.append(uid)
        threads[thread_id] = thread_units

    stats = {
        "totalLines": len(lines),
        "annotatedNodes": len(annotated_nodes),
        "dagEdges": len(edges),
        "nonSystemUnits": len(units),
        "systemMessagesSkipped": sys_skipped,
        "threads": len(threads),
    }
    return units, threads, stats


def parse_irc_gold_clusters(clusters_text: str) -> dict[str, list[list[int]]]:
    by_log: dict[str, list[list[int]]] = defaultdict(list)
    for line in clusters_text.splitlines():
        line = line.strip()
        if not line:
            continue
        stem, rest = line.split(":", 1)
        by_log[stem].append([int(x) for x in rest.split()])
    return dict(by_log)


def sample_irc_pairs(
    units: dict[str, dict],
    threads: dict[str, list[str]],
    side: str,
    cap_per_type: int,
    rng: random.Random,
    window_radius: int = 20,
) -> tuple[list[dict], dict]:
    """Sample positive, interleaved-window hard negative, and cross-log negative pairs."""
    # Positive: same thread
    pos_pool: list[tuple[str, str]] = []
    for tid in sorted(threads):
        m = threads[tid]
        if len(m) < 2:
            continue
        for i in range(len(m)):
            for j in range(i + 1, len(m)):
                pos_pool.append((m[i], m[j]))
    pos_k = min(cap_per_type, len(pos_pool))
    pos_pairs = pos_pool if pos_k == len(pos_pool) else rng.sample(pos_pool, pos_k)

    # Interleaved window negatives: same log, |idx_a - idx_b| <= window_radius, diff thread
    by_log: dict[str, list[dict]] = defaultdict(list)
    for uid in sorted(units):
        u = units[uid]
        by_log[u["log"]].append(u)
    win_pool: list[tuple[str, str]] = []
    for stem in sorted(by_log):
        ordered = sorted(by_log[stem], key=lambda u: u["idx"])
        n = len(ordered)
        for i in range(n):
            ua = ordered[i]
            for j in range(i + 1, n):
                ub = ordered[j]
                if ub["idx"] - ua["idx"] > window_radius:
                    break
                if ua["thread"] != ub["thread"]:
                    win_pool.append((ua["id"], ub["id"]))
    win_k = min(cap_per_type, len(win_pool))
    win_pairs = win_pool if win_k == len(win_pool) else rng.sample(win_pool, win_k)

    # Cross-log negatives: different logs
    logs = sorted(by_log)
    cross_pool_size = 0
    if len(logs) >= 2:
        total_u = sum(len(by_log[l]) for l in logs)
        cross_pool_size = (
            total_u * (total_u - 1) // 2
            - sum(len(by_log[l]) * (len(by_log[l]) - 1) // 2 for l in logs)
        )
    cross_k = min(cap_per_type, cross_pool_size)
    cross_pairs: list[tuple[str, str]] = []
    if cross_k > 0:
        seen_cross: set[tuple[str, str]] = set()
        # Weighted by log size for uniform sampling over cross-log pairs
        all_uids = sorted(units)
        draws = 0
        limit = max(2000 * cross_k, 100000)
        while len(cross_pairs) < cross_k and draws < limit:
            draws += 1
            ua_id, ub_id = rng.sample(all_uids, 2)
            if ua_id > ub_id:
                ua_id, ub_id = ub_id, ua_id
            if units[ua_id]["log"] == units[ub_id]["log"] or (ua_id, ub_id) in seen_cross:
                continue
            seen_cross.add((ua_id, ub_id))
            cross_pairs.append((ua_id, ub_id))

    if not pos_pairs or not win_pairs or not cross_pairs:
        raise SchemaContractBroken(
            f"IRC {side} produced empty pair pool: pos={len(pos_pairs)} win={len(win_pairs)} cross={len(cross_pairs)}"
        )

    rows: list[dict] = []
    specs = (
        ("irc-ring0-same-thread-positive", "positive", 0, pos_pairs),
        ("irc-ring2-interleaved-window-negative", "negative", 2, win_pairs),
        ("irc-ring3-cross-log-negative", "negative", 3, cross_pairs),
    )
    for pair_type, label, ring, pair_list in specs:
        for ordinal, (ua_id, ub_id) in enumerate(pair_list):
            ua, ub = units[ua_id], units[ub_id]
            if label == "positive" and ua["thread"] != ub["thread"]:
                raise SchemaContractBroken("IRC positive pair spans threads")
            if label == "negative" and ua["thread"] == ub["thread"]:
                raise SchemaContractBroken("IRC negative pair shares thread")
            rows.append({
                "id": f"irc-{side}-{pair_type}-{ordinal}",
                "textA": ua["text"],
                "textB": ub["text"],
                "label": label,
                "provenance": {
                    "themes": [f"ubuntu-irc:{ua['log']}", f"ubuntu-irc:{ub['log']}"],
                    "ring": ring,
                    "source": "ubuntu-irc",
                },
                "pairType": pair_type,
            })

    pool_info = {
        "pools": {
            "irc-ring0-same-thread-positive": len(pos_pool),
            "irc-ring2-interleaved-window-negative": len(win_pool),
            "irc-ring3-cross-log-negative": cross_pool_size,
        },
        "sampled": {
            "irc-ring0-same-thread-positive": len(pos_pairs),
            "irc-ring2-interleaved-window-negative": len(win_pairs),
            "irc-ring3-cross-log-negative": len(cross_pairs),
        },
    }
    return rows, pool_info


def _fetch_irc_repo(repo_dir: Path) -> str:
    """Download only annotated Ubuntu IRC splits via raw.githubusercontent.com."""
    import requests

    raw_base = "https://raw.githubusercontent.com/jkkummerfeld/irc-disentanglement/master/"
    tree_url = "https://api.github.com/repos/jkkummerfeld/irc-disentanglement/git/trees/master?recursive=1"
    repo_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "WeftV2-CorpusStager/1.0"})

    manifest_file = repo_dir / ".irc_tree_sha.txt"
    if not manifest_file.is_file():
        try:
            r = session.get(tree_url, timeout=30)
            r.raise_for_status()
            tree_json = r.json()
            commit_sha = str(tree_json.get("sha", "unknown"))
            needed = [
                "data/list.ubuntu.train.txt",
                "data/list.ubuntu.dev.txt",
                "data/gold.test.clusters.txt",
                "data/LICENSE-data.txt",
            ]
            for entry in tree_json.get("tree", []):
                p = entry.get("path", "")
                if p.startswith(("data/train/", "data/dev/", "data/test/")) and p.endswith(
                    (".ascii.txt", ".annotation.txt")
                ):
                    needed.append(p)
        except requests.RequestException as exc:
            raise DownloadFailed(f"GitHub tree fetch failed: {exc}") from exc

        def fetch_one(rel: str) -> None:
            dest = repo_dir / rel
            if dest.is_file() and dest.stat().st_size > 0:
                return
            dest.parent.mkdir(parents=True, exist_ok=True)
            resp = session.get(raw_base + rel, timeout=30)
            resp.raise_for_status()
            dest.write_bytes(resp.content)

        try:
            with ThreadPoolExecutor(max_workers=16) as pool:
                list(pool.map(fetch_one, needed))
        except requests.RequestException as exc:
            raise DownloadFailed(f"raw IRC download failed: {exc}") from exc
        manifest_file.write_text(commit_sha + "\n", encoding="utf-8")

    return manifest_file.read_text(encoding="utf-8").strip()


def stage_ubuntu_irc(
    out_dir: Path,
    seed: int,
    train_cap: int = 25000,
    eval_cap: int = 1000,
) -> dict:
    irc_dir = out_dir / "ubuntu-irc"
    repo_dir = out_dir / "raw" / "irc-disentanglement"
    commit_sha = _fetch_irc_repo(repo_dir)

    rng = random.Random(seed)
    split_units: dict[str, dict[str, dict]] = {"train": {}, "dev": {}, "test": {}}
    split_threads: dict[str, dict[str, list[str]]] = {"train": {}, "dev": {}, "test": {}}
    split_stats: dict[str, dict] = {}
    gold_test_clusters: dict[str, list[list[int]]] = {}

    def read_member(rel: str) -> str:
        p = repo_dir / rel
        if not p.is_file():
            raise DownloadFailed(f"missing IRC file: {p}")
        return p.read_text(encoding="utf-8", errors="replace")

    train_list = [l.split()[0] for l in read_member("data/list.ubuntu.train.txt").splitlines() if l.strip()]
    dev_list = [l.split()[0] for l in read_member("data/list.ubuntu.dev.txt").splitlines() if l.strip()]
    test_ascii = sorted(
        f"data/test/{p.name}" for p in (repo_dir / "data" / "test").glob("*.ascii.txt")
    )
    gold_test_clusters = parse_irc_gold_clusters(read_member("data/gold.test.clusters.txt"))

    for side, ascii_paths in (("train", train_list), ("dev", dev_list), ("test", test_ascii)):
        agg = Counter()
        for ascii_rel in ascii_paths:
            ann_rel = ascii_rel.replace(".ascii.txt", ".annotation.txt")
            stem = Path(ascii_rel).name.replace(".ascii.txt", "")
            u, t, st = parse_irc_log(stem, read_member(ascii_rel), read_member(ann_rel))
            split_units[side].update(u)
            split_threads[side].update(t)
            for k, v in st.items():
                agg[k] += v
        agg["logs"] = len(ascii_paths)
        split_stats[side] = dict(agg)

    # Disjointness assertions across train / dev / test
    tr_logs = {u["log"] for u in split_units["train"].values()}
    dv_logs = {u["log"] for u in split_units["dev"].values()}
    te_logs = {u["log"] for u in split_units["test"].values()}
    if (tr_logs & dv_logs) or (tr_logs & te_logs) or (dv_logs & te_logs):
        raise ThreadSplitLeak("Ubuntu IRC log overlap across train/dev/test splits")
    if (set(split_threads["train"]) & set(split_threads["dev"])) or (
        set(split_threads["train"]) & set(split_threads["test"])
    ):
        raise ThreadSplitLeak("Ubuntu IRC thread ID overlap across splits")

    train_rows, train_pool = sample_irc_pairs(
        split_units["train"], split_threads["train"], "train", train_cap, rng
    )
    dev_rows, dev_pool = sample_irc_pairs(
        split_units["dev"], split_threads["dev"], "dev", eval_cap, rng
    )
    test_rows, test_pool = sample_irc_pairs(
        split_units["test"], split_threads["test"], "test", eval_cap, rng
    )

    write_jsonl(irc_dir / "train.jsonl", train_rows)
    write_jsonl(irc_dir / "eval.jsonl", dev_rows)
    write_jsonl(irc_dir / "heldout_test_eval.jsonl", test_rows)

    # Save text-free held-out cluster index & full thread map (metadata only)
    test_meta = {
        "logs": sorted(te_logs),
        "goldClusterLinesTotal": sum(len(v) for v in gold_test_clusters.values()),
        "nonSystemThreadCount": len(split_threads["test"]),
        "nonSystemUnitCount": len(split_units["test"]),
        "threadUnitIds": split_threads["test"],
    }
    write_json(irc_dir / "heldout_test_threads.json", test_meta)

    return {
        "license": SOURCES["ubuntu_irc"]["license"],
        "url": SOURCES["ubuntu_irc"]["url"],
        "rawCommitSha": commit_sha,
        "splits": split_stats,
        "trainPairs": train_pool,
        "devPairs": dev_pool,
        "heldoutTestPairs": test_pool,
        "goldTestClusterCount": sum(len(v) for v in gold_test_clusters.values()),
        "files": {
            "train.jsonl": {"rows": len(train_rows), "sha256": sha256_file(irc_dir / "train.jsonl"), "bytes": (irc_dir / "train.jsonl").stat().st_size},
            "eval.jsonl": {"rows": len(dev_rows), "sha256": sha256_file(irc_dir / "eval.jsonl"), "bytes": (irc_dir / "eval.jsonl").stat().st_size},
            "heldout_test_eval.jsonl": {"rows": len(test_rows), "sha256": sha256_file(irc_dir / "heldout_test_eval.jsonl"), "bytes": (irc_dir / "heldout_test_eval.jsonl").stat().st_size},
            "heldout_test_threads.json": {"sha256": sha256_file(irc_dir / "heldout_test_threads.json")},
        },
        "gates": {"logDisjoint": True, "threadDisjoint": True, "testHeldOut": True},
    }


# ---------------------------------------------------------------------------
# 2. MuSiQue (CC BY 4.0)
# ---------------------------------------------------------------------------

def compile_musique_eval(raw_path: Path, out_eval_path: Path) -> dict:
    hop_counts = Counter()
    eval_rows = []
    supporting_counts = []
    total_paragraphs = 0
    for lineno, line in enumerate(raw_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        qid = str(item["id"])
        decomp = item.get("question_decomposition", [])
        paras = item.get("paragraphs", [])
        if not decomp or not paras:
            raise SchemaContractBroken(f"{raw_path.name}:{lineno} missing decomposition or paragraphs")
        hops = len(decomp)
        hop_counts[str(hops)] += 1
        sup_indices = [p["idx"] for p in paras if p.get("is_supporting")]
        dist_indices = [p["idx"] for p in paras if not p.get("is_supporting")]
        supporting_counts.append(len(sup_indices))
        total_paragraphs += len(paras)
        eval_rows.append({
            "id": qid,
            "hops": hops,
            "question": item["question"],
            "answer": item["answer"],
            "answerAliases": item.get("answer_aliases", []),
            "supportingParagraphIndices": sup_indices,
            "distractorParagraphIndices": dist_indices,
            "decompositionSteps": [
                {
                    "id": step["id"],
                    "question": step["question"],
                    "answer": step["answer"],
                    "paragraphSupportIdx": step.get("paragraph_support_idx"),
                }
                for step in decomp
            ],
            "paragraphs": [
                {
                    "idx": p["idx"],
                    "title": p.get("title", ""),
                    "paragraphText": p.get("paragraph_text", ""),
                    "isSupporting": bool(p.get("is_supporting", False)),
                }
                for p in paras
            ],
        })
    write_jsonl(out_eval_path, eval_rows)
    return {
        "questions": len(eval_rows),
        "byHops": dict(sorted(hop_counts.items())),
        "totalParagraphs": total_paragraphs,
        "meanSupportingParagraphs": round(sum(supporting_counts) / max(1, len(supporting_counts)), 4),
        "sha256": sha256_file(out_eval_path),
        "bytes": out_eval_path.stat().st_size,
    }


def stage_musique(out_dir: Path) -> dict:
    m_dir = out_dir / "musique"
    raw_dir = m_dir / "raw"
    files_info = {}
    for fname, url in SOURCES["musique"]["urls"].items():
        p = download_file(url, raw_dir / fname)
        files_info[fname] = {"sha256": sha256_file(p), "bytes": p.stat().st_size, "url": url}

    dev_stats = compile_musique_eval(raw_dir / "musique_ans_v1.0_dev.jsonl", m_dir / "musique_dev_eval.jsonl")
    train_stats = compile_musique_eval(raw_dir / "musique_ans_v1.0_train.jsonl", m_dir / "musique_train_eval.jsonl")
    return {
        "license": SOURCES["musique"]["license"],
        "rawFiles": files_info,
        "devCompiled": dev_stats,
        "trainCompiled": train_stats,
    }


# ---------------------------------------------------------------------------
# 3. SWE-bench Lite (MIT)
# ---------------------------------------------------------------------------

def summarize_patch(patch_text: str) -> str:
    files = DIFF_FILE_RE.findall(patch_text or "")
    changed = [f"a/{a} -> b/{b}" for a, b in files]
    header_lines = [
        ln for ln in (patch_text or "").splitlines()
        if ln.startswith(("diff --git ", "--- ", "+++ ", "@@ "))
    ][:40]
    summary = "Changed files: " + ", ".join(changed)
    if header_lines:
        summary += "\n" + "\n".join(header_lines)
    return summary.strip()


def compile_swebench_pairs(parquet_path: Path, side: str, seed: int) -> tuple[list[dict], dict]:
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path)
    cols = set(table.column_names)
    required = {"instance_id", "repo", "base_commit", "problem_statement", "patch"}
    if not required.issubset(cols):
        raise SchemaContractBroken(f"{parquet_path.name} missing columns {required - cols}")

    records = table.to_pylist()
    rng = random.Random(seed)
    by_repo: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_repo[str(rec["repo"])].append(rec)

    rows: list[dict] = []
    pos_count = 0
    same_repo_neg = 0
    cross_repo_neg = 0
    repos = sorted(by_repo)

    for idx, rec in enumerate(records):
        iid = str(rec["instance_id"])
        repo = str(rec["repo"])
        prob = " ".join(str(rec["problem_statement"]).split())
        patch_sum = summarize_patch(str(rec["patch"])) + f" [commit:{str(rec['base_commit'])[:12]}]"
        if not prob or not patch_sum:
            raise SchemaContractBroken(f"{iid}: empty problem_statement or patch")

        rows.append({
            "id": f"swebench-{side}-pos-{idx}",
            "textA": prob,
            "textB": patch_sum,
            "label": "positive",
            "provenance": {"themes": [repo, repo], "ring": 0, "source": "swe-bench-lite"},
            "pairType": "swebench-issue-to-patch-positive",
        })
        pos_count += 1

        peers = [p for p in by_repo[repo] if str(p["instance_id"]) != iid]
        if peers:
            neg = rng.choice(peers)
            neg_patch = summarize_patch(str(neg["patch"])) + f" [commit:{str(neg['base_commit'])[:12]}]"
            rows.append({
                "id": f"swebench-{side}-same-repo-neg-{idx}",
                "textA": prob,
                "textB": neg_patch,
                "label": "negative",
                "provenance": {"themes": [repo, repo], "ring": 2, "source": "swe-bench-lite"},
                "pairType": "swebench-same-repo-diff-issue-negative",
            })
            same_repo_neg += 1

        other_repos = [r for r in repos if r != repo]
        if other_repos:
            neg_r = rng.choice(other_repos)
            neg = rng.choice(by_repo[neg_r])
            neg_patch = summarize_patch(str(neg["patch"])) + f" [commit:{str(neg['base_commit'])[:12]}]"
            rows.append({
                "id": f"swebench-{side}-cross-repo-neg-{idx}",
                "textA": prob,
                "textB": neg_patch,
                "label": "negative",
                "provenance": {"themes": [repo, neg_r], "ring": 3, "source": "swe-bench-lite"},
                "pairType": "swebench-cross-repo-negative",
            })
            cross_repo_neg += 1

    return rows, {
        "instances": len(records),
        "repos": len(repos),
        "positivePairs": pos_count,
        "sameRepoNegatives": same_repo_neg,
        "crossRepoNegatives": cross_repo_neg,
        "totalPairs": len(rows),
    }


def stage_swe_bench(out_dir: Path, seed: int) -> dict:
    s_dir = out_dir / "swe-bench-lite"
    raw_dir = s_dir / "raw"
    raw_info = {}
    for fname, url in SOURCES["swe_bench_lite"]["urls"].items():
        p = download_file(url, raw_dir / fname)
        raw_info[fname] = {"sha256": sha256_file(p), "bytes": p.stat().st_size, "url": url}

    dev_rows, dev_stats = compile_swebench_pairs(raw_dir / "dev-00000-of-00001.parquet", "dev", seed)
    test_rows, test_stats = compile_swebench_pairs(raw_dir / "test-00000-of-00001.parquet", "test", seed + 1)
    write_jsonl(s_dir / "dev_eval_pairs.jsonl", dev_rows)
    write_jsonl(s_dir / "test_eval_pairs.jsonl", test_rows)
    return {
        "license": SOURCES["swe_bench_lite"]["license"],
        "rawFiles": raw_info,
        "dev": {**dev_stats, "sha256": sha256_file(s_dir / "dev_eval_pairs.jsonl")},
        "test": {**test_stats, "sha256": sha256_file(s_dir / "test_eval_pairs.jsonl")},
    }


# ---------------------------------------------------------------------------
# 4. Open Qur'anic Structural Symmetry Probe (<50 MB, zero-training eval only)
# ---------------------------------------------------------------------------

def build_farrin_ring_indices() -> dict:
    """Pure numeric verse/clause boundaries from Farrin (2010, The Muslim World 100:1)."""
    return {
        "schemaVersion": 1,
        "purpose": "Zero-training structural symmetry evaluation index (no Arabic text modified or redistributed)",
        "citation": "Farrin, R. K. (2010). Surat al-Baqara: A structural analysis. The Muslim World, 100(1), 17-32. DOI:10.1111/j.1478-1913.2009.01299.x",
        "surahAlBaqarah": {
            "surah": 2,
            "totalVerses": 286,
            "pattern": "A-B-C-D-X-D'-C'-B'-A'",
            "pivotVerse": 143,
            "sections": [
                {"slot": "A", "startAyah": 1, "endAyah": 20, "mirrorSlot": "A'", "role": "prologue_faith_vs_unbelief"},
                {"slot": "B", "startAyah": 21, "endAyah": 39, "mirrorSlot": "B'", "role": "creation_and_knowledge"},
                {"slot": "C", "startAyah": 40, "endAyah": 103, "mirrorSlot": "C'", "role": "prior_community_law_and_covenant"},
                {"slot": "D", "startAyah": 104, "endAyah": 141, "mirrorSlot": "D'", "role": "abrahamic_tests_and_precedent"},
                {"slot": "X", "startAyah": 142, "endAyah": 152, "mirrorSlot": "X", "role": "central_pivot_qibla_and_middle_community"},
                {"slot": "D'", "startAyah": 153, "endAyah": 177, "mirrorSlot": "D", "role": "community_tests_and_steadfastness"},
                {"slot": "C'", "startAyah": 178, "endAyah": 253, "mirrorSlot": "C", "role": "community_legislation_and_covenant"},
                {"slot": "B'", "startAyah": 254, "endAyah": 284, "mirrorSlot": "B", "role": "creation_power_knowledge_incl_2_255"},
                {"slot": "A'", "startAyah": 285, "endAyah": 286, "mirrorSlot": "A", "role": "epilogue_latch_belief_and_prayer"},
            ],
            "mirrorPairs": [["A", "A'"], ["B", "B'"], ["C", "C'"], ["D", "D'"]],
        },
        "ayatAlKursi": {
            "surah": 2,
            "ayah": 255,
            "clauseCount": 9,
            "pattern": "A-B-C-D-X-D'-C'-B'-A'",
            "pivotClause": 5,
            "clauses": [
                {"slot": "A", "clauseIndex": 1, "mirrorSlot": "A'"},
                {"slot": "B", "clauseIndex": 2, "mirrorSlot": "B'"},
                {"slot": "C", "clauseIndex": 3, "mirrorSlot": "C'"},
                {"slot": "D", "clauseIndex": 4, "mirrorSlot": "D'"},
                {"slot": "X", "clauseIndex": 5, "mirrorSlot": "X"},
                {"slot": "D'", "clauseIndex": 6, "mirrorSlot": "D"},
                {"slot": "C'", "clauseIndex": 7, "mirrorSlot": "C"},
                {"slot": "B'", "clauseIndex": 8, "mirrorSlot": "B"},
                {"slot": "A'", "clauseIndex": 9, "mirrorSlot": "A"},
            ],
            "mirrorPairs": [[1, 9], [2, 8], [3, 7], [4, 6]],
        },
    }


def parse_tanzil_metadata(xml_path: Path) -> dict:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    suras = root.findall(".//sura")
    rukus = root.findall(".//ruku")
    if len(suras) != 114:
        raise SchemaContractBroken(f"expected 114 suras in Tanzil XML, found {len(suras)}")
    return {
        "suras": len(suras),
        "rukus": len(rukus),
        "totalAyahs": sum(int(s.attrib["ayas"]) for s in suras),
        "juzs": len(root.findall(".//juz")),
        "hizbQuarters": len(root.findall(".//quarter")),
        "sajdas": len(root.findall(".//sajda")),
    }


def stage_quran_probe(out_dir: Path) -> dict:
    q_dir = out_dir / "quran-symmetry-probe"
    raw_dir = out_dir / "raw"
    q_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    files_info = {}
    for fname, url in SOURCES["quran_probe"]["urls"].items():
        if fname == "ar-tafseer-tahrir-al-tanwir-qbq.jsonl":
            legacy = q_dir / fname
            target = raw_dir / fname
            if legacy.is_file() and not target.is_file():
                legacy.replace(target)
            p = download_file(url, target)
        else:
            p = download_file(url, q_dir / fname)
        files_info[fname] = {"sha256": sha256_file(p), "bytes": p.stat().st_size, "url": url}

    tanzil_stats = parse_tanzil_metadata(q_dir / "quran-data.xml")

    # Parse QSAC CSV skipping leading `#` comment lines (without printing any text)
    qsac_lines = [
        ln for ln in (q_dir / "qsac-dataset.csv").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    qsac_reader = csv.DictReader(io.StringIO("\n".join(qsac_lines)))
    qsac_rows = list(qsac_reader)

    qbq_count = 0
    qbq_multi_ref = 0
    qbq_links: list[dict] = []
    for ln in (raw_dir / "ar-tafseer-tahrir-al-tanwir-qbq.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        obj = json.loads(ln)
        qbq_count += 1
        vkeys = obj.get("verse_keys", [])
        if len(vkeys) >= 2:
            qbq_multi_ref += 1
        qbq_links.append({
            "item_key": obj.get("item_key"),
            "verse_keys": vkeys,
            "num_occurrences": obj.get("num_occurrences", 0),
            "category": obj.get("category"),
        })
    qbq_links_path = q_dir / "qbq_verse_links.jsonl"
    write_jsonl(qbq_links_path, qbq_links)

    farrin_path = q_dir / "farrin_ring_boundaries.json"
    write_json(farrin_path, build_farrin_ring_indices())

    total_bytes = sum(p.stat().st_size for p in q_dir.rglob("*") if p.is_file())
    if total_bytes >= 50 * 1024 * 1024:
        raise SchemaContractBroken(f"Qur'anic probe exceeded 50 MB cap: {total_bytes} bytes")

    return {
        "zeroTrainingEvalOnly": True,
        "licenses": SOURCES["quran_probe"]["licenses"],
        "tanzilMetadata": tanzil_stats,
        "qsacRows": len(qsac_rows),
        "qbqConnections": {
            "rows": qbq_count,
            "multiVerseReferences": qbq_multi_ref,
            "compiledLinksSha256": sha256_file(qbq_links_path),
            "compiledLinksBytes": qbq_links_path.stat().st_size,
        },
        "farrinRingIndicesSha256": sha256_file(farrin_path),
        "totalProbeBytes": total_bytes,
        "rawFiles": files_info,
    }


# ---------------------------------------------------------------------------
# 5. LocalView (CC BY 4.0) — Codebook + Metadata + Resumable Transcript Manifest
# ---------------------------------------------------------------------------

def stage_localview(out_dir: Path, fetch_transcripts: bool = False) -> dict:
    lv_dir = out_dir / "localview"
    dl = {}
    for fname in ("codebook.md", "meta_localview.parquet"):
        url = SOURCES["localview"]["urls"][fname]
        exp = SOURCES["localview"]["expectedBytes"][fname]
        p = download_file(url, lv_dir / fname, expected_bytes=exp)
        dl[fname] = {"sha256": sha256_file(p), "bytes": p.stat().st_size, "url": url}

    import pyarrow.parquet as pq
    meta_table = pq.read_table(lv_dir / "meta_localview.parquet")
    meta_rows = meta_table.num_rows
    meta_cols = meta_table.column_names

    fetched_transcripts = {}
    if fetch_transcripts:
        for fname in (
            "transcripts_localview_part1.tar",
            "transcripts_localview_part2.tar",
            "transcripts_localview_part3.tar",
        ):
            url = SOURCES["localview"]["urls"][fname]
            exp = SOURCES["localview"]["expectedBytes"][fname]
            p = download_file(url, lv_dir / fname, expected_bytes=exp, timeout=180)
            fetched_transcripts[fname] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}

    manifest = {
        "license": SOURCES["localview"]["license"],
        "citation": SOURCES["localview"]["citation"],
        "resumeCommand": "python scripts/stage-weft-v2-corpora.py --fetch-localview-transcripts",
        "transcriptArchives": {
            fname: {
                "url": SOURCES["localview"]["urls"][fname],
                "expectedBytes": SOURCES["localview"]["expectedBytes"][fname],
                "downloaded": fname in fetched_transcripts,
            }
            for fname in (
                "transcripts_localview_part1.tar",
                "transcripts_localview_part2.tar",
                "transcripts_localview_part3.tar",
            )
        },
    }
    write_json(lv_dir / "localview_downloader_manifest.json", manifest)

    return {
        "license": SOURCES["localview"]["license"],
        "metadataRows": meta_rows,
        "metadataColumns": meta_cols,
        "downloadedFiles": dl,
        "fetchedTranscriptArchives": fetched_transcripts,
        "manifestSha256": sha256_file(lv_dir / "localview_downloader_manifest.json"),
    }


# ---------------------------------------------------------------------------
# 6. Stack Exchange Concentric-Ring Pair Compiler + Unified Diet Merger
# ---------------------------------------------------------------------------

def parse_se_question_tags(posts_xml: Path, needed_qids: set[str]) -> dict[str, set[str]]:
    """Stream Posts.xml to map questionKey ('post-<Id>') -> set of raw tags."""
    if not posts_xml.is_file():
        raise SchemaContractBroken(f"SE Posts.xml not found: {posts_xml}")
    qtags: dict[str, set[str]] = {}
    for _, elem in ET.iterparse(posts_xml, events=("end",)):
        if elem.tag != "row":
            continue
        post_type = elem.attrib.get("PostTypeId")
        pid = elem.attrib.get("Id")
        raw_tags = elem.attrib.get("Tags", "")
        elem.clear()
        if post_type != "1" or not pid:
            continue
        qkey = f"post-{pid}"
        if qkey not in needed_qids:
            continue
        if "|" in raw_tags:
            tags = {t for t in raw_tags.split("|") if t}
        else:
            tags = set(TAG_RE.findall(raw_tags))
        qtags[qkey] = tags
    missing = needed_qids - set(qtags)
    if missing:
        raise SchemaContractBroken(f"SE Posts.xml missing {len(missing)} question keys")
    return qtags


def build_se_ring_pairs_from_data(
    units: dict,
    threads: dict,
    splits: dict,
    qtags: dict[str, set[str]],
    seed: int,
    ring0_cap: int = 50000,
    ring1_cap: int = 25000,
    ring2_cap: int = 50000,
    ring3_cap: int = 25000,
    eval_scale: float = 0.04,
) -> tuple[list[dict], list[dict], dict]:
    """Compile SE concentric-ring pairs: Ring 0 pos, Ring 1 shared-raw-tag, Ring 2 same-theme, Ring 3 zero-shared-tag."""
    train_threads = set(splits["trainThreadKeys"])
    eval_threads = set(splits["evalThreadKeys"])
    if train_threads & eval_threads:
        raise ThreadSplitLeak("SE splits have overlapping train/eval threads")

    rng = random.Random(seed)
    side_caps = {
        "train": (ring0_cap, ring1_cap, ring2_cap, ring3_cap),
        "eval": (
            max(1, int(round(ring0_cap * eval_scale))),
            max(1, int(round(ring1_cap * eval_scale))),
            max(1, int(round(ring2_cap * eval_scale))),
            max(1, int(round(ring3_cap * eval_scale))),
        ),
    }

    # Map thread -> raw_tags via thread questionKey (fallback thread key)
    thread_raw_tags: dict[str, set[str]] = {}
    for tk, tinfo in threads.items():
        qkey = tinfo.get("questionKey", tk)
        thread_raw_tags[tk] = qtags.get(qkey, {tinfo["theme"]})

    all_rows: dict[str, list[dict]] = {"train": [], "eval": []}
    stats: dict[str, dict] = {}

    for side, allowed_threads in (("train", train_threads), ("eval", eval_threads)):
        c0, c1, c2, c3 = side_caps[side]
        side_units = {
            k: u for k, u in units.items()
            if u["thread"] in allowed_threads and str(u.get("text", "")).strip()
        }
        by_thread: dict[str, list[str]] = defaultdict(list)
        by_theme_thread: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        for k in sorted(side_units):
            u = side_units[k]
            by_thread[u["thread"]].append(k)
            by_theme_thread[u["theme"]][u["thread"]].append(k)

        # Ring 0: same thread positive
        r0_pool = [
            (ks[i], ks[j])
            for tid in sorted(by_thread)
            for ks in (by_thread[tid],)
            for i in range(len(ks))
            for j in range(i + 1, len(ks))
        ]
        r0_k = min(c0, len(r0_pool))
        r0_pairs = r0_pool if r0_k == len(r0_pool) else rng.sample(r0_pool, r0_k)

        # Ring 2: same compiled theme, different thread
        r2_thread_pairs = []
        r2_cum = []
        r2_size = 0
        for theme in sorted(by_theme_thread):
            tmap = by_theme_thread[theme]
            tids = sorted(tmap)
            for i in range(len(tids)):
                for j in range(i + 1, len(tids)):
                    w = len(tmap[tids[i]]) * len(tmap[tids[j]])
                    r2_thread_pairs.append((theme, tids[i], tids[j]))
                    r2_size += w
                    r2_cum.append(r2_size)

        import bisect
        r2_k = min(c2, r2_size)
        r2_seen: set[tuple[str, str]] = set()
        r2_pairs: list[tuple[str, str]] = []
        draws = 0
        limit = max(2000 * r2_k, 100000)
        while len(r2_pairs) < r2_k and draws < limit:
            draws += 1
            idx = bisect.bisect_right(r2_cum, rng.randrange(r2_size))
            theme, ta, tb = r2_thread_pairs[idx]
            ka = rng.choice(by_theme_thread[theme][ta])
            kb = rng.choice(by_theme_thread[theme][tb])
            pair = (ka, kb) if ka < kb else (kb, ka)
            if pair not in r2_seen:
                r2_seen.add(pair)
                r2_pairs.append(pair)

        # Ring 1: cross-theme threads that share >= 1 raw tag
        tag_to_threads: dict[str, list[str]] = defaultdict(list)
        for tid in sorted(by_thread):
            for tag in sorted(thread_raw_tags[tid]):
                tag_to_threads[tag].append(tid)
        # Filter tags spanning >= 2 distinct compiled themes
        shared_tags = [
            tag for tag in sorted(tag_to_threads)
            if len({side_units[by_thread[t][0]]["theme"] for t in tag_to_threads[tag]}) >= 2
        ]
        r1_k = c1 if shared_tags else 0
        r1_seen: set[tuple[str, str]] = set()
        r1_pairs: list[tuple[str, str]] = []
        draws = 0
        limit = max(3000 * max(1, r1_k), 150000)
        while len(r1_pairs) < r1_k and draws < limit and shared_tags:
            draws += 1
            tag = rng.choice(shared_tags)
            tlist = tag_to_threads[tag]
            ta, tb = rng.sample(tlist, 2)
            ka = rng.choice(by_thread[ta])
            kb = rng.choice(by_thread[tb])
            if side_units[ka]["theme"] == side_units[kb]["theme"]:
                continue
            pair = (ka, kb) if ka < kb else (kb, ka)
            if pair not in r1_seen:
                r1_seen.add(pair)
                r1_pairs.append(pair)

        # Ring 3: cross-theme threads sharing ZERO raw tags
        all_keys = sorted(side_units)
        r3_seen: set[tuple[str, str]] = set()
        r3_pairs: list[tuple[str, str]] = []
        draws = 0
        limit = max(3000 * c3, 150000)
        while len(r3_pairs) < c3 and draws < limit and len(all_keys) >= 2:
            draws += 1
            ka, kb = rng.sample(all_keys, 2)
            if ka > kb:
                ka, kb = kb, ka
            ua, ub = side_units[ka], side_units[kb]
            if ua["theme"] == ub["theme"]:
                continue
            if not thread_raw_tags[ua["thread"]].isdisjoint(thread_raw_tags[ub["thread"]]):
                continue
            if (ka, kb) not in r3_seen:
                r3_seen.add((ka, kb))
                r3_pairs.append((ka, kb))

        specs = (
            ("se-ring0-same-thread-positive", "positive", 0, r0_pairs),
            ("se-ring1-shared-raw-tag-peer-negative", "negative", 1, r1_pairs),
            ("se-ring2-same-theme-hard-negative", "negative", 2, r2_pairs),
            ("se-ring3-disjoint-theme-negative", "negative", 3, r3_pairs),
        )
        side_counts = {}
        for pair_type, label, ring, plist in specs:
            for ordinal, (ka, kb) in enumerate(plist):
                ua, ub = side_units[ka], side_units[kb]
                if ring == 0 and ua["thread"] != ub["thread"]:
                    raise SchemaContractBroken("SE Ring 0 crosses threads")
                if ring == 1 and (
                    ua["theme"] == ub["theme"]
                    or thread_raw_tags[ua["thread"]].isdisjoint(thread_raw_tags[ub["thread"]])
                ):
                    raise SchemaContractBroken("SE Ring 1 violates cross-theme shared-raw-tag rule")
                if ring == 2 and (ua["theme"] != ub["theme"] or ua["thread"] == ub["thread"]):
                    raise SchemaContractBroken("SE Ring 2 violates same-theme diff-thread rule")
                if ring == 3 and (
                    ua["theme"] == ub["theme"]
                    or not thread_raw_tags[ua["thread"]].isdisjoint(thread_raw_tags[ub["thread"]])
                ):
                    raise SchemaContractBroken("SE Ring 3 violates disjoint-raw-tag rule")
                all_rows[side].append({
                    "id": f"se-{side}-{pair_type}-{ordinal}",
                    "textA": ua["text"],
                    "textB": ub["text"],
                    "label": label,
                    "provenance": {
                        "themes": [ua["theme"], ub["theme"]],
                        "ring": ring,
                        "source": "se-sqa",
                    },
                    "pairType": pair_type,
                })
            side_counts[pair_type] = len(plist)
        stats[side] = side_counts

    return all_rows["train"], all_rows["eval"], stats


def validate_load_pairs_row(row: dict, lineno: int, filename: str) -> None:
    try:
        _ = str(row["id"])
        ta = str(row["textA"])
        tb = str(row["textB"])
        lbl = str(row["label"])
        themes = row["provenance"]["themes"]
        if len(themes) != 2 or not ta.strip() or not tb.strip() or lbl not in ("positive", "negative"):
            raise ValueError("invalid row fields or themes length")
    except Exception as exc:
        raise SchemaContractBroken(f"{filename}:{lineno}: load_pairs contract failed: {exc}") from exc


def build_ring_diet(
    out_dir: Path,
    se_corpus_dir: Path,
    se_posts_xml: Path,
    enron_dir: Path,
    irc_dir: Path,
    seed: int,
    se_ring_cap: int = 50000,
) -> dict:
    diet_dir = out_dir / "weft-v2-ring-diet"
    diet_dir.mkdir(parents=True, exist_ok=True)

    # Load SE corpus
    for req in ("units.json", "threads.json", "splits.json", "receipt.json"):
        if not (se_corpus_dir / req).is_file():
            raise SchemaContractBroken(f"missing SE corpus file: {se_corpus_dir / req}")
    units = json.loads((se_corpus_dir / "units.json").read_text(encoding="utf-8"))
    threads = json.loads((se_corpus_dir / "threads.json").read_text(encoding="utf-8"))
    splits = json.loads((se_corpus_dir / "splits.json").read_text(encoding="utf-8"))
    needed_qids = {t.get("questionKey", tk) for tk, t in threads.items()}

    posts_sha = sha256_file(se_posts_xml)
    if posts_sha != EXPECTED_SE_POSTS_SHA256:
        raise SchemaContractBroken(f"SE Posts.xml sha256 mismatch: {posts_sha}")
    qtags = parse_se_question_tags(se_posts_xml, needed_qids)

    se_train, se_eval, se_stats = build_se_ring_pairs_from_data(
        units,
        threads,
        splits,
        qtags,
        seed=seed,
        ring0_cap=se_ring_cap,
        ring1_cap=se_ring_cap // 2,
        ring2_cap=se_ring_cap,
        ring3_cap=se_ring_cap // 2,
    )

    # Verify Enron files exist
    enron_train = enron_dir / "train.jsonl"
    enron_eval = enron_dir / "eval.jsonl"
    if not enron_train.is_file() or not enron_eval.is_file():
        raise SchemaContractBroken(f"missing Enron train/eval jsonl in {enron_dir}")

    irc_train = irc_dir / "train.jsonl"
    irc_eval = irc_dir / "eval.jsonl"
    if not irc_train.is_file() or not irc_eval.is_file():
        raise SchemaContractBroken(f"missing Ubuntu IRC train/eval jsonl in {irc_dir}")

    enron_ring_map = {
        "enron-same-thread-positive": 0,
        "enron-same-user-different-thread-negative": 2,
        "enron-different-user-negative": 3,
    }

    merged_counts: dict[str, Counter] = {"train": Counter(), "eval": Counter()}
    ring_counts: dict[str, Counter] = {"train": Counter(), "eval": Counter()}
    source_counts: dict[str, Counter] = {"train": Counter(), "eval": Counter()}

    for side, se_rows, enron_path, irc_path in (
        ("train", se_train, enron_train, irc_train),
        ("eval", se_eval, enron_eval, irc_eval),
    ):
        out_path = diet_dir / f"{side}.jsonl"
        seen_ids: set[str] = set()
        lineno = 0
        with out_path.open("w", encoding="utf-8", newline="\n") as out_fh:
            def emit(row: dict) -> None:
                nonlocal lineno
                lineno += 1
                validate_load_pairs_row(row, lineno, out_path.name)
                rid = str(row["id"])
                if rid in seen_ids:
                    raise SchemaContractBroken(f"{out_path.name}: duplicate id {rid}")
                seen_ids.add(rid)
                out_fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
                merged_counts[side][str(row.get("pairType", "unknown"))] += 1
                ring_counts[side][str(row["provenance"].get("ring", "na"))] += 1
                source_counts[side][str(row["provenance"].get("source", "unknown"))] += 1

            for r in se_rows:
                emit(r)

            with enron_path.open("r", encoding="utf-8") as efh:
                for line in efh:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    pt = str(r.get("pairType", "unknown"))
                    r.setdefault("provenance", {})
                    r["provenance"]["ring"] = enron_ring_map.get(pt, 3)
                    r["provenance"]["source"] = "enron-edrm"
                    emit(r)

            with irc_path.open("r", encoding="utf-8") as ifh:
                for line in ifh:
                    if not line.strip():
                        continue
                    emit(json.loads(line))

    diet_receipt = {
        "kind": "weft-v2-ring-diet-v1",
        "schemaVersion": 1,
        "seed": seed,
        "trainerContract": {
            "consumer": "scripts/train-weft-specialist.py load_pairs()",
            "requiredFields": ["id", "textA", "textB", "label", "provenance.themes[2]"],
            "optionalFields": ["pairType", "provenance.ring", "provenance.source"],
            "labelMapping": "label == 'positive' -> 1.0, otherwise 0.0",
        },
        "seRingStats": se_stats,
        "sePostsSha256": posts_sha,
        "enronDir": str(enron_dir).replace("\\", "/"),
        "enronReceiptSha256": sha256_file(enron_dir / "receipt.json"),
        "merged": {
            side: {
                "rows": sum(merged_counts[side].values()),
                "byPairType": dict(sorted(merged_counts[side].items())),
                "byRing": dict(sorted(ring_counts[side].items())),
                "bySource": dict(sorted(source_counts[side].items())),
                "bytes": (diet_dir / f"{side}.jsonl").stat().st_size,
                "sha256": sha256_file(diet_dir / f"{side}.jsonl"),
            }
            for side in ("train", "eval")
        },
        "gates": {
            "loadPairsContractVerified": True,
            "idsUniquePerSide": True,
            "seSplitDisjoint": True,
            "seRing1SeparatedFromRing3": True,
            "ircTestHeldOut": True,
        },
    }
    write_json(diet_dir / "receipt.json", diet_receipt)
    return diet_receipt


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def run(args) -> int:
    out_dir = Path(args.out_dir)
    free_gb = check_disk_space(out_dir, args.min_free_gb)
    out_dir.mkdir(parents=True, exist_ok=True)

    irc_meta = stage_ubuntu_irc(
        out_dir, seed=args.seed, train_cap=args.irc_train_cap, eval_cap=args.irc_eval_cap
    )
    print(json.dumps({"stage": "ubuntu_irc", "status": "ok"}), file=sys.stderr, flush=True)
    musique_meta = stage_musique(out_dir)
    print(json.dumps({"stage": "musique", "status": "ok"}), file=sys.stderr, flush=True)
    swe_meta = stage_swe_bench(out_dir, seed=args.seed)
    print(json.dumps({"stage": "swe_bench_lite", "status": "ok"}), file=sys.stderr, flush=True)
    quran_meta = stage_quran_probe(out_dir)
    print(json.dumps({"stage": "quran_probe", "status": "ok"}), file=sys.stderr, flush=True)
    localview_meta = stage_localview(out_dir, fetch_transcripts=args.fetch_localview_transcripts)
    print(json.dumps({"stage": "localview", "status": "ok"}), file=sys.stderr, flush=True)
    diet_meta = build_ring_diet(
        out_dir=out_dir,
        se_corpus_dir=Path(args.se_corpus_dir),
        se_posts_xml=Path(args.se_posts),
        enron_dir=Path(args.enron_dir),
        irc_dir=out_dir / "ubuntu-irc",
        seed=args.seed,
        se_ring_cap=args.se_ring_cap,
    )

    receipt = {
        "kind": "weft-v2-corpora-stage-v1",
        "schemaVersion": 1,
        "seed": args.seed,
        "outDir": str(out_dir).replace("\\", "/"),
        "freeGbBeforeStage": free_gb,
        "freeGbAfterStage": check_disk_space(out_dir, 1.0),
        "components": {
            "ubuntuIrc": irc_meta,
            "musique": musique_meta,
            "sweBenchLite": swe_meta,
            "quranSymmetryProbe": quran_meta,
            "localview": localview_meta,
            "weftV2RingDiet": diet_meta,
        },
        "gates": {
            "zeroUnitTextInReceipt": True,
            "allHashesRecorded": True,
            "ubuntuIrcSplitsClean": irc_meta["gates"]["logDisjoint"] and irc_meta["gates"]["threadDisjoint"],
            "ringDietLoadPairsVerified": diet_meta["gates"]["loadPairsContractVerified"],
        },
    }
    write_json(Path(args.receipt), receipt)
    print(json.dumps({
        "kind": receipt["kind"],
        "dietTrainRows": diet_meta["merged"]["train"]["rows"],
        "dietEvalRows": diet_meta["merged"]["eval"]["rows"],
        "receipt": args.receipt,
    }))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="D:/weft-v2-corpora")
    parser.add_argument("--receipt", default="results/weft-v2-corpora-receipts/receipt.json")
    parser.add_argument("--se-corpus-dir", default="results/weft-se-corpus-sqa")
    parser.add_argument("--se-posts", default=r"C:\Users\GEYE ARDIANSYAH\Downloads\se-dumps\sqa\extracted\Posts.xml")
    parser.add_argument("--enron-dir", default="D:/enron-full/compiled/weft-enron-corpus-edrm")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--min-free-gb", type=float, default=10.0)
    parser.add_argument("--se-ring-cap", type=int, default=50000)
    parser.add_argument("--irc-train-cap", type=int, default=25000)
    parser.add_argument("--irc-eval-cap", type=int, default=1000)
    parser.add_argument("--fetch-localview-transcripts", action="store_true")
    args = parser.parse_args()
    try:
        return run(args)
    except WeftCorporaStageError as exc:
        print(json.dumps({"error": exc.code, "detail": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
