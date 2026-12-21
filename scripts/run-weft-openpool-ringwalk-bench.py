#!/usr/bin/env python3
"""Weft v2 Slice [N3]: Encoder-Agnostic Open-Pool (21,100-Passage) Dual-Substrate Ring Walk
& True Okapi BM25 / Semantic-Chunking Benchmark (CPU-only).

Evaluates Flat Proposer E vs. Proposer E + Weft v2 Dual-Substrate Multi-Hop Ring Walk
across:
  - True Okapi BM25 (k1=1.5, b=0.75)
  - Sublinear TF-IDF Cosine
  - sentence-transformers/all-MiniLM-L6-v2 (mean pooling)
  - Semantic-Chunked all-MiniLM-L6-v2 (embedding-boundary passage chunking)
  - Alibaba-NLP/gte-modernbert-base (CLS pooling)
  - BAAI/bge-large-en-v1.5 (CLS pooling + canonical search query prefix)

Three evaluation pools sharing the same one-shot CPU passage/question embeddings:
  1. Full 21,100-passage open pool (all 2,417 MuSiQue dev questions, stratified 2/3/4-hop)
     with 10,000-resample paired bootstrap 95% CIs for (E + Ring Walk) - Flat E.
  2. Exact 500-question / 9,998-paragraph pooled split (seed=20261203) matching
     run-weft-v2-prefix-cache-bench.py Section 7 Scope Boundary 3.
  3. 20-paragraph per-question closed pool (all 2,417 questions) side-by-side with
     results/weft-musique-dense-baseline/receipt.json.

Strictly CPU-only (CUDA_VISIBLE_DEVICES="-1" enforced before torch import), zero training,
zero tuning on MuSiQue dev, zero raw corpus text keys in receipts.
"""

from __future__ import annotations

import os

# STRICT ZERO-GPU GUARD (Windows requires "-1" rather than "" to hide CUDA from PyTorch);
# WEFT_ALLOW_GPU=1 opts in to leaving the GPU visible for an explicitly --device cuda run
if os.environ.get("WEFT_ALLOW_GPU") != "1":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("HF_HOME", "D:/weft-models/huggingface")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable  # noqa: E402

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import torch  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402

if torch.cuda.is_available() and os.environ.get("WEFT_ALLOW_GPU") != "1":
    raise RuntimeError("CUDA is still available despite CUDA_VISIBLE_DEVICES='-1'; refusing to touch GPU.")

torch.set_num_threads(4)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MUSIQUE_DEV = Path("D:/weft-v2-corpora/musique/musique_dev_eval.jsonl")
DEFAULT_COUNTERPART_DIR = Path("D:/weft-v2-corpora/musique/counterpart")
DEFAULT_OUT_DIR = ROOT / "results" / "weft-openpool-ringwalk-bench"

SEED = 20261203
KS = (5, 10)
BOOTSTRAP_RESAMPLES = 10000
MAX_TOKENS = 256

TOKEN_RE = re.compile(r"[a-z0-9]+")
NGRAM_TOK_RE = re.compile(r"[a-z0-9']+")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

# Deterministic Dual-Substrate patterns (aligned with scripts/run-weft-dual-judge-bench.py)
VAULT_AND_ID_RE = re.compile(
    r"(?:<pii:[a-z0-9_:.-]+>"
    r"|\bent:[a-z0-9_]+:[a-f0-9]{6,}\b"
    r"|\bcve-\d{4}-\d{4,7}\b"
    r"|\brfc[- ]?\d{3,5}\b"
    r"|\biso[- ]?\d{4,5}(?:-\d+)?\b"
    r"|\bsoc[- ]?[12]\b"
    r"|\bhipaa\b|\bgdpr\b|\bferpa\b|\bpci[- ]dss\b)",
    re.IGNORECASE,
)
BACKTICK_RE = re.compile(r"`([^`\n]{2,64})`")
LATEX_CMD_RE = re.compile(r"\\[a-zA-Z]{3,32}\b")
CLI_FLAG_RE = re.compile(r"(?:(?<=\s)|^)(--[a-zA-Z0-9][a-zA-Z0-9_-]{1,32})\b")
ERROR_SIG_RE = re.compile(
    r"\b(?:ora-\d{4,5}|sqlstate\[[a-z0-9]+\]|0x[0-9a-f]{4,16}|econn[a-z]+|enoent|eacces|eperm|etimedout|"
    r"eaddrinuse|segfault|sigsegv|sighup|sigkill|sigterm|oom-killer|"
    r"[a-z0-9_]*(?:exception|error|fault|panic|errno))\b",
    re.IGNORECASE,
)
CAMEL_IDENT_RE = re.compile(r"\b[A-Za-z]+[a-z0-9]*[A-Z][A-Za-z0-9]{1,32}\b")
SNAKE_IDENT_RE = re.compile(r"\b[a-zA-Z][a-zA-Z0-9]*(?:_[a-zA-Z0-9]+)+\b")
PATH_OR_FILE_RE = re.compile(
    r"(?:(?:/[a-zA-Z0-9._-]+){2,}|\b[a-zA-Z0-9_-]+\.(?:conf|cfg|ini|json|yaml|yml|xml|toml|lock|"
    r"service|socket|plist|htaccess|bashrc|zshrc|vimrc|ssh_config|sshd_config|py|js|ts|rs|go|java|"
    r"kt|cpp|hpp|sql|sh|tex|sty|cls|bib|gradle|apk|dll|exe|so)\b)",
    re.IGNORECASE,
)
WORD_TOKEN_RE = re.compile(r"\b[a-z][a-z0-9+-]{2,28}\b")
PROPER_SPAN_RE = re.compile(r"\b([A-Z][a-zA-Z0-9'-]{2,}(?:\s+[A-Z][a-zA-Z0-9'-]{2,})*)\b")
PAREN_STRIP_RE = re.compile(r"\s*\([^)]*\)\s*$")

GENERIC_STOP = set(
    "the and for with that this from have are not your you can but was were will would about into "
    "like get use how what when where which who whom whose why does did has had his her they them their "
    "there then than been being also just only some any all more most other such very much many each both "
    "want need using used work working works problem issue question answer example trying possible "
    "way make made making know help please thanks thank could should might must same different "
    "first second third new old good bad best better without within between after before while "
    "during under over above below through across because however therefore though although whether "
    "something anything nothing someone anyone everyone everything look looking find found give "
    "given take taken tell told show shown call called change changed check checked create created "
    "run running set setting try tried seem seems following here one two three four five six seven eight "
    "nine ten year years time people world state states city country part name place".split()
)

FORBIDDEN_TEXT_KEYS = {
    "text",
    "texta",
    "textb",
    "textpreview",
    "question",
    "expectedanswer",
    "paragraphtext",
    "paragraph_text",
    "answer",
    "body",
    "title",
    "content",
    "passage",
    "prompt",
    "rawtext",
}

ENCODER_SPECS: dict[str, dict[str, Any]] = {
    "minilm_l6": {
        "modelId": "sentence-transformers/all-MiniLM-L6-v2",
        "pooling": "mean",
        "queryPrefix": "",
        "batchSize": 64,
    },
    "gte_modernbert_base": {
        "modelId": "Alibaba-NLP/gte-modernbert-base",
        "pooling": "cls",
        "queryPrefix": "",
        "batchSize": 32,
    },
    "bge_large_en_v15": {
        "modelId": "BAAI/bge-large-en-v1.5",
        "pooling": "cls",
        "queryPrefix": "Represent this sentence for searching relevant passages: ",
        "batchSize": 32,
    },
}


# ---------------------------------------------------------------------------
# Integrity & Fail-Closed Text-Leak Guards
# ---------------------------------------------------------------------------

class TextLeakError(RuntimeError):
    """Raised when any forbidden raw corpus text key is found in a receipt payload."""


def assert_no_text_leak(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in FORBIDDEN_TEXT_KEYS:
                raise TextLeakError(f"Forbidden raw text key '{k}' at {path}")
            assert_no_text_leak(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            assert_no_text_leak(item, f"{path}[{idx}]")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_receipt_json(path: Path, payload: dict[str, Any]) -> str:
    assert_no_text_leak(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    path.write_text(raw, encoding="utf-8", newline="\n")
    return sha256_file(path)


# ---------------------------------------------------------------------------
# True Okapi BM25 (k1=1.5, b=0.75) — Sparse Vectorized Index
# ---------------------------------------------------------------------------

class OkapiBM25Index:
    """Exact Okapi BM25 (k1=1.5, b=0.75) sparse inverted index on CPU."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.n = len(texts)
        self.k1 = float(k1)
        self.b = float(b)
        self.vocab: dict[str, int] = {}

        doc_counters: list[Counter[str]] = []
        doc_lens = np.zeros(self.n, dtype=np.float64)
        df: Counter[str] = Counter()

        for i, text in enumerate(texts):
            toks = TOKEN_RE.findall(text.lower())
            c = Counter(toks)
            doc_counters.append(c)
            doc_lens[i] = float(len(toks))
            for term in c:
                df[term] += 1
                if term not in self.vocab:
                    self.vocab[term] = len(self.vocab)

        self.avgdl = float(doc_lens.mean()) if self.n > 0 and doc_lens.sum() > 0 else 1.0
        v_size = len(self.vocab)

        idf = np.zeros(v_size, dtype=np.float64)
        for term, tid in self.vocab.items():
            d_f = df[term]
            idf[tid] = math.log(1.0 + (self.n - d_f + 0.5) / (d_f + 0.5))
        self.idf = idf

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        for i, c in enumerate(doc_counters):
            dl_norm = self.k1 * (1.0 - self.b + self.b * (doc_lens[i] / self.avgdl))
            for term, tf in c.items():
                tid = self.vocab[term]
                w = idf[tid] * (tf * (self.k1 + 1.0)) / (tf + dl_norm)
                rows.append(i)
                cols.append(tid)
                vals.append(w)

        if rows:
            self.doc_mat = sp.coo_matrix(
                (vals, (rows, cols)),
                shape=(self.n, v_size),
                dtype=np.float64,
            ).tocsr()
        else:
            self.doc_mat = sp.csr_matrix((self.n, max(1, v_size)), dtype=np.float64)

    def _encode_queries(self, questions: list[str]) -> sp.csr_matrix:
        v_size = self.doc_mat.shape[1]
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        for qi, q in enumerate(questions):
            for term, q_tf in Counter(TOKEN_RE.findall(q.lower())).items():
                tid = self.vocab.get(term)
                if tid is not None:
                    rows.append(qi)
                    cols.append(tid)
                    vals.append(float(q_tf))
        if rows:
            return sp.coo_matrix(
                (vals, (rows, cols)),
                shape=(len(questions), v_size),
                dtype=np.float64,
            ).tocsr()
        return sp.csr_matrix((len(questions), v_size), dtype=np.float64)

    def score_query(self, question: str) -> np.ndarray:
        if self.n == 0:
            return np.zeros(0, dtype=np.float64)
        q_mat = self._encode_queries([question])
        return (self.doc_mat @ q_mat.T).toarray().ravel()

    def score_batch(self, questions: list[str]) -> np.ndarray:
        if self.n == 0 or not questions:
            return np.zeros((len(questions), self.n), dtype=np.float64)
        q_mat = self._encode_queries(questions)
        return (q_mat @ self.doc_mat.T).toarray()


# ---------------------------------------------------------------------------
# Deterministic Embedding-Boundary Semantic Passage Chunker
# ---------------------------------------------------------------------------

def split_sentences(text: str) -> list[str]:
    clean = text.strip()
    if not clean:
        return []
    parts = [s.strip() for s in SENT_SPLIT_RE.split(clean) if s.strip()]
    return parts if parts else [clean]


def semantic_passage_chunk(
    text: str,
    embed_fn: Callable[[list[str]], np.ndarray],
    drop_std: float = 0.5,
    min_drop_floor: float = 0.45,
) -> list[str]:
    """Split a passage at adjacent sentence embedding cosine drops (zero LLM / zero Neo4j)."""
    sents = split_sentences(text)
    if len(sents) <= 1:
        return sents if sents else [""]
    vecs = np.asarray(embed_fn(sents), dtype=np.float32)
    norms = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
    vecs = vecs / norms
    adj_cos = np.sum(vecs[:-1] * vecs[1:], axis=1)
    if len(adj_cos) >= 2 and float(adj_cos.std()) > 1e-6:
        tau = min(0.55, float(adj_cos.mean() - drop_std * adj_cos.std()))
    else:
        tau = float(min_drop_floor)

    chunks: list[str] = []
    buf = [sents[0]]
    for idx, sim in enumerate(adj_cos):
        if float(sim) < tau:
            chunks.append(" ".join(buf))
            buf = [sents[idx + 1]]
        else:
            buf.append(sents[idx + 1])
    if buf:
        chunks.append(" ".join(buf))
    return chunks


def build_semantic_chunks_batch(
    texts: list[str],
    encoder: "CPUEncoder",
    drop_std: float = 0.5,
    min_drop_floor: float = 0.45,
) -> tuple[list[str], list[int]]:
    """Batch-chunk all passages deterministically using one batched sentence embedding pass."""
    per_doc_sents: list[list[str]] = []
    flat_sents: list[str] = []
    spans: list[tuple[int, int]] = []
    for t in texts:
        sents = split_sentences(t)
        if not sents:
            sents = [""]
        per_doc_sents.append(sents)
        if len(sents) > 1:
            start = len(flat_sents)
            flat_sents.extend(sents)
            spans.append((start, len(flat_sents)))
        else:
            spans.append((-1, -1))

    # Deduplicate sentences before CPU encoding for speed
    uniq_sents = list(dict.fromkeys(flat_sents))
    sent_to_idx = {s: i for i, s in enumerate(uniq_sents)}
    uniq_vecs = encoder.embed(uniq_sents) if uniq_sents else np.zeros((0, 1), dtype=np.float32)

    chunk_texts: list[str] = []
    chunk_parent: list[int] = []
    for doc_i, (sents, (s_start, s_end)) in enumerate(zip(per_doc_sents, spans)):
        if len(sents) <= 1:
            chunk_texts.append(sents[0])
            chunk_parent.append(doc_i)
            continue
        idxs = [sent_to_idx[s] for s in flat_sents[s_start:s_end]]
        vecs = uniq_vecs[idxs]
        adj_cos = np.sum(vecs[:-1] * vecs[1:], axis=1)
        if len(adj_cos) >= 2 and float(adj_cos.std()) > 1e-6:
            tau = min(0.55, float(adj_cos.mean() - drop_std * adj_cos.std()))
        else:
            tau = float(min_drop_floor)

        buf = [sents[0]]
        for k, sim in enumerate(adj_cos):
            if float(sim) < tau:
                chunk_texts.append(" ".join(buf))
                chunk_parent.append(doc_i)
                buf = [sents[k + 1]]
            else:
                buf.append(sents[k + 1])
        if buf:
            chunk_texts.append(" ".join(buf))
            chunk_parent.append(doc_i)

    return chunk_texts, chunk_parent


# ---------------------------------------------------------------------------
# Dual-Substrate Anchor Extraction & Encoder-Agnostic Multi-Hop Ring Walk
# ---------------------------------------------------------------------------

def extract_technical_and_vault_anchors(text: str) -> dict[str, list[str]]:
    """Deterministic full-passage Substrate-1 (Vault/Formal IDs) & Substrate-2 extractor."""
    s1: set[str] = set()
    s2_sym: set[str] = set()
    s2_comp: set[str] = set()

    for m in VAULT_AND_ID_RE.finditer(text):
        tok = re.sub(r"\s+", "-", m.group(0).strip().lower().strip("<>"))
        if tok:
            s1.add(tok)

    for m in BACKTICK_RE.finditer(text):
        span = m.group(1).strip()
        low = span.lower()
        if 2 <= len(low) <= 40 and " " not in low:
            s2_sym.add(low)
        for sub in re.findall(r"[a-zA-Z_\\][a-zA-Z0-9_.:/-]{2,36}", span):
            s2_sym.add(sub.lower())

    for m in LATEX_CMD_RE.finditer(text):
        s2_sym.add(m.group(0).lower())
    for m in CLI_FLAG_RE.finditer(text):
        s2_sym.add(m.group(1).lower())
    for m in ERROR_SIG_RE.finditer(text):
        tok = m.group(0).lower()
        if tok not in ("error", "exception", "fault", "panic"):
            s2_sym.add(tok)
    for m in CAMEL_IDENT_RE.finditer(text):
        low = m.group(0).lower()
        if low not in GENERIC_STOP and len(low) >= 3:
            s2_sym.add(low)
    for m in SNAKE_IDENT_RE.finditer(text):
        low = m.group(0).lower()
        if len(low) >= 4:
            s2_sym.add(low)
    for m in PATH_OR_FILE_RE.finditer(text):
        raw = m.group(0).lower().strip("/")
        if raw:
            s2_sym.add(raw)
            tail = raw.rsplit("/", 1)[-1]
            if len(tail) >= 3:
                s2_sym.add(tail)

    words = [w for w in WORD_TOKEN_RE.findall(text.lower()) if w not in GENERIC_STOP]
    for w in words:
        if len(w) >= 4:
            s2_comp.add(w)
    for i in range(len(words) - 1):
        w1, w2 = words[i], words[i + 1]
        if len(w1) >= 3 and len(w2) >= 3:
            s2_comp.add(f"{w1} {w2}")

    if len(s2_comp) > 64:
        s2_comp = set(sorted(s2_comp, key=lambda x: (-len(x), x))[:64])

    return {
        "s1": sorted(s1),
        "s2_sym": sorted(s2_sym),
        "s2_comp": sorted(s2_comp),
        "s2": sorted(s2_sym | s2_comp),
    }


def _normalize_anchor_phrase(raw: str) -> str:
    return " ".join(NGRAM_TOK_RE.findall(raw.lower())).strip()


def _normalize_title_variants(title: str) -> list[str]:
    clean = title.strip()
    if not clean:
        return []
    variants: list[str] = []
    full = _normalize_anchor_phrase(clean)
    if full and len(full) >= 3 and full not in GENERIC_STOP:
        variants.append(full)
    stripped = PAREN_STRIP_RE.sub("", clean).strip()
    if stripped and stripped != clean:
        base = _normalize_anchor_phrase(stripped)
        if base and len(base) >= 3 and base not in GENERIC_STOP and base not in variants:
            variants.append(base)
    return variants


def _match_vocab_ngrams(text: str, vocab: set[str], max_n: int = 5) -> set[str]:
    toks = NGRAM_TOK_RE.findall(text.lower())
    n_tok = len(toks)
    found: set[str] = set()
    for i in range(n_tok):
        cur = toks[i]
        if cur in vocab:
            found.add(cur)
        end = min(n_tok, i + max_n)
        for j in range(i + 1, end):
            cur = f"{cur} {toks[j]}"
            if cur in vocab:
                found.add(cur)
    return found


def _build_bipartite_transition(
    doc_anchors: list[set[str]],
    doc_titles: list[set[str]],
    min_df: int,
    max_df_share: float,
    title_boost: float = 2.5,
) -> tuple[sp.csr_matrix, dict[str, int], dict[str, float]]:
    n = len(doc_anchors)
    df = Counter(a for anchors in doc_anchors for a in anchors)
    max_df = max(min_df, int(math.floor(max_df_share * n)))
    keep = {a for a, c in df.items() if min_df <= c <= max_df}
    idf = {a: math.log((n + 1.0) / (df[a] + 0.5)) for a in keep}
    a_id = {a: n + i for i, a in enumerate(sorted(keep))}

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for doc_i, anchors in enumerate(doc_anchors):
        t_set = doc_titles[doc_i]
        for a in anchors:
            aid = a_id.get(a)
            if aid is None:
                continue
            w = idf[a] * (title_boost if a in t_set else 1.0)
            rows.append(doc_i)
            cols.append(aid)
            vals.append(w)
            rows.append(aid)
            cols.append(doc_i)
            vals.append(w)

    total_nodes = n + len(a_id)
    if rows:
        adj = sp.coo_matrix((vals, (rows, cols)), shape=(total_nodes, total_nodes), dtype=np.float64).tocsr()
    else:
        adj = sp.csr_matrix((total_nodes, total_nodes), dtype=np.float64)
    row_sums = np.maximum(np.asarray(adj.sum(axis=1)).ravel(), 1e-12)
    walk = (sp.diags(1.0 / row_sums) @ adj).T.tocsr()
    return walk, a_id, idf


def _ppr_spread(walk: sp.csr_matrix, seed: np.ndarray, hops: int, alpha: float) -> np.ndarray:
    total = float(seed.sum())
    if total <= 0.0:
        return np.zeros(walk.shape[0], dtype=np.float64)
    s = seed / total
    p = s.copy()
    for _ in range(hops):
        p = alpha * s + (1.0 - alpha) * (walk @ p)
    return p


class DualSubstrateRingWalkIndex:
    """Encoder-agnostic Dual-Substrate Multi-Hop Bipartite PPR + Concentric Ring Walk index.

    Decouples the base proposer E (BM25, TF-IDF, MiniLM, ModernBERT, BGE, Semantic-Chunked)
    from corpus-level Dual-Substrate anchor graphs (Substrate 1 named/vault/title entities +
    Substrate 2 technical/compound anchors + high-precision Title-Entity bridge edges).

    Guarantees:
      - Zero regression on anchorless queries: lambda(0) == 0 -> exact Flat E ranking.
      - Encoder-agnostic scale invariance via robust top-M score normalization.
      - Multi-hop bridge rescue across 2, 3, and 4 hops via Union Candidate Pool +
        hop-saturated Title-Bridge & Bipartite PPR + iterative concentric ring-latch walk.
    """

    def __init__(
        self,
        texts: list[str],
        titles: list[str] | None = None,
        s1_docs: list[list[str]] | None = None,
        s2_docs: list[list[str]] | None = None,
        min_df: int = 2,
        max_df_share: float = 0.05,
        max_s2_df_share: float = 0.02,
        max_title_df_share: float = 0.02,
    ) -> None:
        self.n = len(texts)
        self.log_n = max(math.log(max(self.n, 2)), 1.0)
        self.min_df = min_df
        self.max_df_share = max_df_share

        # 1. Normalize passage title anchors
        if titles is None:
            titles = [t.split(". ", 1)[0] if ". " in t[:120] else "" for t in texts]
        self.doc_title_sets: list[set[str]] = [set(_normalize_title_variants(t)) for t in titles]

        title_to_owners: dict[str, list[int]] = defaultdict(list)
        for doc_i, tset in enumerate(self.doc_title_sets):
            for tv in tset:
                title_to_owners[tv].append(doc_i)

        # Keep non-degenerate title strings (at least 3 chars, not pure numbers)
        title_vocab = {
            tv for tv in title_to_owners
            if len(tv) >= 3 and not tv.isdigit() and tv not in GENERIC_STOP
        }

        # 2. Extract / normalize Substrate 1 & Substrate 2 per passage
        raw_s1_sets: list[set[str]] = []
        raw_s2_sets: list[set[str]] = []
        body_title_mentions: list[set[str]] = []

        for doc_i, text in enumerate(texts):
            ext = extract_technical_and_vault_anchors(text)
            s1_cur: set[str] = set()
            if s1_docs is not None:
                for e in s1_docs[doc_i]:
                    norm = _normalize_anchor_phrase(e)
                    if norm and len(norm) >= 2 and norm not in GENERIC_STOP:
                        s1_cur.add(norm)
            else:
                for m in PROPER_SPAN_RE.finditer(text):
                    norm = _normalize_anchor_phrase(m.group(1))
                    if norm and len(norm) >= 3 and norm not in GENERIC_STOP:
                        s1_cur.add(norm)
            for v in ext["s1"]:
                s1_cur.add(v)
            s1_cur.update(self.doc_title_sets[doc_i])

            # Exact corpus-internal title cross-reference matching inside passage text
            mentioned_titles = _match_vocab_ngrams(text, title_vocab, max_n=5)
            # Also include any S1 entity that matches a corpus title
            mentioned_titles |= (s1_cur & title_vocab)
            mentioned_titles -= self.doc_title_sets[doc_i]
            body_title_mentions.append(mentioned_titles)
            s1_cur.update(mentioned_titles)

            raw_s1_sets.append(s1_cur)
            if s2_docs is not None:
                raw_s2_sets.append(set(s2_docs[doc_i]))
            else:
                raw_s2_sets.append(set(ext["s2"]))

        # 3. Build high-precision Title-Bridge Passage Graph (W_title & adj_title)
        title_mention_df: Counter[str] = Counter()
        for doc_i in range(self.n):
            for tv in body_title_mentions[doc_i] | self.doc_title_sets[doc_i]:
                title_mention_df[tv] += 1
        max_title_df = max(2, int(math.floor(max_title_df_share * self.n))) if self.n >= 50 else max(2, int(math.floor(max_df_share * self.n)))
        kept_titles = {
            tv for tv, c in title_mention_df.items()
            if 1 <= c <= max_title_df and tv in title_to_owners
        }
        self.title_to_owners: dict[str, list[int]] = {tv: title_to_owners[tv] for tv in kept_titles}
        self.title_idf: dict[str, float] = {
            tv: math.log((self.n + 1.0) / (title_mention_df[tv] + 0.5))
            for tv in kept_titles
        }

        edge_accum: list[dict[int, float]] = [defaultdict(float) for _ in range(self.n)]
        for src_i, mentioned in enumerate(body_title_mentions):
            for tv in mentioned:
                if tv not in kept_titles:
                    continue
                owners = title_to_owners[tv]
                if len(owners) > 12:
                    continue
                w_fwd = self.title_idf[tv] / math.sqrt(len(owners))
                w_rev = 0.35 * w_fwd
                for dst_j in owners:
                    if dst_j == src_i:
                        continue
                    edge_accum[src_i][dst_j] += w_fwd
                    edge_accum[dst_j][src_i] += w_rev

        self.adj_title: list[list[tuple[int, float]]] = [[] for _ in range(self.n)]
        t_rows: list[int] = []
        t_cols: list[int] = []
        t_vals: list[float] = []
        for i in range(self.n):
            if not edge_accum[i]:
                continue
            top_nb = sorted(edge_accum[i].items(), key=lambda x: (-x[1], x[0]))[:24]
            max_w = top_nb[0][1]
            # Normalize local ring-latch weights to (0, 1] scaled by IDF confidence
            idf_scale = min(1.0, max_w / max(2.5, 0.55 * self.log_n))
            self.adj_title[i] = [(nb, (w / max_w) * idf_scale) for nb, w in top_nb]
            row_tot = sum(w for _, w in top_nb)
            for nb, w in top_nb:
                t_rows.append(nb)   # column-stochastic: W_title[nb, i] = P(i -> nb)
                t_cols.append(i)
                t_vals.append(w / max(row_tot, 1e-12))

        if t_rows:
            self.walk_title = sp.coo_matrix((t_vals, (t_rows, t_cols)), shape=(self.n, self.n), dtype=np.float64).tocsr()
        else:
            self.walk_title = sp.csr_matrix((self.n, self.n), dtype=np.float64)

        # 4. Build Substrate-1 & Substrate-2 Bipartite PPR graphs
        eff_min_df = min_df if self.n >= 30 else 1
        self.walk_s1, self.s1_id, self.s1_idf = _build_bipartite_transition(
            raw_s1_sets,
            self.doc_title_sets,
            min_df=eff_min_df,
            max_df_share=max_df_share,
            title_boost=2.5,
        )
        self.walk_s2, self.s2_id, self.s2_idf = _build_bipartite_transition(
            raw_s2_sets,
            [set() for _ in range(self.n)],
            min_df=eff_min_df,
            max_df_share=max_s2_df_share if self.n >= 100 else max_df_share,
            title_boost=1.0,
        )
        self.s1_vocab = set(self.s1_id.keys())
        self.s2_vocab = set(self.s2_id.keys())

    def extract_query_anchors(self, question: str) -> tuple[list[str], list[str]]:
        """Deterministically extract matched Substrate-1 & Substrate-2 anchors for a query."""
        ext = extract_technical_and_vault_anchors(question)
        s1_hits = _match_vocab_ngrams(question, self.s1_vocab, max_n=5)
        for v in ext["s1"]:
            if v in self.s1_vocab:
                s1_hits.add(v)
        for m in PROPER_SPAN_RE.finditer(question):
            norm = _normalize_anchor_phrase(m.group(1))
            if norm in self.s1_vocab:
                s1_hits.add(norm)
        s2_hits = [a for a in ext["s2"] if a in self.s2_vocab]
        return sorted(s1_hits), sorted(set(s2_hits))

    @staticmethod
    def _sat(p: np.ndarray, p_half: float) -> np.ndarray:
        p_pos = np.maximum(p, 0.0)
        return p_pos / (p_pos + p_half)

    def rank_query(
        self,
        base_scores: np.ndarray,
        q_s1: list[str],
        q_s2: list[str],
        top_k: int = 10,
        union_m: int = 100,
    ) -> dict[str, Any]:
        """Rank passages by combining scale-normalized base proposer scores with
        specificity-gated Dual-Substrate Multi-Hop PPR & Concentric Ring Walk."""
        scores = np.asarray(base_scores, dtype=np.float64).ravel()
        assert scores.shape[0] == self.n
        k_eff = min(top_k, self.n)

        # 1. Excess anchor specificity gate: guarantees lambda(0) == 0 (exact zero regression)
        idf_floor = min(3.2, 0.35 * self.log_n)
        norm_q_s1 = {_normalize_anchor_phrase(a) for a in q_s1 if a} | {a.lower() for a in q_s1 if a}
        hits_s1 = [a for a in norm_q_s1 if a in self.s1_id and self.s1_idf[a] > idf_floor]
        hits_s2 = [a for a in set(q_s2) if a in self.s2_id and self.s2_idf[a] > idf_floor]

        spec_s1 = float(sum(self.s1_idf[a] - idf_floor for a in hits_s1))
        spec_s2 = float(sum(self.s2_idf[a] - idf_floor for a in hits_s2))
        total_spec = spec_s1 + 0.5 * spec_s2

        if total_spec <= 0.0:
            order = np.argsort(-scores, kind="stable")[:k_eff]
            return {
                "ranked": [int(i) for i in order],
                "specificity": 0.0,
                "lambdaGate": 0.0,
                "hasAnyAnchor": False,
            }

        lambda_gate = float(np.clip(total_spec / max(1.5, 0.50 * self.log_n), 0.25, 1.0))

        # 2. Encoder-agnostic robust top-M score normalization (non-negative [0, 1] so tail bridges are not penalized)
        m_norm = min(200, self.n)
        if m_norm < self.n:
            top_m = np.argpartition(-scores, m_norm - 1)[:m_norm]
        else:
            top_m = np.arange(self.n)
        top_m_vals = scores[top_m]
        s_max = float(top_m_vals.max())
        s_med = float(np.median(top_m_vals))
        scale = max(s_max - s_med, 1e-6)
        z_base = np.clip((scores - s_med) / scale, 0.0, 1.0)

        # Top-S proposer seeds for encoder-guided bridge walk
        s_cnt = min(4, self.n)
        top_s = top_m[np.argsort(-scores[top_m], kind="stable")[:s_cnt]]
        z_s = z_base[top_s]
        w_s = np.exp((z_s - z_s.max()) / 0.25)
        w_s /= max(float(w_s.sum()), 1e-12)

        # 3. Multi-hop Title-Bridge propagation (3 passage hops = 4-hop chain coverage!)
        seed_t = np.zeros(self.n, dtype=np.float64)
        for doc_i, w in zip(top_s, w_s):
            seed_t[int(doc_i)] += 0.65 * float(w)
        title_hit_docs: list[tuple[int, float]] = []
        for a in hits_s1:
            owners = self.title_to_owners.get(a)
            if owners and len(owners) <= 10:
                wt = self.title_idf[a] / len(owners)
                for d in owners:
                    title_hit_docs.append((d, wt))
        if title_hit_docs:
            tot_th = sum(w for _, w in title_hit_docs)
            for d, w in title_hit_docs:
                seed_t[d] += 0.35 * (w / max(tot_th, 1e-12))
        else:
            seed_t /= max(float(seed_t.sum()), 1e-12)

        h1 = self.walk_title @ seed_t
        h2 = self.walk_title @ h1
        h3 = self.walk_title @ h2
        p_title = np.maximum.reduce(
            [
                self._sat(h1, 0.04),
                0.90 * self._sat(h2, 0.015),
                0.80 * self._sat(h3, 0.005),
            ]
        )

        # 4. Substrate-1 6-step Bipartite PPR (3 passage hops)
        seed_s1 = np.zeros(self.walk_s1.shape[0], dtype=np.float64)
        for doc_i, w in zip(top_s, w_s):
            seed_s1[int(doc_i)] += 0.55 * float(w)
        if hits_s1:
            tot_a1 = sum(self.s1_idf[a] for a in hits_s1)
            for a in hits_s1:
                seed_s1[self.s1_id[a]] += 0.45 * (self.s1_idf[a] / max(tot_a1, 1e-12))
        p_s1_raw = _ppr_spread(self.walk_s1, seed_s1, hops=6, alpha=0.35)[: self.n]
        sat_s1 = self._sat(p_s1_raw, 0.002)

        # 5. Substrate-2 4-step Bipartite PPR (technical/compound bridges)
        if hits_s2:
            seed_s2 = np.zeros(self.walk_s2.shape[0], dtype=np.float64)
            for doc_i, w in zip(top_s[:3], w_s[:3]):
                seed_s2[int(doc_i)] += 0.45 * float(w)
            tot_a2 = sum(self.s2_idf[a] for a in hits_s2)
            for a in hits_s2:
                seed_s2[self.s2_id[a]] += 0.55 * (self.s2_idf[a] / max(tot_a2, 1e-12))
            p_s2_raw = _ppr_spread(self.walk_s2, seed_s2, hops=4, alpha=0.45)[: self.n]
            sat_s2 = self._sat(p_s2_raw, 0.005)
        else:
            sat_s2 = np.zeros(self.n, dtype=np.float64)

        # 6. Union Candidate Pool (Bug A fix: never truncate to base top-50!)
        m_eff = min(union_m, self.n)
        if m_eff < self.n:
            pools = [
                np.argpartition(-z_base, m_eff - 1)[:m_eff],
                np.argpartition(-p_title, m_eff - 1)[:m_eff],
                np.argpartition(-sat_s1, m_eff - 1)[:m_eff],
            ]
            if hits_s2:
                pools.append(np.argpartition(-sat_s2, m_eff - 1)[:m_eff])
            cand = np.unique(np.concatenate(pools))
        else:
            cand = np.arange(self.n, dtype=np.int64)

        def base_unified(doc_id: int) -> float:
            return float(
                z_base[doc_id]
                + lambda_gate * (
                    0.75 * p_title[doc_id]
                    + 0.55 * sat_s1[doc_id]
                    + 0.15 * sat_s2[doc_id]
                )
            )

        active_base: dict[int, float] = {int(c): base_unified(int(c)) for c in cand}
        ring_bonus: dict[int, float] = {}
        node_depth: dict[int, int] = {}

        # 7. Iterative Concentric Ring-Walk Selection (opens next hop shell upon latching)
        selected: list[int] = []
        selected_set: set[int] = set()
        for _ in range(k_eff):
            best_doc = -1
            best_val = -1e18
            for d, bval in active_base.items():
                if d in selected_set:
                    continue
                val = bval + ring_bonus.get(d, 0.0)
                if val > best_val or (val == best_val and (best_doc < 0 or d < best_doc)):
                    best_val = val
                    best_doc = d
            if best_doc < 0:
                break
            selected.append(best_doc)
            selected_set.add(best_doc)
            cur_depth = node_depth.get(best_doc, 0)
            hop_decay = 0.90 ** cur_depth
            for nb, w_edge in self.adj_title[best_doc]:
                if nb in selected_set:
                    continue
                if nb not in active_base:
                    active_base[nb] = base_unified(nb)
                latch = lambda_gate * 0.65 * w_edge * hop_decay
                if latch > ring_bonus.get(nb, 0.0):
                    ring_bonus[nb] = latch
                prev_d = node_depth.get(nb)
                if prev_d is None or cur_depth + 1 < prev_d:
                    node_depth[nb] = cur_depth + 1

        return {
            "ranked": selected,
            "specificity": round(total_spec, 4),
            "lambdaGate": round(lambda_gate, 4),
            "hasAnyAnchor": True,
        }


# ---------------------------------------------------------------------------
# CPU Dense Encoder (Length-Sorted Batching + PyTorch CPU bfloat16 Autocast)
# ---------------------------------------------------------------------------

class CPUEncoder:
    """Strictly CPU-only Hugging Face encoder with canonical pooling and length-sorted batching."""

    def __init__(self, model_id: str, pooling: str = "mean", batch_size: int = 32, max_length: int = MAX_TOKENS) -> None:
        from transformers import AutoModel, AutoTokenizer

        assert not torch.cuda.is_available(), "CUDA must remain disabled."
        self.model_id = model_id
        self.pooling = pooling
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = torch.device("cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_id, local_files_only=True).to(self.device).eval()

    def embed(self, texts: list[str], progress_label: str | None = None) -> np.ndarray:
        n = len(texts)
        if n == 0:
            return np.zeros((0, 0), dtype=np.float32)

        # Length-sort by character length (tight proxy for token count) to minimize padding FLOPs
        order = sorted(range(n), key=lambda i: len(texts[i]))
        ordered_texts = [texts[i] for i in order]

        chunks: list[np.ndarray] = []
        t0 = time.perf_counter()
        done = 0
        with torch.inference_mode(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
            for s in range(0, n, self.batch_size):
                batch = ordered_texts[s : s + self.batch_size]
                enc = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                hidden = self.model(**enc).last_hidden_state.float()
                if self.pooling == "cls":
                    vec = hidden[:, 0]
                else:
                    mask = enc["attention_mask"].unsqueeze(-1).float()
                    vec = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                vec = torch.nn.functional.normalize(vec, dim=-1).numpy().astype(np.float32)
                chunks.append(vec)
                done += len(batch)
                if progress_label and (done == n or done % (self.batch_size * 50) == 0):
                    dt = time.perf_counter() - t0
                    rate = done / max(dt, 1e-6)
                    eta = (n - done) / max(rate, 1e-6)
                    print(
                        f"[{progress_label}] {done}/{n} ({100.0 * done / n:.1f}%) "
                        f"elapsed={dt:.1f}s eta={eta:.1f}s",
                        flush=True,
                    )

        stacked = np.vstack(chunks)
        restored = np.empty_like(stacked)
        for sorted_pos, orig_idx in enumerate(order):
            restored[orig_idx] = stacked[sorted_pos]
        return restored


# ---------------------------------------------------------------------------
# Metrics & 10,000-Resample Paired Bootstrap
# ---------------------------------------------------------------------------

def eval_retrieval_metrics(
    records: list[dict[str, Any]],
    preds_by_k: dict[int, list[list[int]]],
) -> tuple[dict[str, Any], dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Compute overall and per-hop allHopsHitRate & supportRecall, returning per-query arrays."""
    summary: dict[str, Any] = {}
    per_q_all_hops: dict[int, np.ndarray] = {}
    per_q_recall: dict[int, np.ndarray] = {}

    for k, preds in preds_by_k.items():
        recalls = np.zeros(len(records), dtype=np.float64)
        all_hops = np.zeros(len(records), dtype=np.float64)
        by_hop: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"recalls": [], "all_hops": []})

        for idx, (rec, pred) in enumerate(zip(records, preds)):
            sup = set(rec["sup_indices"])
            pred_set = set(pred[:k])
            r = len(sup & pred_set) / max(len(sup), 1)
            ah = 1.0 if sup.issubset(pred_set) else 0.0
            recalls[idx] = r
            all_hops[idx] = ah
            hk = f"{rec['hops']}-hop"
            by_hop[hk]["recalls"].append(r)
            by_hop[hk]["all_hops"].append(ah)

        per_q_all_hops[k] = all_hops
        per_q_recall[k] = recalls
        summary[f"k{k}"] = {
            "supportRecall": round(float(recalls.mean()), 4),
            "allHopsHitRate": round(float(all_hops.mean()), 4),
            "byHop": {
                hk: {
                    "count": len(vals["recalls"]),
                    "supportRecall": round(float(np.mean(vals["recalls"])), 4),
                    "allHopsHitRate": round(float(np.mean(vals["all_hops"])), 4),
                }
                for hk, vals in sorted(by_hop.items())
            },
        }
    return summary, per_q_all_hops, per_q_recall


def paired_bootstrap_ci(
    deltas: np.ndarray,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = SEED,
) -> dict[str, Any]:
    """Deterministic paired bootstrap 95% confidence interval for per-query metric deltas."""
    arr = np.asarray(deltas, dtype=np.float64).ravel()
    n = arr.shape[0]
    if n == 0:
        return {
            "n": 0,
            "resamples": n_resamples,
            "meanDelta": 0.0,
            "ci95Low": 0.0,
            "ci95High": 0.0,
            "better": 0,
            "worse": 0,
            "tied": 0,
            "pValueOneSided": 1.0,
        }
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples, dtype=np.float64)
    batch = 500
    for s in range(0, n_resamples, batch):
        b = min(batch, n_resamples - s)
        idx = rng.integers(0, n, size=(b, n))
        means[s : s + b] = arr[idx].mean(axis=1)

    lo, hi = np.percentile(means, [2.5, 97.5])
    better = int(np.sum(arr > 1e-12))
    worse = int(np.sum(arr < -1e-12))
    tied = int(n - better - worse)
    p_one_sided = float(np.mean(means <= 0.0))
    return {
        "n": int(n),
        "resamples": int(n_resamples),
        "meanDelta": round(float(arr.mean()), 6),
        "ci95Low": round(float(lo), 6),
        "ci95High": round(float(hi), 6),
        "better": better,
        "worse": worse,
        "tied": tied,
        "pValueOneSided": round(p_one_sided, 6),
    }


def top_k_indices(scores: np.ndarray, k: int) -> list[int]:
    n = scores.shape[0]
    k_eff = min(k, n)
    if k_eff < n:
        cand = np.argpartition(-scores, k_eff - 1)[:k_eff]
        cand = cand[np.argsort(-scores[cand], kind="stable")]
        return [int(i) for i in cand]
    return [int(i) for i in np.argsort(-scores, kind="stable")[:k_eff]]


# ---------------------------------------------------------------------------
# Corpus & Cached S1 Loader (Read-Only Reuse of Precomputed spaCy Entities)
# ---------------------------------------------------------------------------

def load_musique_open_corpus(
    dev_path: Path,
    counterpart_dir: Path,
) -> dict[str, Any]:
    """Load all 2,417 MuSiQue dev questions and 21,100 unique passages + cached S1 entities."""
    items = [json.loads(ln) for ln in dev_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    uniq_texts: list[str] = []
    uniq_titles: list[str] = []
    text_to_uid: dict[str, int] = {}

    item_uidx: list[list[int]] = []
    open_records: list[dict[str, Any]] = []
    closed_records: list[dict[str, Any]] = []

    for it in items:
        uids: list[int] = []
        for p in it["paragraphs"]:
            title = str(p.get("title", ""))
            full = f"{title}. {p['paragraphText']}"
            uid = text_to_uid.get(full)
            if uid is None:
                uid = len(uniq_texts)
                text_to_uid[full] = uid
                uniq_texts.append(full)
                uniq_titles.append(title)
            uids.append(uid)
        item_uidx.append(uids)
        open_records.append({
            "hops": int(it["hops"]),
            "sup_indices": [uids[i] for i in it["supportingParagraphIndices"]],
        })
        closed_records.append({
            "hops": int(it["hops"]),
            "sup_indices": list(it["supportingParagraphIndices"]),
        })

    # Map cached full-text spaCy S1 entities from counterpart/dual-anchor-cache/musique-dev-corpus.s1.jsonl
    corp_path = counterpart_dir / "musique-dev-corpus.jsonl"
    s1_cache_path = counterpart_dir / "dual-anchor-cache" / "musique-dev-corpus.s1.jsonl"
    legacy_cache_path = counterpart_dir / "entity-cache" / "musique-dev-corpus.ents.json"
    s1_docs: list[list[str]] | None = None
    s1_source = "deterministic_fallback"
    s1_sha256: str | None = None

    if corp_path.is_file() and (s1_cache_path.is_file() or legacy_cache_path.is_file()):
        corp_rows = [json.loads(ln) for ln in corp_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        cache_file = s1_cache_path if s1_cache_path.is_file() else legacy_cache_path
        ent_rows = [json.loads(ln) for ln in cache_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(corp_rows) == len(ent_rows):
            text_to_ents = {str(r["text"]): list(ents) for r, ents in zip(corp_rows, ent_rows)}
            matched = 0
            mapped: list[list[str]] = []
            for t in uniq_texts:
                e = text_to_ents.get(t)
                if e is not None:
                    matched += 1
                    mapped.append(e)
                else:
                    mapped.append([])
            if matched == len(uniq_texts):
                s1_docs = mapped
                s1_source = str(cache_file).replace("\\", "/")
                s1_sha256 = sha256_file(cache_file)

    return {
        "items": items,
        "questions": [str(it["question"]) for it in items],
        "uniq_texts": uniq_texts,
        "uniq_titles": uniq_titles,
        "text_to_uid": text_to_uid,
        "item_uidx": item_uidx,
        "open_records": open_records,
        "closed_records": closed_records,
        "s1_docs": s1_docs,
        "s1_source": s1_source,
        "s1_sha256": s1_sha256,
    }


def evaluate_pool_for_proposer(
    scores_mat: np.ndarray,
    records: list[dict[str, Any]],
    ring_index: DualSubstrateRingWalkIndex,
    query_anchors: list[tuple[list[str], list[str]]],
    bootstrap: bool = False,
    per_q_k10: dict[str, list[int]] | None = None,
) -> dict[str, Any]:
    """Evaluate Flat E vs. E + Dual-Substrate Ring Walk on one pool & score matrix.

    per_q_k10, when given, is filled with the per-question 0/1 all_hops@10 hit
    arrays for flat and ringWalk (opt-in; used by the walk-vs-iterative CI run).
    """
    n_q = len(records)
    flat_preds: dict[int, list[list[int]]] = {k: [] for k in KS}
    walk_preds: dict[int, list[list[int]]] = {k: [] for k in KS}
    max_k = max(KS)

    anchor_covered = 0
    for qi in range(n_q):
        row = scores_mat[qi]
        flat_top = top_k_indices(row, max_k)
        q_s1, q_s2 = query_anchors[qi]
        res = ring_index.rank_query(row, q_s1=q_s1, q_s2=q_s2, top_k=max_k)
        walk_top = res["ranked"]
        if res["hasAnyAnchor"]:
            anchor_covered += 1
        for k in KS:
            flat_preds[k].append(flat_top[:k])
            walk_preds[k].append(walk_top[:k])

    flat_metrics, flat_ah, flat_rec = eval_retrieval_metrics(records, flat_preds)
    walk_metrics, walk_ah, walk_rec = eval_retrieval_metrics(records, walk_preds)

    out: dict[str, Any] = {
        "flat": flat_metrics,
        "ringWalk": walk_metrics,
        "anchorCoverage": round(anchor_covered / max(n_q, 1), 6),
    }
    if per_q_k10 is not None:
        per_q_k10["flat"] = [int(v) for v in flat_ah[10]]
        per_q_k10["ringWalk"] = [int(v) for v in walk_ah[10]]
    if bootstrap:
        out["pairedBootstrap"] = {
            "allHopsAt10": paired_bootstrap_ci(walk_ah[10] - flat_ah[10]),
            "allHopsAt5": paired_bootstrap_ci(walk_ah[5] - flat_ah[5]),
            "supportRecallAt10": paired_bootstrap_ci(walk_rec[10] - flat_rec[10]),
            "byHopAllHopsAt10": {},
        }
        hops_arr = np.array([r["hops"] for r in records])
        for h in sorted(set(hops_arr.tolist())):
            mask = hops_arr == h
            out["pairedBootstrap"]["byHopAllHopsAt10"][f"{h}-hop"] = paired_bootstrap_ci(
                walk_ah[10][mask] - flat_ah[10][mask]
            )
    return out


# ---------------------------------------------------------------------------
# Markdown Report Generator (Zero Raw Corpus Text)
# ---------------------------------------------------------------------------

def render_report(receipt: dict[str, Any], receipt_sha256: str) -> str:
    lines: list[str] = []
    lines.append("# Weft v2 Slice [N3]: Encoder-Agnostic Open-Pool (21,100-Passage) Dual-Substrate Ring Walk & True Okapi BM25")
    lines.append("")
    lines.append(f"- **Receipt SHA-256**: `{receipt_sha256}`")
    lines.append(f"- **MuSiQue Dev Input SHA-256**: `{receipt['inputs']['musiqueDev']['sha256']}`")
    lines.append(f"- **Corpus**: `{receipt['inputs']['questionCount']}` answerable `2-4` hop questions, `{receipt['inputs']['distinctParagraphs']}` unique passages (`CPU-only`, `CUDA_VISIBLE_DEVICES=-1`, `torchThreads={receipt['torchThreads']}`).")
    lines.append(f"- **Zero GPU / Zero Training / Zero Raw Text**: `cudaAvailable={receipt['gates']['cudaAvailable']}`, `zeroTextInReceipt={receipt['gates']['zeroTextInReceipt']}`, `zeroDevTuning={receipt['gates']['zeroDevTuning']}`.")
    lines.append("")

    lines.append("## 1. Full 21,100-Passage Open Pool (`2,417` Questions): Flat Proposer E vs. E + Dual-Substrate Ring Walk")
    lines.append("")
    lines.append("| Base Proposer `E` | Flat `all_hops@10` | `+Ring Walk` `all_hops@10` | Delta (95% Bootstrap CI) | Flat `3-hop@10` | `+RW 3-hop@10` | Flat `4-hop@10` | `+RW 4-hop@10` | Flat `Rec@10` | `+RW Rec@10` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    open_res = receipt["openPool21100"]["proposers"]
    for pname, pdata in open_res.items():
        fk = pdata["flat"]["k10"]
        wk = pdata["ringWalk"]["k10"]
        ci = pdata["pairedBootstrap"]["allHopsAt10"]
        delta_str = f"{ci['meanDelta']:+.4f} `[{ci['ci95Low']:+.4f}, {ci['ci95High']:+.4f}]`"
        lines.append(
            f"| `{pname}` | {fk['allHopsHitRate']:.4f} | **{wk['allHopsHitRate']:.4f}** | {delta_str} "
            f"| {fk['byHop']['3-hop']['allHopsHitRate']:.4f} | **{wk['byHop']['3-hop']['allHopsHitRate']:.4f}** "
            f"| {fk['byHop']['4-hop']['allHopsHitRate']:.4f} | **{wk['byHop']['4-hop']['allHopsHitRate']:.4f}** "
            f"| {fk['supportRecall']:.4f} | **{wk['supportRecall']:.4f}** |"
        )
    lines.append("")

    lines.append("## 2. Historical Continuity: 500-Question / 9,998-Paragraph Pooled Split (`seed=20261203`)")
    lines.append("")
    lines.append("Directly compares against the legacy `run-weft-v2-prefix-cache-bench.py` prototype (`0.1280` `all_hops@10`, `0.0000` on `3-hop` and `4-hop`):")
    lines.append("")
    lines.append("| Base Proposer `E` | Flat `all_hops@10` | `+Ring Walk` `all_hops@10` | `+RW 2-hop@10` | `+RW 3-hop@10` | `+RW 4-hop@10` | `+RW Rec@10` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    p500 = receipt["pooled500Split"]["proposers"]
    for pname, pdata in p500.items():
        fk = pdata["flat"]["k10"]
        wk = pdata["ringWalk"]["k10"]
        lines.append(
            f"| `{pname}` | {fk['allHopsHitRate']:.4f} | **{wk['allHopsHitRate']:.4f}** "
            f"| {wk['byHop']['2-hop']['allHopsHitRate']:.4f} "
            f"| **{wk['byHop']['3-hop']['allHopsHitRate']:.4f}** "
            f"| **{wk['byHop']['4-hop']['allHopsHitRate']:.4f}** "
            f"| {wk['supportRecall']:.4f} |"
        )
    lines.append("")

    lines.append("## 3. Closed 20-Paragraph Per-Question Pool (`2,417` Questions)")
    lines.append("")
    lines.append("| Base Proposer `E` | Flat `all_hops@10` | `+Ring Walk` `all_hops@10` | Flat `4-hop@10` | `+RW 4-hop@10` | Flat `Rec@10` | `+RW Rec@10` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    c20 = receipt["closedPool20Para"]["proposers"]
    for pname, pdata in c20.items():
        fk = pdata["flat"]["k10"]
        wk = pdata["ringWalk"]["k10"]
        lines.append(
            f"| `{pname}` | {fk['allHopsHitRate']:.4f} | **{wk['allHopsHitRate']:.4f}** "
            f"| {fk['byHop']['4-hop']['allHopsHitRate']:.4f} | **{wk['byHop']['4-hop']['allHopsHitRate']:.4f}** "
            f"| {fk['supportRecall']:.4f} | **{wk['supportRecall']:.4f}** |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Weft v2 Slice [N3] Open-Pool Dual-Substrate Ring Walk Bench (CPU)")
    ap.add_argument("--musique-dev", type=Path, default=DEFAULT_MUSIQUE_DEV)
    ap.add_argument("--counterpart-dir", type=Path, default=DEFAULT_COUNTERPART_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--torch-threads", type=int, default=4)
    ap.add_argument(
        "--proposers",
        nargs="+",
        default=[
            "bm25_okapi",
            "tfidf",
            "minilm_l6",
            "semantic_chunked_minilm",
            "gte_modernbert_base",
            "bge_large_en_v15",
        ],
    )
    ap.add_argument(
        "--per-question-hits",
        type=Path,
        default=None,
        help="Opt-in path for a side receipt holding per-question 0/1 all_hops@10 hits "
        "(flat & ringWalk, open pool) per proposer; does not alter the main receipt.",
    )
    args = ap.parse_args()

    assert not torch.cuda.is_available(), "CUDA must remain disabled."
    torch.set_num_threads(args.torch_threads)
    t_start = time.perf_counter()

    print("Loading MuSiQue dev corpus & cached S1 entities...", flush=True)
    corpus = load_musique_open_corpus(args.musique_dev, args.counterpart_dir)
    items = corpus["items"]
    questions = corpus["questions"]
    uniq_texts = corpus["uniq_texts"]
    uniq_titles = corpus["uniq_titles"]
    item_uidx = corpus["item_uidx"]
    open_records = corpus["open_records"]
    closed_records = corpus["closed_records"]
    s1_docs = corpus["s1_docs"]
    n_q = len(items)
    n_u = len(uniq_texts)
    print(f"Loaded {n_q} questions, {n_u} unique passages (s1Source={corpus['s1_source']})", flush=True)

    # Build 21,100-passage Dual-Substrate Ring Walk index ONCE (encoder-agnostic)
    t_idx = time.perf_counter()
    open_ring_index = DualSubstrateRingWalkIndex(
        texts=uniq_texts,
        titles=uniq_titles,
        s1_docs=s1_docs,
        min_df=2,
        max_df_share=0.05,
        max_s2_df_share=0.02,
        max_title_df_share=0.02,
    )
    open_query_anchors = [open_ring_index.extract_query_anchors(q) for q in questions]
    print(
        f"Built 21,100-passage Dual-Substrate index in {time.perf_counter()-t_idx:.2f}s "
        f"(s1={len(open_ring_index.s1_id)}, s2={len(open_ring_index.s2_id)}, "
        f"titles={len(open_ring_index.title_to_owners)})",
        flush=True,
    )

    # Prepare exact 500-question / 9,998-paragraph pooled split (seed=20261203 matching run-weft-v2-prefix-cache-bench.py)
    rng = random.Random(SEED)
    sampled_idxs = sorted(rng.sample(range(n_q), min(500, n_q)))
    pool500_texts: list[str] = []
    pool500_titles: list[str] = []
    pool500_uids: list[int] = []
    pool500_s1: list[list[str]] | None = [] if s1_docs is not None else None
    pool500_records: list[dict[str, Any]] = []
    pool500_questions: list[str] = []
    for qi in sampled_idxs:
        it = items[qi]
        pool500_questions.append(questions[qi])
        offset = len(pool500_texts)
        for p, uid in zip(it["paragraphs"], item_uidx[qi]):
            pool500_texts.append(uniq_texts[uid])
            pool500_titles.append(uniq_titles[uid])
            pool500_uids.append(uid)
            if pool500_s1 is not None and s1_docs is not None:
                pool500_s1.append(s1_docs[uid])
        pool500_records.append({
            "hops": int(it["hops"]),
            "sup_indices": [offset + idx for idx in it["supportingParagraphIndices"]],
        })
    pool500_uids_arr = np.asarray(pool500_uids, dtype=np.int64)
    pool500_ring_index = DualSubstrateRingWalkIndex(
        texts=pool500_texts,
        titles=pool500_titles,
        s1_docs=pool500_s1,
        min_df=2,
        max_df_share=0.05,
        max_s2_df_share=0.02,
        max_title_df_share=0.02,
    )
    pool500_query_anchors = [pool500_ring_index.extract_query_anchors(q) for q in pool500_questions]
    print(f"Prepared 500-question pooled split: {len(pool500_texts)} paragraphs", flush=True)

    # Pre-build per-question 20-paragraph closed-pool Dual-Substrate indices (very fast: ~2s total for 2,417 x 20)
    t_cl = time.perf_counter()
    closed_indices: list[DualSubstrateRingWalkIndex] = []
    closed_q_anchors: list[tuple[list[str], list[str]]] = []
    for qi in range(n_q):
        uids = item_uidx[qi]
        c_texts = [uniq_texts[u] for u in uids]
        c_titles = [uniq_titles[u] for u in uids]
        c_s1 = [s1_docs[u] for u in uids] if s1_docs is not None else None
        c_idx = DualSubstrateRingWalkIndex(
            texts=c_texts,
            titles=c_titles,
            s1_docs=c_s1,
            min_df=1,
            max_df_share=0.35,
            max_s2_df_share=0.35,
            max_title_df_share=0.35,
        )
        closed_indices.append(c_idx)
        closed_q_anchors.append(c_idx.extract_query_anchors(questions[qi]))
    print(f"Built 2,417 closed 20-para Dual-Substrate indices in {time.perf_counter()-t_cl:.2f}s", flush=True)

    def eval_closed_pool(per_q_scores: list[np.ndarray]) -> dict[str, Any]:
        flat_preds: dict[int, list[list[int]]] = {k: [] for k in KS}
        walk_preds: dict[int, list[list[int]]] = {k: [] for k in KS}
        max_k = max(KS)
        covered = 0
        for qi, row in enumerate(per_q_scores):
            ft = top_k_indices(row, max_k)
            q_s1, q_s2 = closed_q_anchors[qi]
            res = closed_indices[qi].rank_query(row, q_s1=q_s1, q_s2=q_s2, top_k=max_k)
            wt = res["ranked"]
            if res["hasAnyAnchor"]:
                covered += 1
            for k in KS:
                flat_preds[k].append(ft[:k])
                walk_preds[k].append(wt[:k])
        fm, _, _ = eval_retrieval_metrics(closed_records, flat_preds)
        wm, _, _ = eval_retrieval_metrics(closed_records, walk_preds)
        return {"flat": fm, "ringWalk": wm, "anchorCoverage": round(covered / max(n_q, 1), 6)}

    open_results: dict[str, Any] = {}
    pool500_results: dict[str, Any] = {}
    closed_results: dict[str, Any] = {}
    model_meta: dict[str, Any] = {}
    timings: dict[str, float] = {}
    open_per_q: dict[str, dict[str, list[int]]] = {}

    def probe_per_q(key: str) -> dict[str, list[int]] | None:
        # Opt-in only: keep the default run identical to the original bench.
        return open_per_q.setdefault(key, {}) if args.per_question_hits else None

    requested = list(args.proposers)

    # --- 1. Lexical Proposers: True Okapi BM25 & Sublinear TF-IDF ---
    if "bm25_okapi" in requested:
        tp = time.perf_counter()
        print("Running proposer: bm25_okapi (k1=1.5, b=0.75)...", flush=True)
        bm_open = OkapiBM25Index(uniq_texts, k1=1.5, b=0.75)
        sc_open = bm_open.score_batch(questions)
        open_results["bm25_okapi"] = evaluate_pool_for_proposer(
            sc_open,
            open_records,
            open_ring_index,
            open_query_anchors,
            bootstrap=True,
            per_q_k10=probe_per_q("bm25_okapi"),
        )
        bm_500 = OkapiBM25Index(pool500_texts, k1=1.5, b=0.75)
        sc_500 = bm_500.score_batch(pool500_questions)
        pool500_results["bm25_okapi"] = evaluate_pool_for_proposer(
            sc_500, pool500_records, pool500_ring_index, pool500_query_anchors, bootstrap=False
        )
        cl_scores = [
            OkapiBM25Index([uniq_texts[u] for u in item_uidx[qi]], k1=1.5, b=0.75).score_query(questions[qi])
            for qi in range(n_q)
        ]
        closed_results["bm25_okapi"] = eval_closed_pool(cl_scores)
        timings["bm25_okapi"] = round(time.perf_counter() - tp, 2)
        print(
            f"  bm25_okapi open21k: flat={open_results['bm25_okapi']['flat']['k10']['allHopsHitRate']:.4f} "
            f"rw={open_results['bm25_okapi']['ringWalk']['k10']['allHopsHitRate']:.4f} "
            f"({timings['bm25_okapi']}s)",
            flush=True,
        )

    if "tfidf" in requested:
        tp = time.perf_counter()
        print("Running proposer: tfidf (sublinear_tf=True, ngram=(1,2))...", flush=True)
        vec_open = TfidfVectorizer(max_features=40000, sublinear_tf=True, ngram_range=(1, 2))
        p_mat_open = vec_open.fit_transform(uniq_texts)
        q_mat_open = vec_open.transform(questions)
        sc_open = (q_mat_open @ p_mat_open.T).toarray()
        open_results["tfidf"] = evaluate_pool_for_proposer(
            sc_open, open_records, open_ring_index, open_query_anchors, bootstrap=True
        )
        vec_500 = TfidfVectorizer(max_features=40000, sublinear_tf=True, ngram_range=(1, 2))
        p_mat_500 = vec_500.fit_transform(pool500_texts)
        q_mat_500 = vec_500.transform(pool500_questions)
        sc_500 = (q_mat_500 @ p_mat_500.T).toarray()
        pool500_results["tfidf"] = evaluate_pool_for_proposer(
            sc_500, pool500_records, pool500_ring_index, pool500_query_anchors, bootstrap=False
        )
        cl_scores = []
        for qi in range(n_q):
            v_c = TfidfVectorizer(max_features=4000, sublinear_tf=True)
            pm = v_c.fit_transform([uniq_texts[u] for u in item_uidx[qi]])
            qm = v_c.transform([questions[qi]])
            cl_scores.append((qm @ pm.T).toarray().ravel())
        closed_results["tfidf"] = eval_closed_pool(cl_scores)
        timings["tfidf"] = round(time.perf_counter() - tp, 2)
        print(
            f"  tfidf open21k: flat={open_results['tfidf']['flat']['k10']['allHopsHitRate']:.4f} "
            f"rw={open_results['tfidf']['ringWalk']['k10']['allHopsHitRate']:.4f} "
            f"({timings['tfidf']}s)",
            flush=True,
        )

    # --- 2. Dense Encoders (+ Semantic-Chunked MiniLM reusing MiniLM model) ---
    dense_order = [p for p in ("minilm_l6", "gte_modernbert_base", "bge_large_en_v15") if p in requested or (p == "minilm_l6" and "semantic_chunked_minilm" in requested)]
    for enc_key in dense_order:
        spec = ENCODER_SPECS[enc_key]
        tp = time.perf_counter()
        print(f"Loading CPU encoder: {enc_key} ({spec['modelId']}, pooling={spec['pooling']})...", flush=True)
        encoder = CPUEncoder(
            model_id=spec["modelId"],
            pooling=spec["pooling"],
            batch_size=spec["batchSize"],
            max_length=MAX_TOKENS,
        )
        q_texts_prefixed = [spec["queryPrefix"] + q for q in questions]
        q_vecs = encoder.embed(q_texts_prefixed, progress_label=f"{enc_key}:queries")

        if enc_key in requested:
            p_vecs = encoder.embed(uniq_texts, progress_label=f"{enc_key}:passages")
            model_meta[enc_key] = {
                "modelId": spec["modelId"],
                "pooling": spec["pooling"],
                "queryPrefix": spec["queryPrefix"] or None,
                "maxTokens": MAX_TOKENS,
                "precision": "cpu_bfloat16_autocast",
                "dim": int(p_vecs.shape[1]),
            }
            sc_open = (q_vecs @ p_vecs.T).astype(np.float64)
            open_results[enc_key] = evaluate_pool_for_proposer(
                sc_open,
                open_records,
                open_ring_index,
                open_query_anchors,
                bootstrap=True,
                per_q_k10=probe_per_q(enc_key),
            )
            # Reuse the EXACT same passage/question embeddings for the 500-q / 9,998-para split & 20-para closed pool!
            sc_500 = sc_open[np.ix_(sampled_idxs, pool500_uids_arr)]
            pool500_results[enc_key] = evaluate_pool_for_proposer(
                sc_500, pool500_records, pool500_ring_index, pool500_query_anchors, bootstrap=False
            )
            cl_scores = [sc_open[qi, item_uidx[qi]] for qi in range(n_q)]
            closed_results[enc_key] = eval_closed_pool(cl_scores)
            timings[enc_key] = round(time.perf_counter() - tp, 2)
            print(
                f"  {enc_key} open21k: flat={open_results[enc_key]['flat']['k10']['allHopsHitRate']:.4f} "
                f"rw={open_results[enc_key]['ringWalk']['k10']['allHopsHitRate']:.4f} "
                f"({timings[enc_key]}s)",
                flush=True,
            )
            del p_vecs, sc_open, sc_500

        if enc_key == "minilm_l6" and "semantic_chunked_minilm" in requested:
            ts = time.perf_counter()
            print("Running proposer: semantic_chunked_minilm (embedding-boundary chunking)...", flush=True)
            chunk_texts, chunk_parent = build_semantic_chunks_batch(uniq_texts, encoder)
            c_vecs = encoder.embed(chunk_texts, progress_label="semantic_chunked_minilm:chunks")
            # Max-chunk cosine per parent passage (exact standard semantic-chunked RAG retrieval)
            parent_to_chunks: list[list[int]] = [[] for _ in range(n_u)]
            for ci, pid in enumerate(chunk_parent):
                parent_to_chunks[pid].append(ci)
            sc_sem_open = np.full((n_q, n_u), -1e9, dtype=np.float32)
            # Compute in batches of 256 queries to keep peak RAM tiny
            chunk_parent_arr = np.asarray(chunk_parent, dtype=np.int64)
            for qs in range(0, n_q, 256):
                qe = min(n_q, qs + 256)
                c_sims = q_vecs[qs:qe] @ c_vecs.T  # (B, n_chunks)
                # Vectorized segment max over chunk_parent_arr
                block = np.full((qe - qs, n_u), -1e9, dtype=np.float32)
                for local_i in range(qe - qs):
                    np.maximum.at(block[local_i], chunk_parent_arr, c_sims[local_i])
                sc_sem_open[qs:qe] = block

            sc_sem_open_f64 = sc_sem_open.astype(np.float64)
            open_results["semantic_chunked_minilm"] = evaluate_pool_for_proposer(
                sc_sem_open_f64, open_records, open_ring_index, open_query_anchors, bootstrap=True
            )
            sc_sem_500 = sc_sem_open_f64[np.ix_(sampled_idxs, pool500_uids_arr)]
            pool500_results["semantic_chunked_minilm"] = evaluate_pool_for_proposer(
                sc_sem_500, pool500_records, pool500_ring_index, pool500_query_anchors, bootstrap=False
            )
            cl_sem_scores = [sc_sem_open_f64[qi, item_uidx[qi]] for qi in range(n_q)]
            closed_results["semantic_chunked_minilm"] = eval_closed_pool(cl_sem_scores)
            model_meta["semantic_chunked_minilm"] = {
                "modelId": spec["modelId"],
                "pooling": spec["pooling"],
                "chunkCount": len(chunk_texts),
                "meanChunksPerPassage": round(len(chunk_texts) / max(n_u, 1), 3),
                "aggregation": "max_chunk_cosine_per_passage",
            }
            timings["semantic_chunked_minilm"] = round(time.perf_counter() - ts, 2)
            print(
                f"  semantic_chunked_minilm ({len(chunk_texts)} chunks) open21k: "
                f"flat={open_results['semantic_chunked_minilm']['flat']['k10']['allHopsHitRate']:.4f} "
                f"rw={open_results['semantic_chunked_minilm']['ringWalk']['k10']['allHopsHitRate']:.4f} "
                f"({timings['semantic_chunked_minilm']}s)",
                flush=True,
            )
            del c_vecs, sc_sem_open, sc_sem_open_f64, sc_sem_500

        del encoder, q_vecs

    # Verify acceptance gates mechanically
    all_ci_positive = all(
        pdata["pairedBootstrap"]["allHopsAt10"]["ci95Low"] > 0.0
        for pdata in open_results.values()
    )
    all_beats_bm25 = True
    if "bm25_okapi" in open_results:
        bm25_flat_ah10 = open_results["bm25_okapi"]["flat"]["k10"]["allHopsHitRate"]
        all_beats_bm25 = all(
            pdata["ringWalk"]["k10"]["allHopsHitRate"] > bm25_flat_ah10
            for pdata in open_results.values()
        )
    all_3hop_4hop_above_zero = all(
        pdata["ringWalk"]["k10"]["byHop"]["3-hop"]["allHopsHitRate"] > 0.0
        and pdata["ringWalk"]["k10"]["byHop"]["4-hop"]["allHopsHitRate"] > 0.0
        for pdata in open_results.values()
    )

    receipt: dict[str, Any] = {
        "kind": "weft-openpool-ringwalk-bench-v1",
        "schemaVersion": 1,
        "seed": SEED,
        "torchThreads": args.torch_threads,
        "elapsedSec": round(time.perf_counter() - t_start, 2),
        "gates": {
            "cudaAvailable": bool(torch.cuda.is_available()),
            "zeroTextInReceipt": True,
            "zeroDevTuning": True,
            "allOpenPoolCi95Positive": all_ci_positive,
            "allRingWalkBeatFlatBm25": all_beats_bm25,
            "allOpenPool3Hop4HopAboveZero": all_3hop_4hop_above_zero,
        },
        "inputs": {
            "musiqueDev": {
                "path": str(args.musique_dev).replace("\\", "/"),
                "sha256": sha256_file(args.musique_dev),
            },
            "s1EntityCache": {
                "source": corpus["s1_source"],
                "sha256": corpus["s1_sha256"],
            },
            "questionCount": n_q,
            "distinctParagraphs": n_u,
            "pooled500Questions": len(sampled_idxs),
            "pooled500Paragraphs": len(pool500_texts),
            "scriptSha256": sha256_file(Path(__file__).resolve()),
        },
        "graphStats": {
            "openPool21100": {
                "s1AnchorsKept": len(open_ring_index.s1_id),
                "s2AnchorsKept": len(open_ring_index.s2_id),
                "titleAnchorsKept": len(open_ring_index.title_to_owners),
            },
            "pooled500Split": {
                "s1AnchorsKept": len(pool500_ring_index.s1_id),
                "s2AnchorsKept": len(pool500_ring_index.s2_id),
                "titleAnchorsKept": len(pool500_ring_index.title_to_owners),
            },
        },
        "models": model_meta,
        "timingsSec": timings,
        "openPool21100": {
            "questions": n_q,
            "passages": n_u,
            "bootstrapResamples": BOOTSTRAP_RESAMPLES,
            "proposers": open_results,
        },
        "pooled500Split": {
            "questions": len(sampled_idxs),
            "passages": len(pool500_texts),
            "legacyPrototypeRef": {
                "allHopsAt10": 0.128,
                "threeHopAt10": 0.0,
                "fourHopAt10": 0.0,
            },
            "proposers": pool500_results,
        },
        "closedPool20Para": {
            "questions": n_q,
            "paragraphsPerQuestion": 20,
            "proposers": closed_results,
        },
    }

    receipt_path = args.out_dir / "receipt.json"
    report_path = args.out_dir / "REPORT.md"
    receipt_sha = write_receipt_json(receipt_path, receipt)
    report_md = render_report(receipt, receipt_sha)
    report_path.write_text(report_md, encoding="utf-8", newline="\n")

    hits_sha = None
    if args.per_question_hits:
        hits_receipt: dict[str, Any] = {
            "kind": "weft-openpool-ringwalk-per-question-hits-v1",
            "schemaVersion": 1,
            "seed": SEED,
            "questionCount": n_q,
            # Hashes of the MuSiQue dev item ids, one per question in file order; the
            # iterative-retrieval scores file is keyed by questionIndex into that same order.
            "questionIdHashes": [
                hashlib.sha256(str(it["id"]).encode("utf-8")).hexdigest()[:16] for it in items
            ],
            "inputs": {"scriptSha256": sha256_file(Path(__file__).resolve())},
            "openPool21100": {"proposers": open_per_q},
        }
        hits_sha = write_receipt_json(Path(args.per_question_hits), hits_receipt)
        print(f"per-question hits receipt: {args.per_question_hits} sha256={hits_sha}", flush=True)

    print(
        json.dumps(
            {
                "receipt": str(receipt_path).replace("\\", "/"),
                "receiptSha256": receipt_sha,
                "report": str(report_path).replace("\\", "/"),
                "gates": receipt["gates"],
                "elapsedSec": receipt["elapsedSec"],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
