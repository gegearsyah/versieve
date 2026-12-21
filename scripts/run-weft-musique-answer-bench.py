#!/usr/bin/env python3
"""Does ring walk context beat flat context for answering MuSiQue questions?

Three arms share one encoder, one instruction prompt, one k and greedy decoding:
  (a) no context, (b) flat cosine top-k, (c) dual-substrate ring walk top-k.
Answers are scored by SQuAD normalised exact match, token F1 (max over gold
aliases) and whether any gold answer string occurs in the supplied context.

CPU by default (CUDA_VISIBLE_DEVICES="-1" before torch); --device cuda runs the
reader on one GPU in float16. Two threads, no training, no downloads, no
network. Data, encoder and reader come from local disk.
"""

from __future__ import annotations

import argparse
import os
import sys

_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
DEVICE = _pre.parse_known_args(sys.argv[1:])[0].device

if DEVICE == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("HF_HOME", "D:/weft-models/huggingface")  # MiniLM cache
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import string  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

if DEVICE == "cpu" and torch.cuda.is_available():
    raise RuntimeError("CUDA is visible despite CUDA_VISIBLE_DEVICES='-1'.")
torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = Path("D:/weft-v2-corpora/musique/musique_dev_eval.jsonl")
DEFAULT_READER = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_READER_CACHE = Path("D:/rtio-hf-cache")
DEFAULT_OUT_DIR = ROOT / "results" / "weft-public-multihop-bench"
ENCODER_NAME = "sentence-transformers/all-MiniLM-L6-v2"

INSTRUCTION = (
    "Answer the question using only the provided passages. "
    "Reply with a short answer only."
)
BENCH_PATH = ROOT / "scripts" / "run-weft-openpool-ringwalk-bench.py"
ARMS = ("noContext", "flatCosine", "ringWalk")


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def refuse_gpu(call: Any, *args: Any, **kwargs: Any) -> Any:
    """Run a call from the imported CPU-only bench that refuses to start when a GPU
    exists. The imported bench hides every GPU at import and then asks torch whether
    one exists; asked with them hidden, torch remembers "no GPU" for the whole
    process. So the question is answered here without asking torch."""
    torch_is_available = torch.cuda.is_available
    torch.cuda.is_available = lambda: False
    try:
        return call(*args, **kwargs)
    finally:
        torch.cuda.is_available = torch_is_available


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(pred: str, aliases: list[str]) -> float:
    p = normalize_answer(pred)
    return float(any(p == normalize_answer(a) for a in aliases))


def token_f1(pred: str, aliases: list[str]) -> float:
    pt = normalize_answer(pred).split()
    best = 0.0
    for alias in aliases:
        gt = normalize_answer(alias).split()
        common = Counter(pt) & Counter(gt)
        num = sum(common.values())
        if num == 0:
            continue
        precision = num / len(pt)
        recall = num / len(gt)
        best = max(best, 2 * precision * recall / (precision + recall))
    return best


def answer_in_context(aliases: list[str], context: str) -> bool:
    low = context.lower()
    return any(a.strip().lower() in low for a in aliases if a.strip())


def render_messages(question: str, passages: list[str]) -> tuple[list[dict[str, str]], str]:
    if passages:
        context = "Passages:\n" + "\n".join(
            f"[{i + 1}] {text}" for i, text in enumerate(passages)
        )
    else:
        context = "Passages: none."
    user = f"{context}\n\nQuestion: {question}"
    messages = [
        {"role": "system", "content": INSTRUCTION},
        {"role": "user", "content": user},
    ]
    return messages, context


def stratified_sample(hops: list[int], limit: int, seed: int) -> list[int]:
    n = len(hops)
    if limit <= 0 or limit >= n:
        return list(range(n))
    rng = random.Random(seed)
    buckets: dict[int, list[int]] = {}
    for i, h in enumerate(hops):
        buckets.setdefault(int(h), []).append(i)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    keys = sorted(buckets)
    picked: list[int] = []
    while len(picked) < limit:
        progressed = False
        for h in keys:
            if buckets[h] and len(picked) < limit:
                picked.append(buckets[h].pop())
                progressed = True
        if not progressed:
            break
    return sorted(picked)


def load_passage_vectors(counterpart_dir: Path, uniq_texts: list[str], encoder: Any) -> np.ndarray:
    cache_path = (
        counterpart_dir
        / "vec-cache-sentence-transformers--all-MiniLM-L6-v2"
        / "musique-dev-corpus.fp16.npy"
    )
    corpus_path = counterpart_dir / "musique-dev-corpus.jsonl"
    if cache_path.is_file() and corpus_path.is_file():
        rows = [
            json.loads(line)
            for line in corpus_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        text_to_row = {str(r["text"]): i for i, r in enumerate(rows)}
        arr = np.load(cache_path)
        if arr.shape[0] == len(rows) and all(t in text_to_row for t in uniq_texts):
            order = [text_to_row[t] for t in uniq_texts]
            return arr[order].astype(np.float32)
    return encoder.embed(uniq_texts, progress_label="passages")


def resolve_reader(model_arg: str, cache_dir: Path) -> Path:
    path = Path(model_arg)
    if path.exists():
        return path
    key = model_arg.replace("/", "--")
    snapshots = sorted((cache_dir / "hub" / f"models--{key}" / "snapshots").glob("*"))
    assert snapshots, f"Reader model not found on disk: {model_arg}"
    return snapshots[-1]


def load_answered_rows(path: Path) -> dict[int, dict[str, Any]]:
    """Rows saved by an earlier run, keyed by question index. A torn final line is dropped."""
    if not path.is_file():
        return {}
    answered: dict[int, dict[str, Any]] = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
            continue  # torn final line from an interrupted run
        answered[int(row["questionIndex"])] = row
    return answered


def check_resume_config(path: Path, config: dict[str, Any]) -> None:
    """Refuse to resume a scores file that was started with other settings."""
    if path.is_file() and json.loads(path.read_text(encoding="utf-8")) != config:
        raise RuntimeError(
            f"{path.name} was written with other settings; move it away before resuming."
        )
    path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def append_score_row(fh, row: dict[str, Any]) -> None:
    fh.write(json.dumps(row, sort_keys=True) + "\n")
    fh.flush()


def main() -> int:
    ap = argparse.ArgumentParser(
        description="MuSiQue answer quality: no context vs flat vs ring walk (CPU by default)"
    )
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--reader-model", default=DEFAULT_READER)
    ap.add_argument("--reader-cache-dir", type=Path, default=DEFAULT_READER_CACHE)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--question-limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--torch-threads", type=int, default=2)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = ap.parse_args()
    assert args.torch_threads <= 2, "Use at most two torch threads."
    torch.set_num_threads(args.torch_threads)
    t_start = time.perf_counter()

    counterpart_dir = args.data.parent / "counterpart"
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    open_mod = refuse_gpu(load_module, "weft_openpool", BENCH_PATH)
    # Put the GPUs back; CUDA has not started yet.
    if cuda_visible is None:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda_visible
    torch.set_num_threads(args.torch_threads)
    assert torch.cuda.is_available() == (DEVICE == "cuda"), "Unexpected GPU visibility"

    corpus = open_mod.load_musique_open_corpus(args.data, counterpart_dir)
    items = corpus["items"]
    uniq_texts = corpus["uniq_texts"]
    uniq_titles = corpus["uniq_titles"]
    item_uidx = corpus["item_uidx"]
    n_all = len(items)
    hops = [int(it["hops"]) for it in items]

    sample = stratified_sample(hops, args.question_limit, args.seed)
    sample_set = set(sample)
    print(
        f"Loaded {n_all} questions, {len(uniq_texts)} passages; "
        f"sample={len(sample)} (hops={dict(sorted(Counter(hops[i] for i in sample).items()))})",
        flush=True,
    )
    sampled_hash = hashlib.sha256(
        ",".join(str(i) for i in sample).encode("utf-8")
    ).hexdigest()

    # Retrieval: one encoder, cached passage matrix, one ring index.
    encoder = refuse_gpu(
        open_mod.CPUEncoder, ENCODER_NAME, pooling="mean", batch_size=64, max_length=256
    )
    sample_questions = [str(items[i]["question"]) for i in sample]
    q_vecs = encoder.embed(sample_questions, progress_label="queries")
    vecs = load_passage_vectors(counterpart_dir, uniq_texts, encoder)
    sims = q_vecs @ vecs.T
    print(f"Dense scores {sims.shape}", flush=True)

    ring_index = open_mod.DualSubstrateRingWalkIndex(
        texts=uniq_texts,
        titles=uniq_titles,
        s1_docs=corpus["s1_docs"],
        min_df=2,
        max_df_share=0.05,
        max_s2_df_share=0.02,
        max_title_df_share=0.02,
    )
    print("Ring index ready", flush=True)

    # Reader: local snapshot; CPU in bfloat16 with float32 fallback, GPU in float16.
    from transformers import AutoModelForCausalLM, AutoTokenizer

    reader_dir = resolve_reader(args.reader_model, args.reader_cache_dir)
    reader_name = args.reader_model if not Path(args.reader_model).exists() else reader_dir.name
    tok = AutoTokenizer.from_pretrained(str(reader_dir), local_files_only=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            str(reader_dir), local_files_only=True,
            dtype=torch.float16 if DEVICE == "cuda" else torch.bfloat16,
        ).eval()
        precision = "float16" if DEVICE == "cuda" else "bfloat16"
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            str(reader_dir), local_files_only=True, dtype=torch.float32
        ).eval()
        precision = "float32"
    model = model.to(DEVICE)

    # Every answer is written to disk as it is produced, so an interrupted run resumes.
    args.out_dir.mkdir(parents=True, exist_ok=True)
    scores_path = args.out_dir / f"scores-musique-answer-q{len(sample)}.jsonl"
    check_resume_config(
        scores_path.with_suffix(".config.json"),
        {
            "k": args.k,
            "maxNewTokens": args.max_new_tokens,
            "readerModel": reader_name,
            "sampleSeed": args.seed,
            "sampleIndicesSha256": sampled_hash,
        },
    )
    done = load_answered_rows(scores_path)
    rows: list[dict[str, Any]] = [done[i] for i in sorted(done)]
    print(
        f"{len(done)} answers already on disk, {len(sample) - len(done)} to answer",
        flush=True,
    )
    if scores_path.is_file():  # drop a torn final line before appending
        with scores_path.open("w", encoding="utf-8", newline="\n") as fh:
            for i in sorted(done):
                fh.write(json.dumps(done[i], sort_keys=True) + "\n")
    with scores_path.open("a", encoding="utf-8", newline="\n") as scores_fh:
        t_loop = time.perf_counter()
        for pos, qi in enumerate(sample):
          if qi in done:
              continue
          question = sample_questions[pos]
          gold = [str(items[qi]["answer"])] + [
              str(a) for a in items[qi].get("answerAliases", []) if str(a).strip()
          ]

          dense_order = open_mod.top_k_indices(sims[pos], args.k)
          q_s1, q_s2 = ring_index.extract_query_anchors(question)
          ranked = ring_index.rank_query(
              sims[pos], q_s1=q_s1, q_s2=q_s2, top_k=args.k
          )["ranked"]
          ring_order = [int(u) for u in ranked]
          for u in dense_order:  # pad ring to exactly k for an equal budget
              if len(ring_order) >= args.k:
                  break
              if u not in ring_order:
                  ring_order.append(u)
          ring_order = ring_order[: args.k]

          arm_passages = {
              "noContext": [],
              "flatCosine": [uniq_texts[u] for u in dense_order],
              "ringWalk": [uniq_texts[u] for u in ring_order],
          }
          arm_scores: dict[str, Any] = {}
          for arm in ARMS:
              messages, context = render_messages(question, arm_passages[arm])
              prompt = tok.apply_chat_template(
                  messages, tokenize=False, add_generation_prompt=True
              )
              context_tokens = (
                  len(tok(context, add_special_tokens=False).input_ids)
                  if arm_passages[arm]
                  else 0
              )
              enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(DEVICE)
              with torch.inference_mode():
                  out = model.generate(
                      **enc,
                      max_new_tokens=args.max_new_tokens,
                      do_sample=False,
                      pad_token_id=tok.eos_token_id,
                  )
              answer = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
              em = exact_match(answer, gold)
              f1 = token_f1(answer, gold)
              in_ctx = answer_in_context(gold, context) if arm_passages[arm] else False
              arm_scores[arm] = {
                  "exactMatch": round(em, 6),
                  "f1": round(f1, 6),
                  "answerInContext": bool(in_ctx),
                  "contextTokens": int(context_tokens),
              }
          row = {"questionIndex": int(qi), "hops": int(hops[qi]), "arms": arm_scores}
          rows.append(row)
          append_score_row(scores_fh, row)
          if (pos + 1) % 10 == 0:
              print(f"  {pos + 1}/{len(sample)} answered", flush=True)

    elapsed = time.perf_counter() - t_start

    per_arm: dict[str, Any] = {}
    for arm in ARMS:
        ems = np.array([r["arms"][arm]["exactMatch"] for r in rows], dtype=np.float64)
        f1s = np.array([r["arms"][arm]["f1"] for r in rows], dtype=np.float64)
        ctx = np.array([r["arms"][arm]["contextTokens"] for r in rows], dtype=np.float64)
        in_ctx = np.array(
            [1.0 if r["arms"][arm]["answerInContext"] else 0.0 for r in rows],
            dtype=np.float64,
        )
        per_arm[arm] = {
            "meanExactMatch": round(float(ems.mean()), 6),
            "meanF1": round(float(f1s.mean()), 6),
            "meanAnswerInContextRate": round(float(in_ctx.mean()), 6),
            "meanContextTokens": round(float(ctx.mean()), 2),
            "maxContextTokens": int(ctx.max()),
        }

    def paired(a: str, b: str, key: str) -> dict[str, Any]:
        a_vals = np.array([r["arms"][a][key] for r in rows], dtype=np.float64)
        b_vals = np.array([r["arms"][b][key] for r in rows], dtype=np.float64)
        return open_mod.paired_bootstrap_ci(a_vals - b_vals, seed=args.seed)

    receipt = {
        "kind": "weft-musique-answer-bench",
        "schemaVersion": 1,
        "encoder": ENCODER_NAME,
        "readerModel": reader_name,
        "readerPrecision": precision,
        "device": DEVICE,
        "k": args.k,
        "maxNewTokens": args.max_new_tokens,
        "instructionPrompt": INSTRUCTION,
        "sampleSeed": args.seed,
        "sampleSize": len(sample),
        "sampleIndicesSha256": sampled_hash,
        "sampleHopCounts": {
            str(h): int(sum(1 for i in sample if hops[i] == h))
            for h in sorted(set(hops[i] for i in sample))
        },
        "arms": per_arm,
        "pairedRingWalkMinusFlat": {
            "exactMatch": paired("ringWalk", "flatCosine", "exactMatch"),
            "f1": paired("ringWalk", "flatCosine", "f1"),
        },
        "elapsedSec": round(elapsed, 2),
        "torchThreads": args.torch_threads,
        "cudaInitialised": bool(torch.cuda.is_initialized()),
        "noTrainingUsedMuSiQue": True,
        "inputs": {
            "dataSha256": sha256_file(args.data),
            "driverSha256": sha256_file(Path(__file__)),
        },
    }
    if DEVICE == "cpu":
        assert not receipt["cudaInitialised"], "CUDA was initialised during the CPU run"
    assert receipt["sampleSize"] > 0 and rows, "Empty sample"
    open_mod.assert_no_text_leak(receipt)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    label = len(sample)
    receipt_path = args.out_dir / f"receipt-musique-answer-q{label}.json"
    scores_path = args.out_dir / f"scores-musique-answer-q{label}.jsonl"
    receipt_path.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with scores_path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")

    print(
        json.dumps(
            {
                "receipt": str(receipt_path).replace("\\", "/"),
                "scores": str(scores_path).replace("\\", "/"),
                "sampleSize": len(sample),
                "elapsedSec": receipt["elapsedSec"],
                "arms": per_arm,
                "pairedRingWalkMinusFlat": receipt["pairedRingWalkMinusFlat"],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
