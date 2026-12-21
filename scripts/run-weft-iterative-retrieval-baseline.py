#!/usr/bin/env python3
"""IRCoT-style iterative retrieval baseline on the MuSiQue open pool (issue #103, measurement 4).

A language model (mistral-small-latest, temperature 0) writes one new search query
per step after reading what was retrieved so far; it may reply STOP instead. The
union of retrieved passages is ranked by reciprocal-rank fusion and scored with
the same metrics as results/weft-openpool-ringwalk-bench: all_hops@10 and
support recall@5/@10 against the flat Okapi BM25 and frozen all-MiniLM-L6-v2
proposers from that bench (loaded by import, not copied).

Design fixed before the run, no tuning on this pool. Resumable: one JSON line
per finished question. CPU only, two torch threads. The shared model context is
the unique passages retrieved so far by either proposer, in first-retrieval
order (BM25 stream then MiniLM additions), so one model call per question and
step serves both proposers; each proposer's fused ranking uses only its own
retrievals.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("HF_HOME", "D:/weft-models/huggingface")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

assert not torch.cuda.is_available(), "GPU must stay hidden; this run is CPU only."
torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[1]
ANSWER_BENCH = ROOT / "scripts" / "run-weft-musique-answer-bench.py"
OPENPOOL_BENCH = ROOT / "scripts" / "run-weft-openpool-ringwalk-bench.py"
RECEIPT_REF = ROOT / "results" / "weft-openpool-ringwalk-bench" / "receipt.json"
DEFAULT_DATA = Path("D:/weft-v2-corpora/musique/musique_dev_eval.jsonl")
OUT_DIR = ROOT / "results" / "weft-iterative-retrieval-baseline"

MODEL = "mistral-small-latest"
API_URL = "https://api.mistral.ai/v1/chat/completions"
STEP1_K = 5            # top-5 passages per retrieval step
MAX_EXTRA_STEPS = 3    # at most 4 retrievals total, the maximum hop count
MAX_CHARS = 600        # context passages cut to their first 600 characters
RRF_K = 60
MAX_NEW_TOKENS = 50
CALL_RETRIES = 3
SLEEP_BETWEEN_CALLS = 0.5
GUARD_MAX_CALLS = 12000
# Raised after the 5-question smoke measured ~1,049 prompt tokens per call;
# the fixed design needs ~5.6M prompt tokens for the full pool.
GUARD_MAX_PROMPT_TOKENS = 7000000
PROPOSERS = ("bm25_okapi", "minilm_l6")
ENCODER_NAME = "sentence-transformers/all-MiniLM-L6-v2"

INSTRUCTION = (
    "You are writing search queries for a retrieval system. Read the question and the passages"
    " retrieved so far. If the passages are enough to answer the question, reply with the single"
    " word STOP. Otherwise reply with one short search query (one line, no quotes) for the"
    " information you still need."
)


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def read_key() -> str:
    for line in (ROOT / ".anthropic-key").read_text(encoding="utf-8").splitlines():
        if line.startswith("MISTRAL_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("MISTRAL_API_KEY not found in .anthropic-key")


def chat(key: str, prompt: str) -> tuple[str, dict[str, int]]:
    import urllib.error
    import urllib.request

    body = json.dumps({
        "model": MODEL,
        "temperature": 0.0,
        "max_tokens": MAX_NEW_TOKENS,
        "messages": [{"role": "user", "content": prompt}],
    }).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(CALL_RETRIES):
        req = urllib.request.Request(
            API_URL, data=body, method="POST",
            headers={"Authorization": "Bearer " + key, "Content-Type": "application/json",
                     "User-Agent": "weft-iterative-retrieval-baseline/1.0"})
        try:
            d = json.loads(urllib.request.urlopen(req, timeout=180).read())
            usage = d.get("usage", {})
            return str(d["choices"][0]["message"]["content"]), {
                "prompt": int(usage.get("prompt_tokens", 0)),
                "completion": int(usage.get("completion_tokens", 0)),
            }
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code not in (429, 500, 502, 503, 504) or attempt == CALL_RETRIES - 1:
                raise
        except (TimeoutError, OSError) as e:
            last_err = e
            if attempt == CALL_RETRIES - 1:
                raise
        time.sleep(5.0 * (attempt + 1))
    raise RuntimeError(f"chat failed after {CALL_RETRIES} attempts: {last_err}")


def build_prompt(question: str, context_texts: list[str]) -> str:
    passages = "\n".join(f"[{i + 1}] {t[:MAX_CHARS]}" for i, t in enumerate(context_texts))
    return f"Question: {question}\n\nPassages retrieved so far:\n\n{passages}\n\n{INSTRUCTION}"


def first_line(reply: str) -> str:
    for line in reply.splitlines():
        if line.strip():
            return line.strip().strip('"').strip("'").rstrip(".,!").strip()
    return ""


def norm_query(q: str) -> str:
    return " ".join(q.lower().split())


def check_resume_config(path: Path, config: dict[str, Any]) -> None:
    if path.is_file() and json.loads(path.read_text(encoding="utf-8")) != config:
        raise RuntimeError(f"{path.name} was written with other settings; move it away before resuming.")
    path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_done_rows(path: Path) -> dict[int, dict[str, Any]]:
    if not path.is_file():
        return {}
    rows: dict[int, dict[str, Any]] = {}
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
        rows[int(row["questionIndex"])] = row
    return rows


def flat_summary_matches(summary: dict[str, Any], ref: dict[str, Any]) -> bool:
    checks = [
        (summary["k10"]["allHopsHitRate"], ref["k10"]["allHopsHitRate"]),
        (summary["k5"]["supportRecall"], ref["k5"]["supportRecall"]),
        (summary["k10"]["supportRecall"], ref["k10"]["supportRecall"]),
    ]
    for hop in ("2-hop", "3-hop", "4-hop"):
        checks.append((
            summary["k10"]["byHop"][hop]["allHopsHitRate"],
            ref["k10"]["byHop"][hop]["allHopsHitRate"],
        ))
    return all(np.isclose(a, b, atol=5e-5) for a, b in checks)


def main() -> int:
    ap = argparse.ArgumentParser(description="IRCoT-style iterative retrieval baseline on the MuSiQue open pool (CPU)")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--questions", type=int, default=0, help="smoke-test size; 0 means the full pool")
    ap.add_argument("--allow-full", action="store_true",
                    help="required for the full pool, pass only after the smoke test clears the cost estimate")
    ap.add_argument("--torch-threads", type=int, default=2)
    args = ap.parse_args()
    assert args.torch_threads <= 2, "Use at most two torch threads."
    torch.set_num_threads(args.torch_threads)

    torch.set_num_threads(2)  # the imported openpool bench resets this to 4 at import
    answer_mod = load_module("weft_answer_bench", ANSWER_BENCH)
    open_mod = load_module("weft_openpool", OPENPOOL_BENCH)
    torch.set_num_threads(args.torch_threads)

    data = args.data
    counterpart_dir = data.parent / "counterpart"
    data_sha = sha256_file(data)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scores_path = OUT_DIR / "scores-iterative-retrieval-q2417.jsonl"
    queries_path = OUT_DIR / "generated-queries.jsonl"
    config = {
        "model": MODEL,
        "step1K": STEP1_K,
        "maxExtraSteps": MAX_EXTRA_STEPS,
        "maxChars": MAX_CHARS,
        "rrfK": RRF_K,
        "proposers": list(PROPOSERS),
        "dataSha256": data_sha,
    }
    check_resume_config(scores_path.with_suffix(".config.json"), config)

    print("Loading MuSiQue dev corpus...", flush=True)
    corpus = open_mod.load_musique_open_corpus(data, counterpart_dir)
    records = corpus["open_records"]
    questions = corpus["questions"]
    uniq_texts = corpus["uniq_texts"]
    n_q, n_u = len(questions), len(uniq_texts)
    assert n_q == 2417, n_q
    print(f"Loaded {n_q} questions, {n_u} unique passages", flush=True)

    flat_scores: dict[str, np.ndarray] = {}
    print("Building Okapi BM25 index (k1=1.5, b=0.75)...", flush=True)
    bm25 = open_mod.OkapiBM25Index(uniq_texts, k1=1.5, b=0.75)
    flat_scores["bm25_okapi"] = bm25.score_batch(questions)

    print("Loading MiniLM encoder and passage vectors...", flush=True)
    encoder = open_mod.CPUEncoder(ENCODER_NAME, pooling="mean", batch_size=64, max_length=256)
    p_vecs = answer_mod.load_passage_vectors(counterpart_dir, uniq_texts, encoder)
    q_vecs = encoder.embed(questions, progress_label="minilm:queries")
    sims = q_vecs @ p_vecs.T  # float32; per-element values equal to the receipt's f32 matmul
    flat_scores["minilm_l6"] = sims

    # Hard rule: recomputed flat proposers must match the existing receipt to all printed digits.
    ref_receipt = json.loads(RECEIPT_REF.read_text(encoding="utf-8"))
    ref_flat = {p: ref_receipt["openPool21100"]["proposers"][p]["flat"] for p in PROPOSERS}
    flat_eval: dict[str, dict[str, Any]] = {}
    flat_arrays: dict[str, dict[str, dict[int, np.ndarray]]] = {}
    for p in PROPOSERS:
        def compute(scores: np.ndarray) -> Any:
            summary, ah, rec = flat_metrics(open_mod, records, scores)
            return summary, {"ah": ah, "rec": rec}

        summary, arrays = compute(flat_scores[p])
        if p == "minilm_l6" and not flat_summary_matches(summary, ref_flat[p]):
            # The cached fp16 vectors may deviate from a fresh encode; fall back and re-verify.
            print("flat minilm mismatch with cached vectors; re-encoding passages fresh...", flush=True)
            p_vecs = encoder.embed(uniq_texts, progress_label="minilm:passages-fresh")
            flat_scores["minilm_l6"] = q_vecs @ p_vecs.T
            summary, arrays = compute(flat_scores["minilm_l6"])
        if not flat_summary_matches(summary, ref_flat[p]):
            raise RuntimeError(f"flat proposer {p} does not reproduce the receipt's flat values; refusing to run.")
        flat_eval[p], flat_arrays[p] = summary, arrays
        print(
            f"flat {p}: allHops@10={summary['k10']['allHopsHitRate']:.4f} "
            f"(receipt {ref_flat[p]['k10']['allHopsHitRate']:.4f}), "
            f"rec@5={summary['k5']['supportRecall']:.4f} (receipt {ref_flat[p]['k5']['supportRecall']:.4f}), "
            f"rec@10={summary['k10']['supportRecall']:.4f} (receipt {ref_flat[p]['k10']['supportRecall']:.4f}) "
            "[matches receipt]",
            flush=True,
        )

    if args.questions > 0:
        sampled = list(range(min(args.questions, n_q)))
    else:
        if not args.allow_full:
            raise SystemExit("Full pool run guarded: pass --allow-full only after the smoke test clears the cost estimate.")
        sampled = list(range(n_q))

    done = load_done_rows(scores_path)
    if scores_path.is_file():
        with scores_path.open("w", encoding="utf-8", newline="\n") as fh:
            for qi in sorted(done):
                fh.write(json.dumps(done[qi], sort_keys=True) + "\n")
    todo = [qi for qi in sampled if qi not in done]
    print(f"{len(done)} questions already on disk, {len(todo)} to run", flush=True)

    totals = {"calls": 0, "prompt": 0, "completion": 0}
    t_start = time.perf_counter()
    key = read_key()

    def fused_ranking(st: dict[str, Any]) -> list[int]:
        first_idx = {u: i for i, u in enumerate(st["order"])}
        return [
            int(u) for u, _ in
            sorted(st["fused"].items(), key=lambda kv: (-kv[1], first_idx[kv[0]]))
        ]

    with scores_path.open("a", encoding="utf-8", newline="\n") as scores_fh, \
            queries_path.open("a", encoding="utf-8", newline="\n") as queries_fh:
        for pos, qi in enumerate(todo):
            question = questions[qi]
            ctx_uids: list[int] = []
            ctx_seen: set[int] = set()
            per_prop: dict[str, dict[str, Any]] = {
                p: {"rankings": [], "fused": {}, "order": []} for p in PROPOSERS
            }

            def add_retrieval(p: str, top: list[int]) -> None:
                st = per_prop[p]
                st["rankings"].append(top)
                for rank, uid in enumerate(top, start=1):
                    st["fused"][uid] = st["fused"].get(uid, 0.0) + 1.0 / (RRF_K + rank)
                    if uid not in st["order"]:
                        st["order"].append(uid)
                for uid in top:
                    if uid not in ctx_seen:
                        ctx_seen.add(uid)
                        ctx_uids.append(uid)

            # Step 1: flat top-5 for the question; BM25's stream seeds the shared context first.
            for p in PROPOSERS:
                add_retrieval(p, open_mod.top_k_indices(flat_scores[p][qi], STEP1_K))

            model_queries: list[str] = []
            stop_reason = "cap"
            n_calls = ptok = ctok = 0
            for _step in range(MAX_EXTRA_STEPS):
                prompt = build_prompt(question, [uniq_texts[u] for u in ctx_uids])
                reply, usage = chat(key, prompt)
                n_calls += 1
                ptok += usage["prompt"]
                ctok += usage["completion"]
                totals["calls"] += 1
                totals["prompt"] += usage["prompt"]
                totals["completion"] += usage["completion"]
                line = first_line(reply)
                if norm_query(line).upper() == "STOP":
                    stop_reason = "model"
                    break
                if not line or norm_query(line) in {norm_query(q) for q in model_queries}:
                    stop_reason = "repeat"
                    break
                model_queries.append(line)
                add_retrieval("bm25_okapi", open_mod.top_k_indices(bm25.score_query(line), STEP1_K))
                qv = encoder.embed([line])[0]
                add_retrieval("minilm_l6", open_mod.top_k_indices(p_vecs @ qv, STEP1_K))
                time.sleep(SLEEP_BETWEEN_CALLS)

            row = {
                "questionIndex": qi,
                "hops": records[qi]["hops"],
                "steps": len(per_prop["bm25_okapi"]["rankings"]),
                "modelCalls": n_calls,
                "stopReason": stop_reason,
                "promptTokens": ptok,
                "completionTokens": ctok,
                **{p: {"ranking": fused_ranking(per_prop[p])} for p in PROPOSERS},
            }
            queries_fh.write(json.dumps(
                {"questionIndex": qi, "queries": model_queries, "stopReason": stop_reason},
                sort_keys=True,
            ) + "\n")
            queries_fh.flush()
            scores_fh.write(json.dumps(row, sort_keys=True) + "\n")
            scores_fh.flush()
            print(
                f"[{pos + 1}/{len(todo)}] q={qi} hops={row['hops']} steps={row['steps']} "
                f"calls={n_calls} stop={stop_reason} "
                f"elapsed={time.perf_counter() - t_start:.0f}s",
                flush=True,
            )

    if args.questions > 0:
        finished = [done_q for qi, done_q in sorted(load_done_rows(scores_path).items())]
        mean_calls = float(np.mean([r["modelCalls"] for r in finished])) if finished else 0.0
        per_call_ptok = [r["promptTokens"] / r["modelCalls"] for r in finished if r["modelCalls"] > 0]
        mean_ptok = float(np.mean(per_call_ptok)) if per_call_ptok else 0.0
        est_calls = mean_calls * n_q
        est_ptok = mean_calls * mean_ptok * n_q
        print(
            f"SMOKE tokens: questions={len(finished)} meanCallsPerQuestion={mean_calls:.2f} "
            f"meanPromptTokensPerCall={mean_ptok:.0f} totalCalls={totals['calls']} "
            f"totalPromptTokens={totals['prompt']} totalCompletionTokens={totals['completion']}",
            flush=True,
        )
        print(
            f"COST ESTIMATE for the full {n_q}-question pool: calls~{est_calls:.0f} "
            f"(guard {GUARD_MAX_CALLS}), promptTokens~{est_ptok:.0f} (guard {GUARD_MAX_PROMPT_TOKENS})",
            flush=True,
        )
        if est_calls > GUARD_MAX_CALLS or est_ptok > GUARD_MAX_PROMPT_TOKENS:
            print("COST GUARD TRIPPED: the full run is blocked; report before running further.", flush=True)
        else:
            print("Cost estimate within guard limits.", flush=True)
        return 0

    # Full run finished: metrics, paired bootstrap, receipt, report.
    rows = [done[qi] for qi in sampled]
    it_rankings = {p: [r[p]["ranking"] for r in rows] for p in PROPOSERS}
    hops_arr = np.array([r["hops"] for r in records])
    metrics: dict[str, Any] = {}
    for p in PROPOSERS:
        rankings = it_rankings[p]
        preds_by_k = {5: [r[:5] for r in rankings], 10: [r[:10] for r in rankings]}
        it_summary, it_ah, it_rec = open_mod.eval_retrieval_metrics(records, preds_by_k)
        fa = flat_arrays[p]
        metrics[p] = {
            "iterative": it_summary,
            "flatRecomputed": flat_eval[p],
            "pairedBootstrap": {
                "allHopsAt10": open_mod.paired_bootstrap_ci(it_ah[10] - fa["ah"][10]),
                "supportRecallAt5": open_mod.paired_bootstrap_ci(it_rec[5] - fa["rec"][5]),
                "supportRecallAt10": open_mod.paired_bootstrap_ci(it_rec[10] - fa["rec"][10]),
                "byHopAllHopsAt10": {
                    f"{h}-hop": open_mod.paired_bootstrap_ci(it_ah[10][hops_arr == h] - fa["ah"][10][hops_arr == h])
                    for h in sorted(set(hops_arr.tolist()))
                },
            },
        }

    total_calls = int(sum(r["modelCalls"] for r in rows))
    total_ptok = int(sum(r["promptTokens"] for r in rows))
    total_ctok = int(sum(r["completionTokens"] for r in rows))
    stop_counts = {"model": 0, "repeat": 0, "cap": 0}
    for r in rows:
        stop_counts[r["stopReason"]] = stop_counts.get(r["stopReason"], 0) + 1
    fraction_model_stop = round(stop_counts["model"] / max(len(rows), 1), 6)

    # The 5-question smoke check that measured the pre-run cost estimate; its rows
    # (questionIndex 0-4) are the first ones in the resumable scores file.
    smoke_rows = [r for r in rows if int(r["questionIndex"]) < 5]
    smoke_mean_calls = round(float(np.mean([r["modelCalls"] for r in smoke_rows])), 4) if smoke_rows else None
    smoke_calls_list = [r["promptTokens"] / r["modelCalls"] for r in smoke_rows if r["modelCalls"] > 0]
    smoke_mean_ptok = round(float(np.mean(smoke_calls_list)), 2) if smoke_calls_list else None
    smoke_check = {
        "questions": len(smoke_rows),
        "meanCallsPerQuestion": smoke_mean_calls,
        "meanPromptTokensPerCall": smoke_mean_ptok,
        "totalCalls": int(sum(r["modelCalls"] for r in smoke_rows)),
        "promptTokens": int(sum(r["promptTokens"] for r in smoke_rows)),
        "completionTokens": int(sum(r["completionTokens"] for r in smoke_rows)),
        "estimatedPoolCalls": round(smoke_mean_calls * len(records), 0) if smoke_mean_calls is not None else None,
        "estimatedPoolPromptTokens": round(smoke_mean_calls * smoke_mean_ptok * len(records), 0)
        if smoke_mean_calls is not None and smoke_mean_ptok is not None else None,
    }

    receipt = {
        "kind": "weft-iterative-retrieval-baseline-v1",
        "schemaVersion": 1,
        "model": MODEL,
        "apiEndpoint": API_URL,
        "temperature": 0.0,
        "maxTokensPerCall": MAX_NEW_TOKENS,
        "step1K": STEP1_K,
        "maxExtraSteps": MAX_EXTRA_STEPS,
        "maxCharsPerPassage": MAX_CHARS,
        "rrfK": RRF_K,
        "instruction": INSTRUCTION,
        "instructionSha256": hashlib.sha256(INSTRUCTION.encode("utf-8")).hexdigest(),
        "sharedContext": "unique passages retrieved so far by either proposer, first-retrieval order",
        "behavior": {
            "questions": len(rows),
            "meanSteps": round(float(np.mean([r["steps"] for r in rows])), 4),
            "meanModelCalls": round(float(np.mean([r["modelCalls"] for r in rows])), 4),
            "fractionStoppedByModel": fraction_model_stop,
            "stopReasonCounts": stop_counts,
            "totalCalls": total_calls,
            "promptTokens": total_ptok,
            "completionTokens": total_ctok,
        },
        "costGuard": {"maxCalls": GUARD_MAX_CALLS, "maxPromptTokens": GUARD_MAX_PROMPT_TOKENS},
        "smokeCheck": smoke_check,
        "metrics": metrics,
        "inputs": {"dataSha256": data_sha, "scriptSha256": sha256_file(Path(__file__).resolve())},
    }
    receipt_path = OUT_DIR / "receipt-iterative-retrieval-q2417.json"
    receipt_sha = open_mod.write_receipt_json(receipt_path, receipt)

    lines = [
        "# Iterative retrieval baseline (IRCoT-style) on the MuSiQue open pool",
        "",
        f"- Receipt `{receipt_path.name}` sha256 `{receipt_sha}`; model `{MODEL}`, temperature 0,",
        f"  at most {1 + MAX_EXTRA_STEPS} retrievals (1 flat + {MAX_EXTRA_STEPS} model-directed), RRF k={RRF_K}.",
        f"- {len(rows)} questions; mean steps {receipt['behavior']['meanSteps']}; "
        f"fraction stopped by the model {fraction_model_stop}; {total_calls} calls, "
        f"{total_ptok} prompt tokens, {total_ctok} completion tokens.",
        "",
        "| Proposer | Flat all_hops@10 | Iterative all_hops@10 | Delta (95% CI) | Flat rec@5 | Iter rec@5 | Flat rec@10 | Iter rec@10 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in PROPOSERS:
        m = metrics[p]
        ci = m["pairedBootstrap"]["allHopsAt10"]
        lines.append(
            f"| `{p}` | {m['flatRecomputed']['k10']['allHopsHitRate']:.4f} "
            f"| {m['iterative']['k10']['allHopsHitRate']:.4f} "
            f"| {ci['meanDelta']:+.4f} [{ci['ci95Low']:+.4f}, {ci['ci95High']:+.4f}] "
            f"| {m['flatRecomputed']['k5']['supportRecall']:.4f} "
            f"| {m['iterative']['k5']['supportRecall']:.4f} "
            f"| {m['flatRecomputed']['k10']['supportRecall']:.4f} "
            f"| {m['iterative']['k10']['supportRecall']:.4f} |"
        )
    lines += ["", "Per-hop all_hops@10 (iterative):", ""]
    for p in PROPOSERS:
        lines.append(f"- `{p}`: " + ", ".join(
            f"{h}: {v['allHopsHitRate']:.4f}" for h, v in sorted(metrics[p]["iterative"]["k10"]["byHop"].items())
        ))
    (OUT_DIR / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"receipt: {receipt_path} sha256={receipt_sha}", flush=True)
    return 0


def flat_metrics(bench: Any, records: list[dict[str, Any]], scores: np.ndarray,
                 ks: tuple[int, ...] = (5, 10)) -> tuple[dict[str, Any], dict[int, np.ndarray], dict[int, np.ndarray]]:
    max_k = max(ks)
    preds_by_k: dict[int, list[list[int]]] = {k: [] for k in ks}
    for qi in range(len(records)):
        top = bench.top_k_indices(scores[qi], max_k)
        for k in ks:
            preds_by_k[k].append(top[:k])
    return bench.eval_retrieval_metrics(records, preds_by_k)


if __name__ == "__main__":
    raise SystemExit(main())
