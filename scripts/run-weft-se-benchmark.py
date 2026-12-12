#!/usr/bin/env python3
"""Run the Stack Exchange three-arm downstream benchmark for issue #83.

Four modes over one adapter/output convention:

  plan        print the resolved model path, LoRA config and args (no torch).
  train       causal-LM LoRA fine-tune on an arm's documents jsonl; writes the
              adapter under --adapter-dir and finetune-receipt.json under --out.
  eval        load base model + adapter, answer every eval question with the
              paper-lane greedy chat protocol; writes predictions.jsonl and
              benchmark-receipt.json.
  score-only  recompute the metrics receipt from an existing predictions.jsonl
              (no torch import).

The model registry, LoRA configuration and HF_HOME convention are cribbed from
scripts/run-track-d-fair-lora.py; the generation protocol mirrors
scripts/evaluate-track-c-lfm3.py. Eval questions and predictions are CC BY-SA
and must never be committed; receipts carry metrics and hashes only.

Fail-closed: an unknown model or arm, a missing/empty docs or eval-questions
input, a missing predictions file, a missing model snapshot, a missing adapter,
or an absent CUDA device is a typed error; exit code 2 and nothing is written.

Usage:
  python scripts/run-weft-se-benchmark.py --mode plan --model qwen15 --arm weft \
      --docs <jsonl> --eval-questions <jsonl> --adapter-dir <dir> --out <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

DEFAULT_SEED = 20261130
HF_HOME_DEFAULT = "D:/rtio-hf-cache"
MAX_LENGTH = 768
MAX_NEW_TOKENS = 128
ARMS = ("weft", "random", "theme-control", "weft-ring-center", "weft-ring-edge")
SYSTEM_PROMPT = "You answer technical questions concisely based on what you know."
MODEL_REGISTRY = {
    "qwen15": {"modelId": "Qwen/Qwen2.5-1.5B-Instruct", "trustRemoteCode": False},
    "lfm3": {"modelId": "D:/open-model/LFM3-1.7B", "trustRemoteCode": True},
}
CANDIDATE_LORA_MODULES = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
    "in_proj", "out_proj", "w1", "w2", "w3",
)
LORA_CONFIG = {
    "r": 16, "loraAlpha": 32, "loraDropout": 0.05, "bias": "none",
    "taskType": "CAUSAL_LM",
}
HYPERPARAMETERS = {
    "maxLength": MAX_LENGTH,
    "perDeviceTrainBatchSize": 2,
    "gradientAccumulationSteps": 4,
    "learningRate": 2e-4,
    "warmupSteps": 8,
    "lrSchedulerType": "cosine",
    "gradientCheckpointing": True,
    "precision": "bf16 if supported else fp16",
    "recipeSource": "scripts/run-track-d-fair-lora.py",
}


# ---------------------------------------------------------------------------
# Typed fail-closed errors
# ---------------------------------------------------------------------------

class WeftSeBenchError(Exception):
    code = "WEFT_SE_BENCH_ERROR"

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class UnknownModel(WeftSeBenchError):
    code = "WEFT_SE_BENCH_UNKNOWN_MODEL"


class UnknownArm(WeftSeBenchError):
    code = "WEFT_SE_BENCH_UNKNOWN_ARM"


class DocsMissing(WeftSeBenchError):
    code = "WEFT_SE_BENCH_DOCS_MISSING"


class DocsEmpty(WeftSeBenchError):
    code = "WEFT_SE_BENCH_DOCS_EMPTY"


class EvalQuestionsMissing(WeftSeBenchError):
    code = "WEFT_SE_BENCH_EVAL_QUESTIONS_MISSING"


class PredictionsMissing(WeftSeBenchError):
    code = "WEFT_SE_BENCH_PREDICTIONS_MISSING"


class PredictionsUnknownId(WeftSeBenchError):
    code = "WEFT_SE_BENCH_PREDICTION_UNKNOWN_ID"


class ModelFilesMissing(WeftSeBenchError):
    code = "WEFT_SE_BENCH_MODEL_FILES_MISSING"


class AdapterMissing(WeftSeBenchError):
    code = "WEFT_SE_BENCH_ADAPTER_MISSING"


class InputUnreadable(WeftSeBenchError):
    code = "WEFT_SE_BENCH_INPUT_UNREADABLE"


class RuntimeUnavailable(WeftSeBenchError):
    code = "WEFT_SE_BENCH_RUNTIME_UNAVAILABLE"


class CudaUnavailable(WeftSeBenchError):
    code = "WEFT_SE_BENCH_CUDA_UNAVAILABLE"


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


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict]:
    try:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InputUnreadable(f"{path} is unreadable: {exc}")


def set_offline_env() -> dict:
    os.environ.setdefault("HF_HOME", HF_HOME_DEFAULT)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    return {
        "HF_HOME": os.environ.get("HF_HOME"),
        "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
        "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE"),
    }


# ---------------------------------------------------------------------------
# Metrics: one implementation shared by eval and score-only
# ---------------------------------------------------------------------------

def normalize(text: str) -> list[str]:
    """Lowercase, delete punctuation, split on whitespace."""
    lowered = str(text or "").lower()
    stripped = "".join(ch for ch in lowered
                       if not unicodedata.category(ch).startswith("P"))
    return stripped.split()


def token_f1(prediction: str, expected: str) -> float:
    pred, ref = normalize(prediction), normalize(expected)
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0
    counts = Counter(ref)
    overlap = 0
    for token in pred:
        if counts[token] > 0:
            counts[token] -= 1
            overlap += 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction: str, expected: str) -> bool:
    return normalize(prediction) == normalize(expected)


def aggregate(rows: list[dict]) -> dict:
    scored = [{
        "f1": token_f1(row.get("prediction", ""), row.get("expectedAnswer", "")),
        "em": exact_match(row.get("prediction", ""), row.get("expectedAnswer", "")),
        "theme": row.get("theme", ""),
    } for row in rows]
    n = len(scored)
    per_theme = {}
    for theme in sorted({row["theme"] for row in scored}):
        vals = [row["f1"] for row in scored if row["theme"] == theme]
        per_theme[theme] = round(sum(vals) / len(vals), 6)
    return {
        "questionCount": n,
        "meanTokenF1": round(sum(row["f1"] for row in scored) / n, 6) if n else 0.0,
        "exactMatchRate": round(sum(1 for row in scored if row["em"]) / n, 6) if n else 0.0,
        "perTheme": per_theme,
    }


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def require_choice(args) -> None:
    if args.model not in MODEL_REGISTRY:
        raise UnknownModel(f"unknown model key {args.model!r}; expected "
                           f"{sorted(MODEL_REGISTRY)}")
    if args.arm not in ARMS:
        raise UnknownArm(f"unknown arm {args.arm!r}; expected {list(ARMS)}")


def load_docs(path_str: str) -> tuple[list[dict], str]:
    if not path_str:
        raise DocsMissing("--docs is required for train mode")
    path = Path(path_str)
    if not path.is_file():
        raise DocsMissing(f"docs file is missing: {path}")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise InputUnreadable(f"{path} is unreadable: {exc}")
    rows = []
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise InputUnreadable(f"{path}: malformed JSON row: {exc}")
        text = str(row.get("text", ""))
        if text.strip():
            rows.append({"id": str(row.get("id", "")), "text": text})
    if not rows:
        raise DocsEmpty(f"docs file carries no non-empty text: {path}")
    return rows, sha256_file(path)


def load_eval_questions(path_str: str) -> list[dict]:
    if not path_str:
        raise EvalQuestionsMissing("--eval-questions is required")
    path = Path(path_str)
    if not path.is_file():
        raise EvalQuestionsMissing(f"eval questions file is missing: {path}")
    rows = load_jsonl(path)
    if not rows:
        raise EvalQuestionsMissing(f"eval questions file is empty: {path}")
    return rows


# ---------------------------------------------------------------------------
# Model resolution (no torch)
# ---------------------------------------------------------------------------

def _hub_dir() -> Path:
    return Path(os.environ.get("HF_HOME", HF_HOME_DEFAULT)) / "hub"


def resolve_model(key: str, require: bool) -> dict:
    spec = MODEL_REGISTRY[key]
    if key == "lfm3":
        resolved = spec["modelId"]
        present = Path(resolved).is_dir()
    else:
        repo_dir = _hub_dir() / ("models--" + spec["modelId"].replace("/", "--"))
        ref = repo_dir / "refs" / "main"
        resolved, present = repo_dir, False
        if ref.is_file():
            snapshot = repo_dir / "snapshots" / ref.read_text(encoding="utf-8").strip()
            if snapshot.is_dir():
                resolved = snapshot
                present = any((snapshot / name).is_file()
                              for name in ("model.safetensors", "pytorch_model.bin"))
    if require and not present:
        raise ModelFilesMissing(
            f"model files for {key} are absent at {resolved.as_posix() if hasattr(resolved, 'as_posix') else resolved}")
    resolved_path = resolved.as_posix() if hasattr(resolved, "as_posix") else str(resolved)
    return {
        "key": key,
        "modelId": spec["modelId"],
        "resolvedPath": resolved_path,
        "trustRemoteCode": spec["trustRemoteCode"],
        "present": present,
    }


# ---------------------------------------------------------------------------
# Torch runtime (lazy imports keep plan and score-only torch-free)
# ---------------------------------------------------------------------------

def import_runtime(require_peft: bool) -> dict:
    try:
        import torch
        from transformers import (
            AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling,
            Trainer, TrainingArguments,
        )
        from datasets import Dataset
    except ImportError as exc:
        raise RuntimeUnavailable(f"required runtime package is missing: {exc}")
    runtime = {
        "torch": torch, "AutoModelForCausalLM": AutoModelForCausalLM,
        "AutoTokenizer": AutoTokenizer, "Trainer": Trainer,
        "TrainingArguments": TrainingArguments, "Dataset": Dataset,
        "DataCollatorForLanguageModeling": DataCollatorForLanguageModeling,
        "peft": None,
    }
    if require_peft:
        try:
            from peft import LoraConfig, PeftModel, get_peft_model
        except ImportError as exc:
            raise RuntimeUnavailable(f"required runtime package is missing: {exc}")
        runtime.update({"LoraConfig": LoraConfig, "PeftModel": PeftModel,
                        "get_peft_model": get_peft_model})
    if not (torch.cuda.is_available() and torch.cuda.device_count() > 0):
        raise CudaUnavailable("a CUDA device is required for train/eval")
    return runtime


def configure_tokenizer(tokenizer) -> None:
    if tokenizer.pad_token is None or tokenizer.pad_token_id == tokenizer.eos_token_id:
        vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
        for candidate in ("<|pad|>", "<pad>", "<|fim_pad|>", "<|reserved_special_token_0|>"):
            if candidate in vocab and vocab[candidate] != tokenizer.eos_token_id:
                tokenizer.pad_token = candidate
                break
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"


def detect_target_modules(model) -> list[str]:
    found = {name.split(".")[-1] for name, _ in model.named_modules()}
    ordered = [module for module in CANDIDATE_LORA_MODULES if module in found]
    return ordered or ["q_proj", "k_proj", "v_proj", "o_proj"]


def environment(runtime: dict) -> dict:
    torch = runtime["torch"]
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": getattr(torch, "__version__", None),
        "transformers": getattr(__import__("transformers"), "__version__", None),
        "peft": getattr(__import__("peft"), "__version__", None) if runtime.get("peft") else None,
        "cudaAvailable": bool(torch.cuda.is_available()),
        "gpuNames": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if torch.cuda.is_available() else [],
    }


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------

def plan(args) -> dict:
    model = resolve_model(args.model, require=False)
    return {
        "kind": "weft-se-benchmark-plan",
        "mode": "plan",
        "model": model,
        "arm": args.arm,
        "docs": args.docs,
        "evalQuestions": args.eval_questions,
        "adapterDir": args.adapter_dir,
        "out": args.out,
        "epochs": args.epochs,
        "seed": args.seed,
        "lora": dict(LORA_CONFIG, targetModules="auto-detected"),
        "hyperparameters": dict(HYPERPARAMETERS, epochs=args.epochs, seed=args.seed),
        "offlineEnv": set_offline_env(),
        "args": {
            "mode": "plan", "model": args.model, "arm": args.arm,
            "docs": args.docs, "evalQuestions": args.eval_questions,
            "adapterDir": args.adapter_dir, "out": args.out,
            "epochs": args.epochs, "seed": args.seed,
        },
    }


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------

def run_train(args) -> int:
    docs, docs_sha = load_docs(args.docs)
    if not args.adapter_dir:
        raise AdapterMissing("--adapter-dir is required for train mode")
    spec = resolve_model(args.model, require=True)
    runtime = import_runtime(require_peft=True)
    torch = runtime["torch"]

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    tokenizer = runtime["AutoTokenizer"].from_pretrained(
        spec["resolvedPath"], trust_remote_code=spec["trustRemoteCode"])
    configure_tokenizer(tokenizer)

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = runtime["AutoModelForCausalLM"].from_pretrained(
        spec["resolvedPath"], trust_remote_code=spec["trustRemoteCode"],
        torch_dtype=dtype, device_map="auto")
    model.config.use_cache = False
    target_modules = detect_target_modules(model)
    lora = runtime["LoraConfig"](
        r=LORA_CONFIG["r"], lora_alpha=LORA_CONFIG["loraAlpha"],
        lora_dropout=LORA_CONFIG["loraDropout"], target_modules=target_modules,
        bias=LORA_CONFIG["bias"], task_type=LORA_CONFIG["taskType"])
    model = runtime["get_peft_model"](model, lora)
    model.enable_input_require_grads()

    features = []
    for row in docs:
        ids = tokenizer(row["text"], truncation=True, max_length=MAX_LENGTH)["input_ids"]
        if ids:
            features.append({"input_ids": ids})
    dataset = runtime["Dataset"].from_list(features)

    adapter_dir = Path(args.adapter_dir)
    training_args = runtime["TrainingArguments"](
        output_dir=str(adapter_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=HYPERPARAMETERS["perDeviceTrainBatchSize"],
        gradient_accumulation_steps=HYPERPARAMETERS["gradientAccumulationSteps"],
        learning_rate=HYPERPARAMETERS["learningRate"],
        warmup_steps=HYPERPARAMETERS["warmupSteps"],
        lr_scheduler_type=HYPERPARAMETERS["lrSchedulerType"],
        logging_steps=10, save_strategy="no",
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        gradient_checkpointing=HYPERPARAMETERS["gradientCheckpointing"],
        report_to="none", seed=args.seed, data_seed=args.seed,
        remove_unused_columns=False,
    )
    trainer = runtime["Trainer"](
        model=model, args=training_args, train_dataset=dataset,
        data_collator=runtime["DataCollatorForLanguageModeling"](tokenizer=tokenizer, mlm=False))

    started = time.perf_counter()
    trainer.train()
    wall_seconds = round(time.perf_counter() - started, 1)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    receipt = {
        "kind": "weft-se-finetune-v1",
        "model": spec,
        "arm": args.arm,
        "docs": {"path": args.docs, "sha256": docs_sha, "docCount": len(docs)},
        "lora": dict(LORA_CONFIG, targetModules=target_modules),
        "objective": ("causal-LM cross-entropy over the full document text; the paper-lane "
                      "assistant-only loss does not apply because SE documents are plain text"),
        "epochs": args.epochs,
        "seed": args.seed,
        "lossHistory": [h["loss"] for h in trainer.state.log_history if "loss" in h],
        "wallSeconds": wall_seconds,
        "environment": environment(runtime),
        "args": {
            "mode": "train", "model": args.model, "arm": args.arm,
            "docs": args.docs, "adapterDir": args.adapter_dir, "out": args.out,
            "epochs": args.epochs, "seed": args.seed,
        },
    }
    write_json(Path(args.out) / "finetune-receipt.json", receipt)
    print(json.dumps({"kind": receipt["kind"], "arm": args.arm,
                      "docCount": len(docs), "adapterDir": args.adapter_dir}))
    return 0


# ---------------------------------------------------------------------------
# Eval
# ---------------------------------------------------------------------------

def _generate(runtime: dict, model, tokenizer, question: str) -> str:
    torch = runtime["torch"]
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    try:
        encoded = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_tensors="pt")
    except TypeError:
        encoded = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
    # transformers 5 returns a BatchEncoding that is not a dict subclass
    has_keys = hasattr(encoded, "keys")
    input_ids = encoded["input_ids"] if has_keys else encoded
    attention_mask = encoded.get("attention_mask") if has_keys else None
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    device = model.get_input_embeddings().weight.device
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    with torch.inference_mode():
        # the LFM3 custom code's KV cache is broken under transformers 5.24
        # (cache-on generation loops on repeated tokens, cache-off is clean
        # and measured fast); shortcut: qwen re-evals would just run slower
        out = model.generate(
            input_ids=input_ids, attention_mask=attention_mask, do_sample=False,
            max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id, use_cache=False)
    return tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True).strip()


def run_eval(args) -> int:
    questions = load_eval_questions(args.eval_questions)
    if not args.adapter_dir:
        raise AdapterMissing("--adapter-dir is required for eval mode")
    adapter_dir = Path(args.adapter_dir)
    if not (adapter_dir / "adapter_config.json").is_file():
        raise AdapterMissing(f"adapter is missing at {adapter_dir}")
    spec = resolve_model(args.model, require=True)
    runtime = import_runtime(require_peft=True)
    torch = runtime["torch"]

    tokenizer = runtime["AutoTokenizer"].from_pretrained(
        spec["resolvedPath"], trust_remote_code=spec["trustRemoteCode"])
    configure_tokenizer(tokenizer)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    base = runtime["AutoModelForCausalLM"].from_pretrained(
        spec["resolvedPath"], trust_remote_code=spec["trustRemoteCode"],
        torch_dtype=dtype, device_map="auto")
    model = runtime["PeftModel"].from_pretrained(base, str(adapter_dir))
    model.eval()

    # write incrementally and resume from partial output: a crash mid-eval (the
    # lfm3 weft eval hit CUDA OOM 6.4h in and lost everything) must cost only the
    # unfinished questions. Greedy decode is deterministic, so regenerated answers
    # are token-identical to a fresh run.
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = out_dir / "predictions.jsonl"
    done = {}
    if predictions_path.is_file():
        with open(predictions_path, encoding="utf-8") as prior:
            for line in prior:
                try:
                    row = json.loads(line)
                    done[row["id"]] = row
                except (ValueError, KeyError):
                    pass  # truncated tail line from a crash; regenerated below
    rows = []
    with open(predictions_path, "a", encoding="utf-8", newline="\n") as out_file:
        for question in questions:
            if question["id"] in done:
                prior_row = done[question["id"]]
                rows.append({"prediction": prior_row["prediction"],
                             "expectedAnswer": question.get("expectedAnswer", ""),
                             "theme": question.get("theme", "")})
                continue
            prediction = _generate(runtime, model, tokenizer, question["question"])
            out_file.write(json.dumps({
                "id": question["id"], "question": question["question"],
                "expectedAnswer": question.get("expectedAnswer", ""),
                "prediction": prediction,
            }, ensure_ascii=False) + "\n")
            out_file.flush()
            rows.append({"prediction": prediction,
                         "expectedAnswer": question.get("expectedAnswer", ""),
                         "theme": question.get("theme", "")})
            # release allocator blocks between questions; varying prompt lengths
            # fragmented the 8GB card until a prefill OOM'd 6.4h into the eval
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    receipt = {
        "kind": "weft-se-benchmark-eval-v1",
        "mode": "eval",
        "model": spec,
        "arm": args.arm,
        **aggregate(rows),
        "adapterDir": str(adapter_dir),
        "promptProtocol": {
            "source": "scripts/evaluate-track-c-lfm3.py",
            "systemPrompt": SYSTEM_PROMPT,
            "generation": {"doSample": False, "maxNewTokens": MAX_NEW_TOKENS,
                           "chatTemplate": True, "enableThinking": False},
            "divergence": ("system prompt replaced with a neutral QA sentence: the paper "
                           "lane's compliance-assistant prompt is domain-mismatched for "
                           "Stack Exchange and could depress absolute answer quality and "
                           "shrink eval sensitivity. Question format and generation "
                           "settings stay mirrored unchanged."),
            "adaptation": "question text only; no retrieval context",
        },
        "environment": environment(runtime),
        "args": {
            "mode": "eval", "model": args.model, "arm": args.arm,
            "evalQuestions": args.eval_questions, "adapterDir": args.adapter_dir,
            "out": args.out, "seed": args.seed,
        },
    }
    write_json(out_dir / "benchmark-receipt.json", receipt)
    print(json.dumps({"kind": receipt["kind"], "questions": receipt["questionCount"],
                      "meanTokenF1": receipt["meanTokenF1"]}))
    return 0


# ---------------------------------------------------------------------------
# Score-only (no torch)
# ---------------------------------------------------------------------------

def run_score_only(args) -> int:
    out_dir = Path(args.out)
    predictions_path = out_dir / "predictions.jsonl"
    if not predictions_path.is_file():
        raise PredictionsMissing(f"predictions file is missing: {predictions_path}")
    questions = load_eval_questions(args.eval_questions)
    theme_of = {question["id"]: question.get("theme", "") for question in questions}

    rows = []
    for prediction in load_jsonl(predictions_path):
        if prediction["id"] not in theme_of:
            raise PredictionsUnknownId(
                f"prediction id {prediction['id']!r} is absent from the eval questions")
        rows.append({
            "prediction": prediction.get("prediction", ""),
            "expectedAnswer": prediction.get("expectedAnswer", ""),
            "theme": theme_of[prediction["id"]],
        })

    receipt = {
        "kind": "weft-se-benchmark-eval-v1",
        "mode": "score-only",
        "model": resolve_model(args.model, require=False),
        "arm": args.arm,
        **aggregate(rows),
        "source": "predictions.jsonl",
        "args": {
            "mode": "score-only", "model": args.model, "arm": args.arm,
            "evalQuestions": args.eval_questions, "out": args.out,
        },
    }
    write_json(out_dir / "benchmark-receipt.json", receipt)
    print(json.dumps({"kind": receipt["kind"], "questions": receipt["questionCount"],
                      "meanTokenF1": receipt["meanTokenF1"]}))
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True,
                        choices=["plan", "train", "eval", "score-only"])
    parser.add_argument("--model")
    parser.add_argument("--arm")
    parser.add_argument("--docs")
    parser.add_argument("--eval-questions")
    parser.add_argument("--adapter-dir")
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    try:
        set_offline_env()
        require_choice(args)
        if args.mode == "plan":
            print(json.dumps(plan(args), sort_keys=True))
            return 0
        if args.mode == "score-only":
            return run_score_only(args)
        if args.mode == "train":
            return run_train(args)
        return run_eval(args)
    except WeftSeBenchError as exc:
        print(json.dumps({"error": exc.code, "detail": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
