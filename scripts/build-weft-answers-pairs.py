#!/usr/bin/env python3
"""Build "this answers that" training pairs for Weft v2.

The ring diet only labels "same thread" as positive, so the linker never learns
to tell an answer from a same-topic non-answer. This builder adds that relation
from labels people already recorded:

  * Stack Exchange (SQA dump): question <-> its accepted answer is positive;
    question <-> the accepted answer of a same-tag question is a hard negative
    (ring 2); question <-> an answer with no shared tag is a far negative
    (ring 3). Questions used by the SE eval sets are excluded.
  * Optional SWE-bench train split (issue <-> patch), with every repository in
    SWE-bench Lite test removed so that canary stays unseen.

Writes to a fresh directory outside the repo; the receipt holds counts only.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import random
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIN_CHARS = 80
SWEBENCH_TRAIN_URL = "https://huggingface.co/datasets/princeton-nlp/SWE-bench/resolve/main/data/train-00000-of-00001.parquet"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_rows(path: Path, rows: list[dict]) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    by_type: dict[str, int] = defaultdict(int)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for i, r in enumerate(rows):
            r = {"id": f"{r['provenance']['source']}-{i}", **r}
            by_type[r["pairType"]] += 1
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"path": str(path), "sha256": sha256_file(path), "rows": len(rows), "byPairType": dict(by_type)}


def pair(text_a: str, text_b: str, positive: bool, pair_type: str, source: str, themes: list[str]) -> dict:
    return {
        "label": "positive" if positive else "negative",
        "pairType": pair_type,
        "provenance": {"themes": themes, "ring": 0 if positive else (2 if "same-tag" in pair_type else 3), "source": source},
        "textA": text_a,
        "textB": text_b,
    }


def build_se(posts_xml: Path, eval_questions: Path, out_dir: Path, n_pos: int, seed: int) -> dict:
    se = load_module("weft_se_corpus", ROOT / "scripts" / "build-weft-se-corpus.py")
    excluded_qids = set()
    if eval_questions.is_file():
        with eval_questions.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    excluded_qids.add(str(json.loads(line)["threadKey"]).removeprefix("post-"))
    questions: dict[str, dict] = {}
    answers: dict[str, dict] = {}
    for attrs in se.read_rows(posts_xml):
        post_type = attrs.get("PostTypeId")
        if post_type == "1":
            questions[attrs["Id"]] = attrs
        elif post_type == "2":
            answers[attrs["Id"]] = attrs
    accepted_by_tag: dict[str, list[str]] = defaultdict(list)
    q_text: dict[str, str] = {}
    a_text: dict[str, str] = {}
    positives: list[tuple[str, str, list[str]]] = []  # (question text, answer text, tags)
    for qid, q in questions.items():
        aid = q.get("AcceptedAnswerId", "0")
        if aid not in answers or qid in excluded_qids:
            continue
        qt, at = se.clean_text(q.get("Body")), se.clean_text(answers[aid].get("Body"))
        if len(qt) < MIN_CHARS or len(at) < MIN_CHARS:
            continue
        tags = se.parse_tags(q.get("Tags"))
        if not tags:
            continue
        positives.append((qt, at, tags))
        for tag in tags:
            accepted_by_tag[tag].append(at)
    rng = random.Random(seed)
    rng.shuffle(positives)
    positives = positives[:n_pos]
    answer_pool = sorted({at for _, at, _ in positives})
    rows: list[dict] = []
    for qt, at, tags in positives:
        rows.append(pair(qt, at, True, "se-answers-accepted-answer-positive", "se-answers", [tags[0], tags[0]]))
        tag_pool = [[a for a in accepted_by_tag[t] if a != at] for t in tags if len(accepted_by_tag[t]) > 1]
        if tag_pool:  # a different question's answer, never its own
            same_tag = rng.choice(rng.choice(tag_pool))
            rows.append(pair(qt, same_tag, False, "se-answers-same-tag-other-answer-negative", "se-answers", [tags[0], tags[0]]))
        far = rng.choice([a for a in answer_pool if a != at])
        rows.append(pair(qt, far, False, "se-answers-cross-tag-negative", "se-answers", [tags[0], "other"]))
    rng.shuffle(rows)
    n_val = max(1, len(rows) // 20)
    return {"excludedEvalQuestions": len(excluded_qids), **{
        "val": write_rows(out_dir / "se-answers-val.jsonl", rows[:n_val]),
        "train": write_rows(out_dir / "se-answers-train.jsonl", rows[n_val:]),
    }}


def build_swebench(out_dir: Path, lite_test_parquet: Path, n_pos: int, seed: int) -> dict:
    import pyarrow.parquet as pq

    stage = load_module("weft_stage", ROOT / "scripts" / "stage-weft-v2-corpora.py")
    train_parquet = out_dir / "swebench-train.parquet"
    if not train_parquet.is_file():
        req = urllib.request.Request(SWEBENCH_TRAIN_URL, headers={"User-Agent": "WeftV2-AnswersStager/1.0"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            train_parquet.write_bytes(resp.read())
    lite_repos = {str(r["repo"]) for r in pq.read_table(lite_test_parquet).to_pylist()}
    records = [r for r in pq.read_table(train_parquet).to_pylist() if str(r["repo"]) not in lite_repos]
    by_repo: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_repo[str(r["repo"])].append(r)
    rng = random.Random(seed)
    rng.shuffle(records)
    rows: list[dict] = []
    repos = sorted(by_repo)
    for rec in records[:n_pos]:
        prob = " ".join(str(rec["problem_statement"]).split())
        patch_sum = stage.summarize_patch(str(rec["patch"])) + f" [commit:{str(rec['base_commit'])[:12]}]"
        repo = str(rec["repo"])
        peers = [p for p in by_repo[repo] if p["instance_id"] != rec["instance_id"]]
        rows.append(pair(prob, patch_sum, True, "swebench-train-issue-to-patch-positive", "swebench-answers", [repo, repo]))
        if peers:
            neg = rng.choice(peers)
            rows.append(pair(prob, stage.summarize_patch(str(neg["patch"])) + f" [commit:{str(neg['base_commit'])[:12]}]",
                            False, "swebench-train-same-repo-negative", "swebench-answers", [repo, repo]))
        other = rng.choice([r for r in repos if r != repo] or repos)
        neg = rng.choice(by_repo[other])
        rows.append(pair(prob, stage.summarize_patch(str(neg["patch"])) + f" [commit:{str(neg['base_commit'])[:12]}]",
                        False, "swebench-train-cross-repo-negative", "swebench-answers", [repo, other]))
    rng.shuffle(rows)
    n_val = max(1, len(rows) // 20)
    return {"excludedLiteTestRepos": sorted(lite_repos), "trainSplitReposAfterExclusion": len(repos), **{
        "val": write_rows(out_dir / "swebench-answers-val.jsonl", rows[:n_val]),
        "train": write_rows(out_dir / "swebench-answers-train.jsonl", rows[n_val:]),
    }}


def main() -> int:
    ap = argparse.ArgumentParser(description="Build 'this answers that' training pairs")
    ap.add_argument("--posts-xml", type=Path, default=Path(r"C:\Users\GEYE ARDIANSYAH\Downloads\se-dumps\sqa\extracted\Posts.xml"))
    ap.add_argument("--eval-questions", type=Path, default=ROOT / "results" / "weft-se-evalq-sqa" / "eval-questions.jsonl")
    ap.add_argument("--lite-test-parquet", type=Path, default=Path("D:/weft-v2-corpora/swe-bench-lite/raw/test-00000-of-00001.parquet"))
    ap.add_argument("--out-dir", type=Path, default=Path("D:/weft-v2-corpora/answers"))
    ap.add_argument("--receipt", type=Path, default=ROOT / "results" / "weft-v2-answers-pairs" / "receipt.json")
    ap.add_argument("--max-positives", type=int, default=25_000)
    ap.add_argument("--swebench", action="store_true", help="Also build SWE-bench train pairs (Lite test repos removed)")
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()
    receipt = {"kind": "weft-v2-answers-pairs-v1", "seed": args.seed, "se": build_se(args.posts_xml, args.eval_questions, args.out_dir, args.max_positives, args.seed)}
    if args.swebench:
        receipt["swebench"] = build_swebench(args.out_dir, args.lite_test_parquet, args.max_positives // 5, args.seed + 1)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt))
    return 0


if __name__ == "__main__":
    sys.exit(main())
