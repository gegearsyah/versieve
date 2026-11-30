#!/usr/bin/env python3
"""Extract heldout eval questions from a Stack Exchange dump for issue #83.

For every eval thread in the corpus split, the question is the question post's
Title, a blank line, then its Body; the expected answer is the thread's
highest-Score answer post (ties: earliest CreationDate, then smallest post Id).
Threads with no answer are skipped and counted. The question text is CC BY-SA
and must never be committed; the receipt carries hashes and counts only.

Fail-closed: a missing dump or corpus, a corpus whose identityDisjoint gate is
not true, or a split that yields zero questions is a typed error; exit code 2
and nothing is written.

Usage:
  python scripts/extract-weft-se-eval-questions.py --dump-dir <dir> \
      --corpus-dir <dir> --out <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

REQUIRED_CORPUS_FILES = ("threads.json", "splits.json", "receipt.json")
TAG_RE = re.compile(r"<([^<>]+)>")
WHITESPACE_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Typed fail-closed errors
# ---------------------------------------------------------------------------

class WeftSeEvalQError(Exception):
    code = "WEFT_SE_EVALQ_ERROR"

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class DumpNotFound(WeftSeEvalQError):
    code = "WEFT_SE_EVALQ_DUMP_NOT_FOUND"


class CorpusNotFound(WeftSeEvalQError):
    code = "WEFT_SE_EVALQ_CORPUS_NOT_FOUND"


class CorpusUnreadable(WeftSeEvalQError):
    code = "WEFT_SE_EVALQ_CORPUS_UNREADABLE"


class IdentityDisjointFalse(WeftSeEvalQError):
    code = "WEFT_SE_EVALQ_IDENTITY_DISJOINT_FALSE"


class NoQuestions(WeftSeEvalQError):
    code = "WEFT_SE_EVALQ_NO_QUESTIONS"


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


def clean_text(raw: str) -> str:
    """Tags out first, then entities, so escaped markup stays literal text."""
    text = TAG_RE.sub(" ", raw or "")
    text = html.unescape(text)
    return WHITESPACE_RE.sub(" ", text).strip()


def int_attr(attrs: dict, name: str, default: int = 0) -> int:
    try:
        return int(attrs.get(name, default))
    except (TypeError, ValueError):
        return default


def locate_posts(dump_dir: str) -> Path:
    base = Path(dump_dir)
    if not base.is_dir():
        raise DumpNotFound(f"dump directory is missing: {base}")
    if (base / "Posts.xml").is_file():
        return base / "Posts.xml"
    for child in sorted(base.iterdir()):
        if child.is_dir() and (child / "Posts.xml").is_file():
            return child / "Posts.xml"
    raise DumpNotFound(f"no Posts.xml at {base} or one level below")


def load_corpus(corpus_dir: str):
    base = Path(corpus_dir)
    missing = [name for name in REQUIRED_CORPUS_FILES if not (base / name).is_file()]
    if not base.is_dir() or missing:
        raise CorpusNotFound(
            f"corpus directory {base} is missing: " + (", ".join(missing) or "directory"))
    try:
        threads = json.loads((base / "threads.json").read_text(encoding="utf-8"))
        splits = json.loads((base / "splits.json").read_text(encoding="utf-8"))
        receipt = json.loads((base / "receipt.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CorpusUnreadable(f"corpus is unreadable: {exc}")
    return threads, splits, receipt, base / "receipt.json"


def read_posts(path: Path):
    try:
        for _, elem in ET.iterparse(path, events=("end",)):
            if elem.tag == "row":
                attrs = dict(elem.attrib)
                elem.clear()
                yield attrs
    except ET.ParseError as exc:
        raise CorpusUnreadable(f"{path.name} is not valid XML: {exc}")


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def best_answer(answers: list[dict]) -> dict:
    # Highest score first, then earliest date, then smallest post Id.
    return min(answers, key=lambda a: (-int_attr(a, "Score"), a.get("CreationDate") or "",
                                       int_attr(a, "Id")))


def build_questions(questions: dict, answers: dict, threads: dict,
                    eval_thread_keys: list[str]):
    rows, skipped = [], 0
    for thread_key in sorted(eval_thread_keys):
        qid = thread_key[len("post-"):] if thread_key.startswith("post-") else thread_key
        question_post = questions.get(qid)
        if question_post is None:
            continue
        thread_answers = answers.get(qid, [])
        if not thread_answers:
            skipped += 1
            continue
        title = clean_text(question_post.get("Title", ""))
        body = clean_text(question_post.get("Body", ""))
        question = title + "\n\n" + body if title and body else (title or body)
        rows.append({
            "id": thread_key,
            "question": question,
            "expectedAnswer": clean_text(best_answer(thread_answers).get("Body", "")),
            "theme": threads[thread_key]["theme"],
            "threadKey": thread_key,
        })
    return rows, skipped


def run(args) -> int:
    threads, splits, receipt, corpus_receipt = load_corpus(args.corpus_dir)
    if (receipt.get("gates") or {}).get("identityDisjoint") is not True:
        raise IdentityDisjointFalse("corpus receipt identityDisjoint is not true")

    posts_path = locate_posts(args.dump_dir)
    questions, answers = {}, {}
    for attrs in read_posts(posts_path):
        post_type = attrs.get("PostTypeId")
        if post_type == "1":
            questions[attrs["Id"]] = attrs
        elif post_type == "2":
            answers.setdefault(attrs.get("ParentId"), []).append(attrs)

    eval_thread_keys = [key for key in splits.get("evalThreadKeys", []) if key in threads]
    rows, skipped = build_questions(questions, answers, threads, eval_thread_keys)
    if not rows:
        raise NoQuestions("the eval split yielded no answerable questions")

    per_theme = Counter(row["theme"] for row in rows)
    out_receipt = {
        "kind": "weft-se-eval-questions-v1",
        "dumpPostsSha256": sha256_file(posts_path),
        "corpusReceiptSha256": sha256_file(corpus_receipt),
        "questionCount": len(rows),
        "skippedNoAnswer": skipped,
        "perTheme": dict(sorted(per_theme.items())),
        "args": {
            "dumpDir": args.dump_dir,
            "corpusDir": args.corpus_dir,
            "out": args.out,
        },
        "mechanicallyVerified": [
            "the question is the question post Title, a blank line, then the Body",
            "the expected answer is the highest-Score answer post; ties break on the "
            "earliest CreationDate, then the smallest post Id",
            "an eval thread with no answer is skipped and counted",
            "the receipt carries hashes and counts only, never question or answer text",
        ],
    }

    out_dir = Path(args.out)
    write_jsonl(out_dir / "eval-questions.jsonl", rows)
    write_json(out_dir / "receipt.json", out_receipt)
    print(json.dumps({"kind": out_receipt["kind"], "questions": len(rows),
                      "skippedNoAnswer": skipped, "out": str(out_dir)}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump-dir", required=True)
    parser.add_argument("--corpus-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    try:
        return run(args)
    except WeftSeEvalQError as exc:
        print(json.dumps({"error": exc.code, "detail": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
