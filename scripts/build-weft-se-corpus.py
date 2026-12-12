#!/usr/bin/env python3
"""Build a Stack Exchange corpus for the Weft downstream benchmark (issue #83).

Reads a site dump directory (Posts.xml, Comments.xml, Users.xml), strips the
HTML to plain text, assigns every unit a theme from the least frequent
supported tag, links answers and comments to their threads, and splits whole
threads into an identity-disjoint eval and train side. Whole components of the
user-thread graph move together, so a user never appears on both sides; they
fill eval from the smallest unit count up, so a giant power-user component
stays in train. The
corpus output carries CC BY-SA text and must never be committed; the receipt
carries counts, hashes and gates only.

Fail-closed: a missing dump file, unreadable XML, or a split that breaks a
gate is a typed error; exit code 2 and no artifact is written.

Usage:
  python scripts/build-weft-se-corpus.py --dump-dir <dir> --out <dir> \
      [--eval-fraction 0.1] [--min-theme-questions 30] [--power-user-cap 100]
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

SEED = 20261130
REQUIRED_FILES = ("Posts.xml", "Comments.xml", "Users.xml")
TAG_RE = re.compile(r"<([^<>]+)>")
WHITESPACE_RE = re.compile(r"\s+")
HTML_DECODE_METHOD = ("html.unescape after tag removal, before whitespace "
                      "normalization")


# ---------------------------------------------------------------------------
# Typed fail-closed errors
# ---------------------------------------------------------------------------

class WeftSeCorpusError(Exception):
    code = "WEFT_SE_CORPUS_ERROR"

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class DumpNotFound(WeftSeCorpusError):
    code = "WEFT_SE_CORPUS_DUMP_NOT_FOUND"


class XmlUnreadable(WeftSeCorpusError):
    code = "WEFT_SE_CORPUS_XML_UNREADABLE"


class SplitNoEvalThreads(WeftSeCorpusError):
    code = "WEFT_SE_CORPUS_SPLIT_NO_EVAL_THREADS"


class SplitNoTrainThreads(WeftSeCorpusError):
    code = "WEFT_SE_CORPUS_SPLIT_NO_TRAIN_THREADS"


class SplitIdentityOverlap(WeftSeCorpusError):
    code = "WEFT_SE_CORPUS_SPLIT_IDENTITY_OVERLAP"


class SplitThreadOverlap(WeftSeCorpusError):
    code = "WEFT_SE_CORPUS_SPLIT_THREAD_OVERLAP"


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
    # newline="" keeps the artifact LF only on Windows.
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def locate_dump(root: str) -> Path:
    """The directory holding the three dump files, at most one level down."""
    base = Path(root)
    if not base.is_dir():
        raise DumpNotFound(f"dump directory is missing: {base}")
    candidates = [base] + [child for child in sorted(base.iterdir()) if child.is_dir()]
    for candidate in candidates:
        if all((candidate / name).is_file() for name in REQUIRED_FILES):
            return candidate
    raise DumpNotFound(
        f"no directory at {base} or one level below holds all of "
        + ", ".join(REQUIRED_FILES))


def read_rows(path: Path):
    try:
        for _, elem in ET.iterparse(path, events=("end",)):
            if elem.tag == "row":
                attrs = dict(elem.attrib)
                elem.clear()
                yield attrs
    except ET.ParseError as exc:
        raise XmlUnreadable(f"{path.name} is not valid XML: {exc}")


def parse_tags(raw: str) -> list[str]:
    """Both dump generations: pipe-delimited and angle-bracket tags."""
    if not raw:
        return []
    if "|" in raw:
        return [tag for tag in raw.split("|") if tag]
    return [tag for tag in TAG_RE.findall(raw)]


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


def user_attr(attrs: dict, name: str):
    value = attrs.get(name)
    if value is None or value == "":
        return None
    try:
        return int(value)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Corpus construction
# ---------------------------------------------------------------------------

def build_corpus(dump: Path, min_theme_questions: int):
    questions, answers = {}, {}
    for attrs in read_rows(dump / "Posts.xml"):
        post_type = attrs.get("PostTypeId")
        if post_type == "1":
            questions[attrs["Id"]] = attrs
        elif post_type == "2":
            answers[attrs["Id"]] = attrs

    question_tags = {}
    tag_counts = Counter()
    for qid, attrs in questions.items():
        tags = parse_tags(attrs.get("Tags", ""))
        question_tags[qid] = tags
        tag_counts.update(tags)
    supported = {tag for tag, count in tag_counts.items()
                 if count >= min_theme_questions}

    themes, dropped = {}, 0
    for qid in questions:
        candidates = [tag for tag in question_tags[qid] if tag in supported]
        if not candidates:
            dropped += 1
            continue
        themes[qid] = min(candidates, key=lambda tag: (tag_counts[tag], tag))

    units = {}
    for qid, theme in themes.items():
        attrs = questions[qid]
        key = "post-" + qid
        units[key] = {
            "key": key,
            "type": "question",
            "text": clean_text(attrs.get("Body")),
            "userId": user_attr(attrs, "OwnerUserId"),
            "createdAt": attrs.get("CreationDate"),
            "parentKey": None,
            "thread": key,
            "theme": theme,
            "score": int_attr(attrs, "Score"),
        }

    for aid, attrs in answers.items():
        parent_qid = attrs.get("ParentId")
        if parent_qid not in themes:
            continue
        key = "post-" + aid
        thread_key = "post-" + parent_qid
        units[key] = {
            "key": key,
            "type": "answer",
            "text": clean_text(attrs.get("Body")),
            "userId": user_attr(attrs, "OwnerUserId"),
            "createdAt": attrs.get("CreationDate"),
            "parentKey": thread_key,
            "thread": thread_key,
            "theme": themes[parent_qid],
            "score": int_attr(attrs, "Score"),
        }

    included_posts = set(units)
    for attrs in read_rows(dump / "Comments.xml"):
        post_id = attrs.get("PostId")
        post_key = "post-" + post_id if post_id else None
        if post_key not in included_posts:
            continue
        key = "comment-" + attrs["Id"]
        parent = units[post_key]
        units[key] = {
            "key": key,
            "type": "comment",
            "text": clean_text(attrs.get("Text")),
            "userId": user_attr(attrs, "UserId"),
            "createdAt": attrs.get("CreationDate"),
            "parentKey": post_key,
            "thread": parent["thread"],
            "theme": parent["theme"],
            "score": 0,
        }

    thread_units = defaultdict(list)
    for key, unit in units.items():
        thread_units[unit["thread"]].append(key)
    threads = {}
    for thread_key, keys in thread_units.items():
        qid = thread_key[len("post-"):]
        threads[thread_key] = {
            "theme": themes[qid],
            "questionKey": thread_key,
            "unitKeys": sorted(keys),
            "answerCount": sum(1 for key in keys if units[key]["type"] == "answer"),
            "eval": False,
        }
    return units, threads, themes, dropped


# ---------------------------------------------------------------------------
# Identity-disjoint split
# ---------------------------------------------------------------------------

def split_threads(units: dict, threads: dict, eval_fraction: float,
                  power_user_cap: int):
    user_units = Counter(unit["userId"] for unit in units.values()
                         if unit["userId"] is not None)
    exempt = sorted(uid for uid, count in user_units.items() if count > power_user_cap)
    exempt_set = set(exempt)

    user_threads = defaultdict(set)
    for unit in units.values():
        if unit["userId"] is not None and unit["userId"] not in exempt_set:
            user_threads[unit["userId"]].add(unit["thread"])

    parent = {thread_key: thread_key for thread_key in threads}

    def find(node: str) -> str:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for thread_set in user_threads.values():
        members = sorted(thread_set)
        for other in members[1:]:
            ra, rb = find(members[0]), find(other)
            if ra != rb:
                parent[rb] = ra

    grouped = defaultdict(list)
    for thread_key in threads:
        grouped[find(thread_key)].append(thread_key)
    unit_count = {thread_key: len(thread["unitKeys"])
                  for thread_key, thread in threads.items()}
    components = [sorted(component) for component in grouped.values()]
    # Smallest component first: a giant power-user-connected blob must stay in
    # train, not swallow the whole eval budget. Tie-break on the smallest key.
    components.sort(key=lambda component: (
        sum(unit_count[key] for key in component), component[0]))

    total_units = len(units)
    eval_threads, eval_units = set(), 0
    for component in components:
        if total_units and eval_units / total_units >= eval_fraction:
            break
        eval_threads.update(component)
        eval_units += sum(len(threads[key]["unitKeys"]) for key in component)
    train_threads = set(threads) - eval_threads

    if not eval_threads:
        raise SplitNoEvalThreads("the split assigned no eval thread")
    if not train_threads:
        raise SplitNoTrainThreads("the split assigned no train thread")
    if eval_threads & train_threads:
        raise SplitThreadOverlap("a thread appears on both split sides")

    sides = defaultdict(set)
    for uid, thread_set in user_threads.items():
        for thread_key in thread_set:
            sides[uid].add("eval" if thread_key in eval_threads else "train")
    leaking = sorted(uid for uid, seen in sides.items() if len(seen) > 1)
    if leaking:
        raise SplitIdentityOverlap(
            "users appear on both split sides: " + ", ".join(map(str, leaking)))

    for thread_key in threads:
        threads[thread_key]["eval"] = thread_key in eval_threads
    achieved = (eval_units / total_units) if total_units else 0.0
    return {
        "evalThreadKeys": sorted(eval_threads),
        "trainThreadKeys": sorted(train_threads),
        "exemptUserIds": exempt,
        "achievedEvalUnitShare": achieved,
    }, eval_units


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def run(args) -> int:
    dump = locate_dump(args.dump_dir)
    units, threads, themes, dropped = build_corpus(dump, args.min_theme_questions)
    splits, eval_units = split_threads(units, threads, args.eval_fraction,
                                       args.power_user_cap)

    question_counts = Counter(unit["theme"] for unit in units.values()
                              if unit["type"] == "question")
    receipt = {
        "kind": "weft-se-corpus-v1",
        "seed": SEED,
        "args": {
            "dumpDir": args.dump_dir,
            "out": args.out,
            "evalFraction": args.eval_fraction,
            "minThemeQuestions": args.min_theme_questions,
            "powerUserCap": args.power_user_cap,
        },
        "dumpFiles": {name: {"path": str(dump / name),
                             "sha256": sha256_file(dump / name)}
                      for name in REQUIRED_FILES},
        "counts": {
            "units": len(units),
            "threads": len(threads),
            "questions": sum(1 for u in units.values() if u["type"] == "question"),
            "answers": sum(1 for u in units.values() if u["type"] == "answer"),
            "comments": sum(1 for u in units.values() if u["type"] == "comment"),
            "themes": len(set(themes.values())),
            "evalThreads": len(splits["evalThreadKeys"]),
            "trainThreads": len(splits["trainThreadKeys"]),
            "evalUnits": eval_units,
            "trainUnits": len(units) - eval_units,
            "perThemeQuestions": dict(sorted(question_counts.items())),
        },
        "gates": {
            "identityDisjoint": True,
            "threadDisjoint": True,
            "minThemeQuestions": args.min_theme_questions,
            "powerUserCap": args.power_user_cap,
            "powerUserExemptCount": len(splits["exemptUserIds"]),
            "powerUserExemptUserIds": splits["exemptUserIds"],
        },
        "droppedUnsupportedTagThreads": dropped,
        "htmlDecodeMethod": HTML_DECODE_METHOD,
        "mechanicallyVerified": [
            "theme is the least frequent tag on the question among tags carried by at "
            "least min-theme-questions questions, ties broken lexicographically",
            "a question with no supported tag is dropped with its answers and comments",
            "answers and comments inherit their question's thread and theme",
            "whole user-thread graph components move together, so no non-exempt user "
            "appears on both split sides",
            "components fill eval in ascending unit-count order, so a giant "
            "power-user-connected component stays in train",
            "the receipt carries counts and hashes only, never unit text",
        ],
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "units.json", units)
    write_json(out_dir / "threads.json", threads)
    write_json(out_dir / "splits.json", splits)
    write_json(out_dir / "receipt.json", receipt)
    print(json.dumps({"kind": receipt["kind"], "units": len(units),
                      "threads": len(threads), "out": str(out_dir)}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--eval-fraction", type=float, default=0.1)
    parser.add_argument("--min-theme-questions", type=int, default=30)
    parser.add_argument("--power-user-cap", type=int, default=100)
    args = parser.parse_args()
    try:
        return run(args)
    except WeftSeCorpusError as exc:
        print(json.dumps({"error": exc.code, "detail": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
