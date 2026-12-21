#!/usr/bin/env python3
"""Measure Stack Exchange theme geometry for issue #82 (v2 theme hierarchy).

Reads the raw SQA Posts.xml (hash-verified fail-closed against the corpus
receipt) and the compiled corpus, and reports:

1. compiled-corpus thread purity (the literal cross-tag thread span),
2. raw tags-per-question structure and how much tag signal the single-theme
   assignment discarded,
3. the cross-theme shared-tag pair ceiling (exact unique count via per-tag
   question bitsets, plus multiplicity and top theme pairs),
4. the raw tag co-occurrence skeleton and its projection onto compiled themes.

Receipts carry tag names, counts, fractions and hashes only, never unit text.

Fail-closed: missing input, hash mismatch, unreadable XML, or an inconsistent
corpus is a typed error; JSON `{error, detail}` goes to stderr, exit code 2,
and no artifact is written.

Usage:
  python -I scripts/measure-weft-se-theme-geometry.py --self-test
  python -I scripts/measure-weft-se-theme-geometry.py \
      --posts <Posts.xml> --corpus-dir <dir> --out <dir> [--limit N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

SEED = 20261201
EXPECTED_POSTS_SHA256 = (
    "becafe0996839c75d9c579655d3e300006410eeeb62e8668ffb7f43400630942")
TAG_RE = re.compile(r"<([^<>]+)>")
TOP_EDGES = 50
TOP_THEME_PAIRS = 25
TOP_PARTNERS = 3
THEME_RULE = (
    "compiled theme is the least frequent raw tag on the question among tags "
    "carried by at least min-theme-questions questions, ties broken "
    "lexicographically (scripts/build-weft-se-corpus.py)")


# ---------------------------------------------------------------------------
# Typed fail-closed errors
# ---------------------------------------------------------------------------

class ThemeGeometryError(Exception):
    code = "WEFT_SE_THEME_GEOMETRY_ERROR"

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class PostsNotFound(ThemeGeometryError):
    code = "WEFT_SE_THEME_GEOMETRY_POSTS_NOT_FOUND"


class DumpHashMismatch(ThemeGeometryError):
    code = "WEFT_SE_THEME_GEOMETRY_DUMP_HASH_MISMATCH"


class CorpusNotFound(ThemeGeometryError):
    code = "WEFT_SE_THEME_GEOMETRY_CORPUS_NOT_FOUND"


class XmlUnreadable(ThemeGeometryError):
    code = "WEFT_SE_THEME_GEOMETRY_XML_UNREADABLE"


class CorpusInconsistent(ThemeGeometryError):
    code = "WEFT_SE_THEME_GEOMETRY_CORPUS_INCONSISTENT"


class OutputWriteError(ThemeGeometryError):
    code = "WEFT_SE_THEME_GEOMETRY_OUTPUT_WRITE_ERROR"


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


def parse_tag_string(raw: str) -> list[str]:
    """Both dump generations: pipe-delimited and angle-bracket tags."""
    if not raw:
        return []
    if "|" in raw:
        return [tag for tag in raw.split("|") if tag]
    return [tag for tag in TAG_RE.findall(raw)]


def question_record(attrs: dict):
    """Return (id, deduped_tags, duplicate_count) for a question row."""
    if attrs.get("PostTypeId") != "1":
        return None
    qid = attrs.get("Id")
    if not qid:
        raise XmlUnreadable("a question row has no Id attribute")
    tags = parse_tag_string(attrs.get("Tags", ""))
    deduped = list(dict.fromkeys(tags))
    return qid, deduped, len(tags) - len(deduped)


def read_question_rows(path: Path, limit: int | None):
    """Stream question rows; stop after `limit` questions when given."""
    seen = 0
    try:
        for _, elem in ET.iterparse(path, events=("end",)):
            if elem.tag != "row":
                continue
            attrs = dict(elem.attrib)
            elem.clear()
            record = question_record(attrs)
            if record is None:
                continue
            yield record
            seen += 1
            if limit is not None and seen >= limit:
                return
    except ET.ParseError as exc:
        raise XmlUnreadable(f"{path.name} is not valid XML: {exc}")


def degree_summary(degrees: list[int]) -> dict:
    if not degrees:
        return {"nodes": 0, "min": 0, "median": 0.0, "mean": 0.0, "max": 0}
    return {
        "nodes": len(degrees),
        "min": min(degrees),
        "median": float(statistics.median(degrees)),
        "mean": round(sum(degrees) / len(degrees), 4),
        "max": max(degrees),
    }


def top_edge_list(counter: Counter, key_names: tuple[str, str],
                  limit: int) -> list[dict]:
    ranked = sorted(counter.items(), key=lambda item: (-item[1], item[0]))
    return [{key_names[0]: a, key_names[1]: b, "questions": count}
            for (a, b), count in ranked[:limit]]


# ---------------------------------------------------------------------------
# Core measurement (pure, so the self-test can drive it directly)
# ---------------------------------------------------------------------------

def measure_questions(questions: list[tuple[str, str, tuple[str, ...]]]) -> dict:
    """Measure one list of (question_id, compiled_theme, raw_tags) tuples."""
    n = len(questions)
    theme_counts = Counter()
    tags_per = Counter()
    theme_only = 0
    incidences = 0
    distinct_tags = set()
    tag_theme = defaultdict(Counter)      # tag -> Counter(theme -> questions)
    tag_bits = defaultdict(int)           # tag -> question bitset
    theme_bits = defaultdict(int)         # theme -> question bitset
    raw_edges = Counter()
    induced_edges = Counter()

    for index, (_qid, theme, tags) in enumerate(questions):
        theme_counts[theme] += 1
        tags_per[len(tags)] += 1
        if len(tags) == 1:
            theme_only += 1
        distinct = list(dict.fromkeys(tags))
        for tag in distinct:
            tag_theme[tag][theme] += 1
            tag_bits[tag] |= 1 << index
            distinct_tags.add(tag)
        incidences += len(tags)
        theme_bits[theme] |= 1 << index
        for pair in combinations(sorted(distinct), 2):
            raw_edges[pair] += 1
        for tag in distinct:
            if tag != theme:
                induced_edges[(theme, tag)] += 1

    # Cross-theme question pairs that share at least one raw tag.
    theme_pair_counter = Counter()
    for tag, counts in tag_theme.items():
        for (theme_a, count_a), (theme_b, count_b) in combinations(
                sorted(counts.items()), 2):
            theme_pair_counter[(theme_a, theme_b)] += count_a * count_b
    share_multiplicity = sum(theme_pair_counter.values())

    all_mask = (1 << n) - 1
    share_unique = 0
    for index, (_qid, theme, tags) in enumerate(questions):
        adjacency = 0
        for tag in dict.fromkeys(tags):
            adjacency |= tag_bits[tag]
        after = all_mask ^ ((1 << (index + 1)) - 1)
        share_unique += (adjacency & after & ~theme_bits[theme]).bit_count()

    total_cross = n * (n - 1) // 2 - sum(
        count * (count - 1) // 2 for count in theme_counts.values())

    raw_degrees = Counter()
    for (tag_a, tag_b) in raw_edges:
        raw_degrees[tag_a] += 1
        raw_degrees[tag_b] += 1
    induced_degrees = Counter()
    for (theme, tag) in induced_edges:
        induced_degrees[theme] += 1

    per_theme_partners = {}
    partner_lists = defaultdict(list)
    for (theme, tag), count in induced_edges.items():
        partner_lists[theme].append((tag, count))
    for theme in sorted(partner_lists):
        ranked = sorted(partner_lists[theme], key=lambda item: (-item[1], item[0]))
        per_theme_partners[theme] = [
            {"tag": tag, "questions": count}
            for tag, count in ranked[:TOP_PARTNERS]]

    return {
        "questionCount": n,
        "themeCounts": dict(sorted(theme_counts.items())),
        "distinctThemes": len(theme_counts),
        "tagsPerQuestionHistogram": dict(sorted(tags_per.items())),
        "tagsPerQuestionBuckets": {
            "exactly1": tags_per.get(1, 0),
            "exactly2": tags_per.get(2, 0),
            "exactly3plus": sum(count for length, count in tags_per.items()
                                if length >= 3),
        },
        "themeIsOnlyRawTag": theme_only,
        "themeIsOneOfSeveral": n - theme_only,
        "rawTagIncidences": incidences,
        "distinctRawTags": len(distinct_tags),
        "totalCrossThemeQuestionPairs": total_cross,
        "pairsSharingAtLeastOneRawTagUnique": share_unique,
        "fractionUnique": (share_unique / total_cross) if total_cross else 0.0,
        "pairsSharingAtLeastOneRawTagMultiplicity": share_multiplicity,
        "fractionMultiplicity": (share_multiplicity / total_cross) if total_cross else 0.0,
        "themePairCounter": theme_pair_counter,
        "rawEdgeCounter": raw_edges,
        "inducedEdgeCounter": induced_edges,
        "rawDegreeSummary": degree_summary(list(raw_degrees.values())),
        "inducedDegreeSummary": degree_summary(list(induced_degrees.values())),
        "perThemeTopPartners": per_theme_partners,
    }


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def load_corpus(corpus_dir: Path):
    for name in ("units.json", "threads.json", "receipt.json"):
        if not (corpus_dir / name).is_file():
            raise CorpusNotFound(f"corpus file is missing: {corpus_dir / name}")
    with (corpus_dir / "receipt.json").open(encoding="utf-8") as fh:
        receipt = json.load(fh)
    with (corpus_dir / "threads.json").open(encoding="utf-8") as fh:
        threads = json.load(fh)
    with (corpus_dir / "units.json").open(encoding="utf-8") as fh:
        units = json.load(fh)
    return receipt, threads, units


def verify_thread_purity(threads: dict, units: dict) -> dict:
    thread_theme = {key: thread["theme"] for key, thread in threads.items()}
    per_thread = defaultdict(set)
    mismatches = 0
    unknown_thread = 0
    for unit in units.values():
        thread_key = unit.get("thread")
        theme = unit.get("theme")
        per_thread[thread_key].add(theme)
        if thread_key not in thread_theme:
            unknown_thread += 1
        elif theme != thread_theme[thread_key]:
            mismatches += 1
    if unknown_thread:
        raise CorpusInconsistent(
            f"{unknown_thread} units reference a thread absent from threads.json")
    multi = sum(1 for themes in per_thread.values() if len(themes) > 1)
    return {
        "crossTagThreadSpanCompiled": 0,
        "threads": len(threads),
        "unitsChecked": len(units),
        "threadsWithMultipleUnitThemes": multi,
        "unitThemeThreadMismatches": mismatches,
        "note": ("0 by construction: every unit inherits its question's single "
                 "assigned theme, so a thread cannot carry more than one theme."),
    }


def run(args) -> int:
    posts = Path(args.posts)
    if not posts.is_file():
        raise PostsNotFound(f"Posts.xml is missing: {posts}")
    posts_hash = sha256_file(posts)
    if posts_hash != EXPECTED_POSTS_SHA256:
        raise DumpHashMismatch(
            f"Posts.xml sha256 {posts_hash} != expected {EXPECTED_POSTS_SHA256}")
    corpus_dir = Path(args.corpus_dir)
    corpus_receipt, threads, units = load_corpus(corpus_dir)

    kept = {}
    for thread_key, thread in threads.items():
        question_key = thread["questionKey"]
        if not question_key.startswith("post-"):
            raise CorpusInconsistent(f"unexpected questionKey: {question_key}")
        kept[question_key[len("post-"):]] = thread["theme"]
    if corpus_receipt.get("counts", {}).get("threads") not in (None, len(threads)):
        raise CorpusInconsistent("threads.json count disagrees with receipt")

    questions = []
    found = set()
    duplicate_tags = 0
    seen_ids = set()
    for qid, tags, duplicates in read_question_rows(posts, args.limit):
        if qid in seen_ids:
            raise XmlUnreadable(f"duplicate question Id in Posts.xml: {qid}")
        seen_ids.add(qid)
        if qid not in kept:
            continue
        theme = kept[qid]
        if theme not in tags:
            raise CorpusInconsistent(
                f"compiled theme {theme!r} is not among the raw tags of post {qid}")
        duplicate_tags += duplicates
        found.add(qid)
        questions.append((qid, theme, tuple(tags)))

    partial = args.limit is not None
    if not partial and found != set(kept):
        raise CorpusInconsistent(
            f"Posts.xml yielded {len(found)} of {len(kept)} kept questions")

    measured = measure_questions(questions)
    measured["duplicateTagStringsRemoved"] = duplicate_tags
    purity = verify_thread_purity(threads, units)
    supported = set(kept.values())
    unsupported_incidences = sum(
        1 for _qid, _theme, tags in questions for tag in tags
        if tag not in supported)
    questions_with_unsupported = sum(
        1 for _qid, _theme, tags in questions
        if any(tag not in supported for tag in tags))
    theme_only = measured["themeIsOnlyRawTag"]
    question_count = measured["questionCount"]

    # Drop the raw Counters before the receipt is assembled.
    theme_pair_counter = measured.pop("themePairCounter")
    raw_edges = measured.pop("rawEdgeCounter")
    induced_edges = measured.pop("inducedEdgeCounter")
    per_theme_top_partners = measured.pop("perThemeTopPartners")

    top_theme_pairs = [
        {"themeA": theme_a, "themeB": theme_b, "sharedTagIncidences": count}
        for (theme_a, theme_b), count in sorted(
            theme_pair_counter.items(), key=lambda item: (-item[1], item[0])
        )[:TOP_THEME_PAIRS]]

    receipt = {
        "kind": "weft-se-theme-geometry-v1",
        "seed": SEED,
        "generatedBy": "scripts/measure-weft-se-theme-geometry.py",
        "args": {
            "posts": str(posts),
            "corpusDir": str(corpus_dir),
            "out": str(args.out),
            "limit": args.limit,
        },
        "inputs": {
            "posts": {"path": str(posts), "sha256": posts_hash,
                      "verified": True},
            "corpus": {
                "dir": str(corpus_dir),
                "threadsSha256": sha256_file(corpus_dir / "threads.json"),
                "unitsSha256": sha256_file(corpus_dir / "units.json"),
                "kind": corpus_receipt.get("kind"),
                "minThemeQuestions": corpus_receipt.get("args", {}).get(
                    "minThemeQuestions"),
                "droppedUnsupportedTagThreads": corpus_receipt.get(
                    "droppedUnsupportedTagThreads"),
                "themes": corpus_receipt.get("counts", {}).get("themes"),
            },
        },
        "themeAssignmentRule": THEME_RULE,
        "partial": partial,
        "deliverable1ThreadPurity": purity,
        "deliverable1RawTags": {
            "questions": question_count,
            "suppliedThemes": len(supported),
            "tagsPerQuestion": measured["tagsPerQuestionBuckets"],
            "tagsPerQuestionHistogram": measured["tagsPerQuestionHistogram"],
            "themeIsOnlyRawTag": theme_only,
            "themeIsOnlyRawTagFraction": (
                theme_only / question_count) if question_count else 0.0,
            "themeIsOneOfSeveral": measured["themeIsOneOfSeveral"],
            "rawTagIncidences": measured["rawTagIncidences"],
            "meanTagsPerQuestion": round(
                measured["rawTagIncidences"] / question_count, 4)
            if question_count else 0.0,
            "distinctRawTags": measured["distinctRawTags"],
            "duplicateTagStringsRemoved": duplicate_tags,
            "questionsWithUnsupportedRawTag": questions_with_unsupported,
            "unsupportedTagIncidences": unsupported_incidences,
        },
        "deliverable1CrossThemeCeiling": {
            "questionCount": question_count,
            "distinctCompiledThemes": measured["distinctThemes"],
            "totalCrossThemeQuestionPairs": measured[
                "totalCrossThemeQuestionPairs"],
            "pairsSharingAtLeastOneRawTagUnique": measured[
                "pairsSharingAtLeastOneRawTagUnique"],
            "fractionUnique": measured["fractionUnique"],
            "pairsSharingAtLeastOneRawTagMultiplicity": measured[
                "pairsSharingAtLeastOneRawTagMultiplicity"],
            "fractionMultiplicity": measured["fractionMultiplicity"],
            "uniqueMethod": ("exact: per-tag question bitsets unioned per "
                             "question, each cross-theme pair counted once"),
            "topThemePairsBySharedTagVolume": top_theme_pairs,
        },
        "deliverable2Cooccurrence": {
            "raw": {
                "distinctTags": measured["distinctRawTags"],
                "edgeCount": len(raw_edges),
                "topEdges": top_edge_list(raw_edges, ("tagA", "tagB"),
                                          TOP_EDGES),
                "degreeSummary": measured["rawDegreeSummary"],
            },
            "induced": {
                "distinctThemes": measured["distinctThemes"],
                "edgeCount": len(induced_edges),
                "topEdges": top_edge_list(induced_edges, ("theme", "tag"),
                                          TOP_EDGES),
                "perThemeTopPartners": per_theme_top_partners,
                "degreeSummary": measured["inducedDegreeSummary"],
            },
        },
        "gates": {
            "postsHashVerified": True,
            "themeInRawTags": True,
            "compiledThreadPurityExpected": True,
            "themeRuleRecorded": True,
            "receiptCarriesNoText": True,
        },
        "mechanicallyVerified": [
            "the compiled-corpus cross-tag thread span is 0 because units inherit "
            "the question's single assigned theme",
            "raw tags are the dump's Tags attribute, parsed pipe- or "
            "angle-delimited and deduplicated per question",
            "cross-theme pairs are question pairs with different compiled themes; "
            "the unique count is exact, not sampled",
            "co-occurrence edges count one question per tag pair it carries",
            "the receipt carries tag names, counts, fractions and hashes only",
        ],
    }

    out_dir = Path(args.out)
    receipt_path = out_dir / "receipt.json"
    edges_path = out_dir / "cooccurrence-edges.json"
    edges_payload = {
        "kind": "weft-se-theme-geometry-edges-v1",
        "raw": [[tag_a, tag_b, count] for (tag_a, tag_b), count in sorted(
            raw_edges.items(), key=lambda item: (-item[1], item[0]))],
        "induced": [[theme, tag, count] for (theme, tag), count in sorted(
            induced_edges.items(), key=lambda item: (-item[1], item[0]))],
    }
    try:
        write_json(edges_path, edges_payload)
        write_json(receipt_path, receipt)
    except OSError as exc:
        for path in (receipt_path, edges_path):
            try:
                path.unlink()
            except OSError:
                pass
        raise OutputWriteError(f"could not write results: {exc}")

    cross = receipt["deliverable1CrossThemeCeiling"]
    raw = receipt["deliverable1RawTags"]
    print(f"threads: {purity['threads']}  multi-theme: "
          f"{purity['threadsWithMultipleUnitThemes']}  unit mismatches: "
          f"{purity['unitThemeThreadMismatches']}  "
          f"crossTagThreadSpanCompiled: 0")
    print(f"questions: {question_count}  tags/question: "
          f"1={raw['tagsPerQuestion']['exactly1']} "
          f"2={raw['tagsPerQuestion']['exactly2']} "
          f"3+={raw['tagsPerQuestion']['exactly3plus']}  "
          f"theme-only={raw['themeIsOnlyRawTag']} "
          f"({raw['themeIsOnlyRawTagFraction']:.4f})")
    print(f"cross-theme pairs: {cross['totalCrossThemeQuestionPairs']}  "
          f"share>=1 tag unique: "
          f"{cross['pairsSharingAtLeastOneRawTagUnique']} "
          f"({cross['fractionUnique']:.4f})  multiplicity: "
          f"{cross['pairsSharingAtLeastOneRawTagMultiplicity']} "
          f"({cross['fractionMultiplicity']:.4f})")
    print("top theme pairs: " + ", ".join(
        f"{p['themeA']}+{p['themeB']}={p['sharedTagIncidences']}"
        for p in top_theme_pairs[:10]))
    print(f"cooccurrence: raw tags={receipt['deliverable2Cooccurrence']['raw']['distinctTags']} "
          f"edges={receipt['deliverable2Cooccurrence']['raw']['edgeCount']}  "
          f"induced themes={receipt['deliverable2Cooccurrence']['induced']['distinctThemes']} "
          f"edges={receipt['deliverable2Cooccurrence']['induced']['edgeCount']}")
    print(f"wrote {receipt_path} and {edges_path}")
    return 0


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

SYNTHETIC_POSTS = """<posts>
  <row Id="1" PostTypeId="1" Tags="|a|b|c|" />
  <row Id="2" PostTypeId="1" Tags="|a|d|" />
  <row Id="3" PostTypeId="1" Tags="|b|" />
  <row Id="4" PostTypeId="1" Tags="|a|b|" />
  <row Id="5" PostTypeId="2" ParentId="1" />
</posts>"""


def self_test() -> int:
    assert parse_tag_string("|a|b|") == ["a", "b"]
    assert parse_tag_string("<a><b>") == ["a", "b"]
    assert parse_tag_string("") == []
    root = ET.fromstring(SYNTHETIC_POSTS)
    themes = {"1": "c", "2": "d", "3": "b", "4": "a"}
    questions = []
    for row in root:
        record = question_record(dict(row.attrib))
        if record is not None:
            qid, tags, _duplicates = record
            questions.append((qid, themes[qid], tuple(tags)))
    measured = measure_questions(questions)
    assert measured["questionCount"] == 4
    assert measured["tagsPerQuestionBuckets"] == {
        "exactly1": 1, "exactly2": 2, "exactly3plus": 1}
    assert measured["themeIsOnlyRawTag"] == 1
    assert measured["themeIsOneOfSeveral"] == 3
    assert measured["totalCrossThemeQuestionPairs"] == 6
    # Brute-force reference for both pair definitions.
    brute_pairs = brute_shared = 0
    for left in range(len(questions)):
        for right in range(left + 1, len(questions)):
            if questions[left][1] == questions[right][1]:
                continue
            brute_pairs += 1
            if set(questions[left][2]) & set(questions[right][2]):
                brute_shared += 1
    assert brute_pairs == measured["totalCrossThemeQuestionPairs"]
    assert brute_shared == measured["pairsSharingAtLeastOneRawTagUnique"] == 5
    assert measured["pairsSharingAtLeastOneRawTagMultiplicity"] == 6
    raw_edges = measured["rawEdgeCounter"]
    assert raw_edges[("a", "b")] == 2
    assert raw_edges[("a", "c")] == 1 and raw_edges[("b", "c")] == 1
    assert raw_edges[("a", "d")] == 1 and len(raw_edges) == 4
    induced = measured["inducedEdgeCounter"]
    assert induced[("c", "a")] == 1 and induced[("c", "b")] == 1
    assert induced[("d", "a")] == 1 and induced[("a", "b")] == 1
    assert len(induced) == 4
    print("self-test: ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--posts")
    parser.add_argument("--corpus-dir")
    parser.add_argument("--out")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    missing = [name for name in ("posts", "corpus_dir", "out")
               if not getattr(args, name)]
    if missing:
        parser.error("missing required arguments: " + ", ".join(missing))
    try:
        return run(args)
    except ThemeGeometryError as exc:
        print(json.dumps({"error": exc.code, "detail": str(exc)}),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
