#!/usr/bin/env python3
"""Compile an Enron maildir into a Weft v2 thread corpus (issue #84).

Reads a standard maildir tree (maildir/<user>/<folder>/{cur,new}/...) and
writes the same corpus file set as build-weft-se-corpus.py, plus the linker
pair table build-weft-se-pairs.py emits:

  units.json    one unit per email body, normalized to single-line text
  threads.json  threads keyed by Message-ID / In-Reply-To / References only
  splits.json   train/eval thread split (train and eval threads disjoint)
  train.jsonl   pair table, train thread side
  eval.jsonl    pair table, eval thread side
  receipt.json  counts, hashes, gates only; never unit text

Threading is header-only by default. In-Reply-To wins, then the last
References id that resolves to a selected message. An email without a
Message-ID is still a unit: it lands in its own singleton thread, mirroring
the Stack Exchange corpus, where every unit belongs to a thread. With
--subject-fallback, lone non-header-linked emails are additionally grouped by
normalized subject; those threads get "heuristic": true in threads.json and
are counted separately (heuristicThreads vs headerVerifiedThreads).

Enron has no tags, so the mailbox owner (the maildir user) is the theme
analog. That carries the three Stack Exchange pair types over unchanged:

  enron-same-thread-positive                  two emails, same thread
  enron-same-user-different-thread-negative   two emails, same mailbox owner,
                                              different threads
  enron-different-user-negative               two emails, different mailbox owners

Pair records keep exactly the build-weft-se-pairs.py keys: id, textA, textB,
label, provenance.themes (the two mailbox owners), pairType.

--format edrm-zl reads the EDRM Enron v2 (ZL Technologies) archives directly,
without extracting them: --maildir is a directory of per-custodian ZIPs (or one
ZIP). The ZL XML load file supplies the DocType="Message" documents and their
native .eml paths; bodies come from the native .eml, parsed with the same
normalizer as maildir mode (the plain-text renderings repeat a header prelude,
so the native is the cleaner body source). Threads come from the Outlook
Thread-Index header: base64, the first 22 bytes identify the conversation, a
reply appends 5 bytes, so the parent is the value minus its final 5 bytes.
Thread membership is the shared 22-byte prefix and parent chains are
header-verified reply structure. A documented trap: roughly 40% of messages
carry the colonless line "Microsoft Mail Internet Headers Version 2.0" inside
the header block, which Python's email parser treats as the body separator and
silently drops Thread-Index; that line is removed before parsing. The mailbox
owner analog is the custodian (the ZIP's user), so a single-custodian archive
structurally has no different-user pool; edrm-zl skips an empty pair type
instead of failing, while maildir mode keeps the empty-pool gate.

Fail-closed: a missing maildir/EDRM input, missing or unreadable source
metadata, an unreadable archive or XML load file, an empty selection, an empty
pool (maildir), or a split that lets an eval thread reach the train side is a
typed error; exit code 2 and no artifact is written.

Usage:
  python scripts/build-weft-enron-threads.py --maildir <dir> --out <dir> \
      [--format {maildir,edrm-zl}] [--seed 20261201] \
      [--sample-users N] [--max-emails N] \
      [--source-metadata data/enron/source.json] [--subject-fallback] \
      [--eval-fraction 0.1] [--pairs-per-type 50000] \
      [--eval-pairs-per-type 2000]
"""

from __future__ import annotations

import argparse
import base64
import bisect
import hashlib
import html
import json
import os
import random
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from email import policy
from email.parser import BytesParser
from pathlib import Path

SEED = 20261201
THREAD_INDEX_CONVERSATION_BYTES = 22
THREAD_INDEX_REPLY_BYTES = 5
TRAP_LINE_BYTES = b"microsoft mail internet headers version 2.0"
EDRM_ZIP_RE = re.compile(r"^edrm-enron-v2_(?P<custodian>.+?)_xml\.zip$",
                         re.IGNORECASE)
THREAD_SOURCE = {"maildir": "reply-headers",
                 "edrm-zl": "exchange-thread-index"}
# Copied verbatim from data/enron-hunt/edrm-enron-v2-threadindex/source.json
# (licenseTerms). Attribution to ZL Technologies is required by CC BY 3.0 US.
CC_BY_3_LICENSE = {
    "name": "Creative Commons Attribution 3.0 United States",
    "id": "CC-BY-3.0-US",
    "url": "http://creativecommons.org/licenses/by/3.0/us/",
    "attributionParty": "ZL Technologies, Inc. (http://www.zlti.com).",
    "attributionNotice": (
        "EDRM Enron Email Data Set has been produced in EML, PST and NSF "
        "format by ZL Technologies, Inc. This Data Set is licensed under a "
        "Creative Commons Attribution 3.0 United States License "
        "<http://creativecommons.org/licenses/by/3.0/us/> . To provide "
        "attribution, please cite to \"ZL Technologies, Inc. "
        "(http://www.zlti.com).\""),
}
TYPE_ORDER = (
    ("enron-same-thread-positive", "positive"),
    ("enron-same-user-different-thread-negative", "negative"),
    ("enron-different-user-negative", "negative"),
)
PAIR_TYPE_MAPPING = {
    "enron-same-thread-positive": "two emails in one thread",
    "enron-same-user-different-thread-negative": (
        "two emails with the same mailbox owner in different threads"),
    "enron-different-user-negative": "two emails from different mailbox owners",
}
OUTPUT_FILES = ("units.json", "threads.json", "splits.json",
                "train.jsonl", "eval.jsonl")
WHITESPACE_RE = re.compile(r"\s+")
ANGLE_ID_RE = re.compile(r"<[^<>]+>")
SUBJECT_PREFIX_RE = re.compile(r"^\s*(?:(?:re|fw|fwd)\s*:\s*)+", re.IGNORECASE)
HTML_TAG_RE = re.compile(r"<[^<>]+>")
NORMALIZATION = (
    "body text: html.unescape then whitespace collapsed to one line; HTML "
    "parts have tags stripped before unescaping, plain-text angle brackets "
    "are preserved; multipart prefers the first text/plain part")


# ---------------------------------------------------------------------------
# Typed fail-closed errors
# ---------------------------------------------------------------------------

class WeftEnronThreadsError(Exception):
    code = "WEFT_ENRON_THREADS_ERROR"

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class MaildirNotFound(WeftEnronThreadsError):
    code = "WEFT_ENRON_THREADS_MAILDIR_NOT_FOUND"


class NoEmailsSelected(WeftEnronThreadsError):
    code = "WEFT_ENRON_THREADS_NO_EMAILS"


class SourceMetadataNotFound(WeftEnronThreadsError):
    code = "WEFT_ENRON_THREADS_SOURCE_METADATA_NOT_FOUND"


class SourceMetadataUnreadable(WeftEnronThreadsError):
    code = "WEFT_ENRON_THREADS_SOURCE_METADATA_UNREADABLE"


class SplitNoEvalThreads(WeftEnronThreadsError):
    code = "WEFT_ENRON_THREADS_SPLIT_NO_EVAL_THREADS"


class SplitNoTrainThreads(WeftEnronThreadsError):
    code = "WEFT_ENRON_THREADS_SPLIT_NO_TRAIN_THREADS"


class ThreadSplitLeak(WeftEnronThreadsError):
    code = "WEFT_ENRON_THREAD_SPLIT_LEAK"


class SplitStarvesPositives(WeftEnronThreadsError):
    code = "WEFT_ENRON_THREADS_SPLIT_STARVES_POSITIVES"


class EmptyPool(WeftEnronThreadsError):
    code = "WEFT_ENRON_THREADS_EMPTY_POOL"


class TypeInvariantBroken(WeftEnronThreadsError):
    code = "WEFT_ENRON_THREADS_TYPE_INVARIANT_BROKEN"


class EdrmInputNotFound(WeftEnronThreadsError):
    code = "WEFT_ENRON_THREADS_EDRM_INPUT_NOT_FOUND"


class EdrmArchiveUnreadable(WeftEnronThreadsError):
    code = "WEFT_ENRON_THREADS_EDRM_ARCHIVE_UNREADABLE"


class EdrmXmlUnreadable(WeftEnronThreadsError):
    code = "WEFT_ENRON_THREADS_EDRM_XML_UNREADABLE"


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


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def load_source_metadata(path: str) -> dict:
    p = Path(path)
    if not p.is_file():
        raise SourceMetadataNotFound(f"source metadata is missing: {p}")
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SourceMetadataUnreadable(f"{p.name} is unreadable: {exc}")
    if not isinstance(payload, dict):
        raise SourceMetadataUnreadable(f"{p.name} must hold a JSON object")
    return payload


def normalize(text: str) -> str:
    """Single-line unit text: entity decode, then one-line whitespace."""
    return WHITESPACE_RE.sub(" ", html.unescape(text or "")).strip()


def normalize_subject(raw: str) -> str:
    text = SUBJECT_PREFIX_RE.sub("", raw or "")
    return WHITESPACE_RE.sub(" ", text).strip().lower()


def message_ids(raw: str) -> list[str]:
    if not raw:
        return []
    ids = [value.strip() for value in ANGLE_ID_RE.findall(raw)]
    if ids:
        return ids
    return [token for token in raw.split() if token]


def part_text(part) -> str:
    try:
        payload = part.get_payload(decode=True)
    except Exception:  # noqa: BLE001 - a malformed part yields no text
        payload = None
    if payload is None:
        raw = part.get_payload()
        return raw if isinstance(raw, str) else ""
    charset = part.get_content_charset() or "utf-8"
    try:
        return payload.decode(charset, errors="replace")
    except LookupError:
        return payload.decode("utf-8", errors="replace")


def email_body(msg) -> str:
    if msg.is_multipart():
        plain = html_part = None
        for part in msg.walk():
            if part.is_multipart() or part.get_content_disposition() == "attachment":
                continue
            kind = part.get_content_type()
            if kind == "text/plain" and plain is None:
                plain = part_text(part)
            elif kind == "text/html" and html_part is None:
                html_part = part_text(part)
        if plain is not None:
            return normalize(plain)
        if html_part is not None:
            return normalize(HTML_TAG_RE.sub(" ", html_part))
        return ""
    text = part_text(msg)
    if msg.get_content_type() == "text/html":
        text = HTML_TAG_RE.sub(" ", text)
    return normalize(text)


def parse_email(path: Path) -> dict:
    with path.open("rb") as fh:
        msg = BytesParser(policy=policy.default).parse(fh)
    raw_id = str(msg.get("Message-ID") or "").strip()
    ids = message_ids(raw_id)
    return {
        "text": email_body(msg),
        "message_id": ids[0] if ids else (raw_id or None),
        "in_reply_to": message_ids(str(msg.get("In-Reply-To") or "")),
        "references": message_ids(str(msg.get("References") or "")),
        "subject": str(msg.get("Subject") or ""),
        "date": str(msg.get("Date") or "") or None,
    }


# ---------------------------------------------------------------------------
# Maildir walk
# ---------------------------------------------------------------------------

def collect_email_paths(maildir: Path):
    """One entry per file leaf under <user>/<folder>/{cur,new}.

    Entries are (relative path, user, folder, absolute path). A folder without
    cur/new (the raw CMU tarball shape) is walked recursively: every descendant
    file is an email.
    """
    if not maildir.is_dir():
        raise MaildirNotFound(f"maildir is missing: {maildir}")
    # Enron message files are named like "1."; Win32 strips trailing dots and
    # pathlib then reports every file as non-existent. The \\?\ prefix bypasses
    # that normalization.
    walk_root = maildir
    if os.name == "nt" and not str(maildir).startswith("\\\\?\\"):
        walk_root = Path("\\\\?\\" + os.path.abspath(maildir))
    user_dirs = sorted(p for p in walk_root.iterdir() if p.is_dir())
    if not user_dirs:
        raise MaildirNotFound(f"maildir holds no user directory: {maildir}")
    discovered_users, folders, entries = [], 0, []
    for user_dir in user_dirs:
        has_files = False
        for folder_dir in sorted(p for p in user_dir.iterdir() if p.is_dir()):
            leaves = [folder_dir / name for name in ("cur", "new")
                      if (folder_dir / name).is_dir()]
            if leaves:
                files = []
                for leaf in leaves:
                    files.extend(sorted(p for p in leaf.iterdir() if p.is_file()))
            else:
                # No cur/new: the raw CMU tarball nests mail folders arbitrarily,
                # so every descendant file is an email.
                files = sorted(p for p in folder_dir.rglob("*") if p.is_file())
            if not files:
                continue
            has_files = True
            folders += 1
            for path in files:
                entries.append((path.relative_to(walk_root).as_posix(),
                                user_dir.name, folder_dir.name, path))
        if has_files:
            discovered_users.append(user_dir.name)
    return discovered_users, folders, entries


def select_entries(entries, sample_users, max_emails, rng):
    if sample_users is not None:
        if sample_users <= 0:
            raise NoEmailsSelected("--sample-users must be positive")
        users = sorted({entry[1] for entry in entries})
        chosen = set(rng.sample(users, min(sample_users, len(users))))
        entries = [entry for entry in entries if entry[1] in chosen]
    entries = sorted(entries, key=lambda entry: entry[0])
    if max_emails is not None:
        if max_emails <= 0:
            raise NoEmailsSelected("--max-emails must be positive")
        if len(entries) > max_emails:
            entries = sorted(rng.sample(entries, max_emails),
                             key=lambda entry: entry[0])
    if not entries:
        raise NoEmailsSelected("the selection holds no email file")
    return entries


# ---------------------------------------------------------------------------
# Units and threads
# ---------------------------------------------------------------------------

def build_units(entries) -> tuple[dict, dict, dict]:
    units, records = {}, {}
    skipped_empty = skipped_unreadable = 0
    for index, (rel, user, _folder, path) in enumerate(entries):
        key = f"email-{index:06d}"
        try:
            record = parse_email(path)
        except Exception:  # noqa: BLE001 - a malformed file is counted, not fatal
            skipped_unreadable += 1
            continue
        if not record["text"]:
            skipped_empty += 1
            continue
        records[key] = record
        units[key] = {
            "key": key,
            "type": "email",
            "text": record["text"],
            "userId": user,
            "createdAt": record["date"],
            "parentKey": None,
            "thread": key,
            "theme": user,
            "score": 0,
            "messageId": record["message_id"],
        }
    stats = {
        "skippedEmptyBody": skipped_empty,
        "skippedUnreadable": skipped_unreadable,
        "unitsWithoutMessageId": sum(1 for record in records.values()
                                     if not record["message_id"]),
    }
    return units, records, stats


def build_threads(units: dict, records: dict, subject_fallback: bool) -> dict:
    by_msgid = {}
    for key in sorted(records):
        message_id = records[key]["message_id"]
        if message_id and message_id not in by_msgid:
            by_msgid[message_id] = key

    parent = {}
    for key in sorted(records):
        record = records[key]
        chosen = None
        for candidate in reversed(record["in_reply_to"]):
            if candidate in by_msgid and by_msgid[candidate] != key:
                chosen = by_msgid[candidate]
                break
        if chosen is None:
            for candidate in reversed(record["references"]):
                if candidate in by_msgid and by_msgid[candidate] != key:
                    chosen = by_msgid[candidate]
                    break
        parent[key] = chosen

    def root_of(key: str) -> str:
        seen = set()
        current = key
        while parent.get(current) is not None and current not in seen:
            seen.add(current)
            current = parent[current]
        return current

    grouped = defaultdict(list)
    for key in units:
        grouped[root_of(key)].append(key)

    threads = {}
    for root, keys in grouped.items():
        member_keys = sorted(keys)
        header_verified = (len(member_keys) > 1
                           and any(parent.get(key) in keys for key in member_keys))
        threads[root] = {
            "theme": units[root]["userId"],
            "questionKey": root,
            "unitKeys": member_keys,
            "answerCount": sum(1 for key in member_keys
                               if parent.get(key) is not None),
            "eval": False,
            "heuristic": False,
            "headerVerified": header_verified,
        }
        for key in member_keys:
            units[key]["thread"] = root
            units[key]["parentKey"] = parent.get(key)

    if subject_fallback:
        by_subject = defaultdict(list)
        for root, thread in threads.items():
            if thread["headerVerified"] or len(thread["unitKeys"]) != 1:
                continue
            unit_key = thread["unitKeys"][0]
            subject = normalize_subject(records[unit_key]["subject"])
            if subject:
                by_subject[subject].append(unit_key)
        for _subject, keys in sorted(by_subject.items()):
            if len(keys) < 2:
                continue
            root = min(keys)
            for key in keys:
                threads.pop(units[key]["thread"], None)
            threads[root] = {
                "theme": units[root]["userId"],
                "questionKey": root,
                "unitKeys": sorted(keys),
                "answerCount": 0,
                "eval": False,
                "heuristic": True,
                "headerVerified": False,
            }
            for key in keys:
                units[key]["thread"] = root
                units[key]["parentKey"] = None
    return threads


# ---------------------------------------------------------------------------
# EDRM Enron v2 (ZL) archives
# ---------------------------------------------------------------------------

def custodian_from_zip(path: Path) -> str:
    match = EDRM_ZIP_RE.match(path.name)
    return match.group("custodian") if match else path.stem


def discover_edrm_zips(input_path: Path) -> list[Path]:
    if input_path.is_file() and input_path.suffix.lower() == ".zip":
        return [input_path]
    if not input_path.is_dir():
        raise EdrmInputNotFound(f"EDRM input is missing: {input_path}")
    zips = sorted(p for p in input_path.iterdir()
                  if p.is_file() and p.suffix.lower() == ".zip")
    if not zips:
        raise EdrmInputNotFound(f"EDRM input holds no ZIP archive: {input_path}")
    return zips


def thread_index_bytes(raw: str) -> bytes | None:
    """Base64 Thread-Index -> raw bytes; None when absent or undecodable."""
    value = (raw or "").strip()
    if not value:
        return None
    try:
        return base64.b64decode(value + "=" * (-len(value) % 4))
    except (ValueError, base64.binascii.Error):
        return None


def parse_edrm_email(data: bytes) -> dict:
    # The trap line is a second header/body separator for Python's parser; drop
    # it before parsing or every header below it (Thread-Index included) is lost.
    cleaned = b"\n".join(line for line in data.splitlines()
                         if line.strip().lower() != TRAP_LINE_BYTES)
    msg = BytesParser(policy=policy.default).parsebytes(cleaned)
    raw_id = str(msg.get("Message-ID") or "").strip()
    ids = message_ids(raw_id)
    return {
        "text": email_body(msg),
        "message_id": ids[0] if ids else (raw_id or None),
        "in_reply_to": message_ids(str(msg.get("In-Reply-To") or "")),
        "references": message_ids(str(msg.get("References") or "")),
        "subject": str(msg.get("Subject") or ""),
        "date": str(msg.get("Date") or "") or None,
        "thread_index": thread_index_bytes(str(msg.get("Thread-Index") or "")),
    }


def collect_edrm_entries(input_path: Path):
    """Entries (relative id, custodian, folder, descriptor) from EDRM ZIPs.

    Only the ZL XML load file is parsed; native .eml payloads are read later.
    Attachments are never opened or executed.
    """
    zips = discover_edrm_zips(input_path)
    users, folders, entries = [], set(), []
    skipped_non_load = 0
    for zip_path in zips:
        custodian = custodian_from_zip(zip_path)
        users.append(custodian)
        try:
            with zipfile.ZipFile(zip_path) as archive:
                # ZL load files carry the zl_ prefix; loose artifacts inside
                # native_*/ (e.g. 144-byte attachment markers) are not load
                # files and are skipped, counted, never parsed
                all_xml = sorted(name for name in archive.namelist()
                                 if name.lower().endswith(".xml"))
                xml_names = [name for name in all_xml
                             if name.split("/")[-1].startswith("zl_")]
                skipped_non_load += len(all_xml) - len(xml_names)
                if not xml_names:
                    raise EdrmXmlUnreadable(
                        f"{zip_path.name} holds no ZL XML load file")
                for xml_name in xml_names:
                    try:
                        root = ET.fromstring(archive.read(xml_name))
                    except ET.ParseError as exc:
                        raise EdrmXmlUnreadable(
                            f"{zip_path.name}:{xml_name} is unreadable: {exc}")
                    for doc in root.iter("Document"):
                        if doc.get("DocType") != "Message":
                            continue
                        native = text = None
                        folder = None
                        for file_el in doc.iter("File"):
                            ext = file_el.find("ExternalFile")
                            if ext is None:
                                continue
                            member = ((ext.get("FilePath") or "") + "/"
                                      + (ext.get("FileName") or ""))
                            if file_el.get("FileType") == "Native":
                                native = member
                            elif file_el.get("FileType") == "Text":
                                text = member
                        for location in doc.iter("Location"):
                            uri = location.findtext("LocationURI")
                            if uri:
                                folder = uri
                                break
                        if not native:
                            continue
                        if folder:
                            folders.add(folder)
                        docid = doc.get("DocID") or ""
                        entries.append((
                            f"{custodian}/{docid}", custodian, folder or custodian,
                            {"zip": zip_path, "native": native, "text": text,
                             "docid": docid, "custodian": custodian}))
        except zipfile.BadZipFile as exc:
            raise EdrmArchiveUnreadable(
                f"{zip_path.name} is not a readable ZIP: {exc}")
    return sorted(set(users)), len(folders), entries, skipped_non_load


def thread_index_stats(values: list[bytes], messages: int) -> dict:
    """Conversation stats matching the #84 hunt measurement.

    A conversation owns one 22-byte prefix; its size counts distinct
    Thread-Index values, so a message captured in two custodians is counted
    once. Replies (>22 bytes) resolve a parent when the value minus its final
    5 bytes is present.
    """
    by_prefix = defaultdict(set)
    for raw in values:
        by_prefix[raw[:THREAD_INDEX_CONVERSATION_BYTES]].add(raw)
    sizes = Counter(len(group) for group in by_prefix.values())
    present = set(values)
    replies = [raw for raw in values
               if len(raw) > THREAD_INDEX_CONVERSATION_BYTES]
    parents = sum(1 for raw in replies
                  if raw[:-THREAD_INDEX_REPLY_BYTES] in present)
    return {
        "messagesParsed": messages,
        "threadIndexMessages": len(values),
        "threadIndexCoverage": (len(values) / messages) if messages else 0.0,
        "conversationRoots": len(by_prefix),
        "conversationCountsBySize": {str(size): count
                                     for size, count in sorted(sizes.items())},
        "conversationsWithAtLeastTwo": sum(count for size, count in sizes.items()
                                           if size >= 2),
        "largestConversation": max(sizes) if sizes else 0,
        "repliesLongerThanHeader": len(replies),
        "parentResolvableReplies": parents,
    }


def build_units_edrm(selected) -> tuple[dict, dict, dict]:
    units, records = {}, {}
    seen_message_ids = set()
    thread_index_values = []
    messages = skipped_empty = skipped_unreadable = duplicates = 0
    handles = {}
    try:
        for index, (rel, user, _folder, desc) in enumerate(selected):
            key = f"email-{index:06d}"
            handle = handles.get(desc["zip"])
            if handle is None:
                handle = zipfile.ZipFile(desc["zip"])
                handles[desc["zip"]] = handle
            try:
                record = parse_edrm_email(handle.read(desc["native"]))
            except Exception:  # noqa: BLE001 - a malformed file is counted, not fatal
                skipped_unreadable += 1
                continue
            messages += 1
            if record["thread_index"] is not None:
                thread_index_values.append(record["thread_index"])
            if not record["text"]:
                skipped_empty += 1
                continue
            message_id = record["message_id"]
            # The same message appears in several custodian archives; keep one
            # unit so it cannot be paired as a same/different-user negative
            # against its own duplicate.
            if message_id and message_id in seen_message_ids:
                duplicates += 1
                continue
            if message_id:
                seen_message_ids.add(message_id)
            records[key] = record
            units[key] = {
                "key": key,
                "type": "email",
                "text": record["text"],
                "userId": user,
                "createdAt": record["date"],
                "parentKey": None,
                "thread": key,
                "theme": user,
                "score": 0,
                "messageId": message_id,
            }
    finally:
        for handle in handles.values():
            handle.close()
    stats = {
        "skippedEmptyBody": skipped_empty,
        "skippedUnreadable": skipped_unreadable,
        "duplicatesSkipped": duplicates,
        "unitsWithoutMessageId": sum(1 for record in records.values()
                                     if not record["message_id"]),
        "threadIndexStats": thread_index_stats(thread_index_values, messages),
    }
    return units, records, stats


def build_threads_edrm(units: dict, records: dict) -> dict:
    by_value = {}
    for key in sorted(records):
        raw = records[key]["thread_index"]
        if raw is not None and raw not in by_value:
            by_value[raw] = key

    parent = {}
    groups = defaultdict(list)
    for key in sorted(records):
        raw = records[key]["thread_index"]
        parent[key] = None
        if raw is None:
            groups[("loose", key)].append(key)
            continue
        groups[("thread", raw[:THREAD_INDEX_CONVERSATION_BYTES])].append(key)
        if len(raw) > THREAD_INDEX_CONVERSATION_BYTES:
            parent[key] = by_value.get(raw[:-THREAD_INDEX_REPLY_BYTES])

    threads = {}
    for member_keys in groups.values():
        member_keys.sort()
        # Prefer the conversation root (a bare 22-byte value) as the key.
        roots = [key for key in member_keys
                 if records[key]["thread_index"] is not None
                 and len(records[key]["thread_index"]) == THREAD_INDEX_CONVERSATION_BYTES]
        root = roots[0] if roots else member_keys[0]
        threads[root] = {
            "theme": units[root]["userId"],
            "questionKey": root,
            "unitKeys": member_keys,
            "answerCount": sum(1 for key in member_keys
                               if parent.get(key) is not None),
            "eval": False,
            "heuristic": False,
            "headerVerified": len(member_keys) > 1,
            "threadSource": THREAD_SOURCE["edrm-zl"],
        }
        for key in member_keys:
            units[key]["thread"] = root
            units[key]["parentKey"] = parent.get(key)
    return threads


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------

def select_split(units: dict, threads: dict, eval_fraction: float):
    total = len(units)
    if total == 0:
        raise SplitNoEvalThreads("the corpus holds no unit")
    multi = sorted((key for key in threads
                    if len(threads[key]["unitKeys"]) >= 2),
                   key=lambda key: (len(threads[key]["unitKeys"]), key))
    singles = sorted(key for key in threads
                     if len(threads[key]["unitKeys"]) == 1)
    if len(multi) < 2:
        raise SplitStarvesPositives(
            "fewer than two multi-unit threads cannot give train and eval a "
            "same-thread positive each")
    # Stratified: eval receives eval_fraction of the multi-unit threads
    # (smaller first, so the biggest positive mass stays in train), then
    # singletons fill eval to the unit fraction. All-but-one-to-eval would
    # starve train whenever multi-threads are scarcer than the fraction.
    # Deterministic.
    eval_threads, eval_units = set(), 0
    multi_eval_cap = max(1, round(eval_fraction * len(multi)))
    for key in multi[:multi_eval_cap]:
        eval_threads.add(key)
        eval_units += len(threads[key]["unitKeys"])
    for key in singles:
        if eval_units / total >= eval_fraction:
            break
        eval_threads.add(key)
        eval_units += len(threads[key]["unitKeys"])
    train_threads = set(threads) - eval_threads
    if not eval_threads:
        raise SplitNoEvalThreads("the split assigned no eval thread")
    if not train_threads:
        raise SplitNoTrainThreads("the split assigned no train thread")
    return {
        "evalThreadKeys": sorted(eval_threads),
        "trainThreadKeys": sorted(train_threads),
        "exemptUserIds": [],
        "achievedEvalUnitShare": eval_units / total,
    }, eval_units


def verify_split(units: dict, threads: dict, splits: dict) -> None:
    eval_threads = set(splits["evalThreadKeys"])
    train_threads = set(splits["trainThreadKeys"])
    if eval_threads & train_threads:
        raise ThreadSplitLeak("a thread appears on both split sides")
    if eval_threads | train_threads != set(threads):
        raise ThreadSplitLeak("a thread is missing from both split sides")
    eval_units = {key for key, unit in units.items()
                  if unit["thread"] in eval_threads}
    train_units = {key for key, unit in units.items()
                   if unit["thread"] in train_threads}
    if eval_units & train_units:
        raise ThreadSplitLeak("an eval-thread unit reached the train side")
    if eval_units | train_units != set(units):
        raise ThreadSplitLeak("a unit belongs to no split side")


# ---------------------------------------------------------------------------
# Pair pools: same algorithms as build-weft-se-pairs.py, user as the theme
# ---------------------------------------------------------------------------

def units_on_side(units: dict, side_threads: set) -> dict:
    return {key: unit for key, unit in units.items()
            if unit["thread"] in side_threads}


def sample_same_thread(side_units: dict, cap: int, rng: random.Random):
    by_thread = defaultdict(list)
    for key in sorted(side_units):
        by_thread[side_units[key]["thread"]].append(key)
    size = sum(len(keys) * (len(keys) - 1) // 2 for keys in by_thread.values())
    k = min(cap, size)
    if k == 0:
        return [], size
    pool = [(keys[i], keys[j]) for keys in by_thread.values()
            for i in range(len(keys)) for j in range(i + 1, len(keys))]
    return (pool if k == size else rng.sample(pool, k)), size


def sample_same_user(side_units: dict, cap: int, rng: random.Random):
    by_user = defaultdict(lambda: defaultdict(list))
    for key in sorted(side_units):
        unit = side_units[key]
        by_user[unit["userId"]][unit["thread"]].append(key)

    # Per-user thread tables kept O(threads): no eager O(threads^2) pair list.
    # prefix[k] = units in threads[:k]; row_mass[i] = cross-thread pair mass
    # through row i (thread i paired with every later thread).
    users, user_mass, tables, size = [], [], [], 0
    for user in sorted(by_user):
        thread_map = by_user[user]
        threads = sorted(thread_map)
        weights = [len(thread_map[thread]) for thread in threads]
        prefix, row_mass, running = [0], [], 0
        for weight in weights:
            prefix.append(prefix[-1] + weight)
        thread_units = prefix[-1]
        for i, weight in enumerate(weights):
            running += weight * (thread_units - prefix[i + 1])
            row_mass.append(running)
        users.append(user)
        user_mass.append(running)
        tables.append((threads, weights, prefix, row_mass))
        size += running

    k = min(cap, size)
    if k == 0:
        return [], size
    if k == size:
        pairs = []
        for user in users:
            thread_map = by_user[user]
            threads = sorted(thread_map)
            for i in range(len(threads)):
                for j in range(i + 1, len(threads)):
                    for anchor in thread_map[threads[i]]:
                        for candidate in thread_map[threads[j]]:
                            pairs.append((anchor, candidate))
        return pairs, size

    cumulative_users, running = [], 0
    for mass in user_mass:
        running += mass
        cumulative_users.append(running)

    seen, pairs, draws = set(), [], 0
    limit = max(1000 * k, 100000)
    while len(pairs) < k and draws < limit:
        draws += 1
        mass = rng.randrange(size)
        index = bisect.bisect_right(cumulative_users, mass)
        local = mass - (cumulative_users[index - 1] if index else 0)
        threads, weights, prefix, row_mass = tables[index]
        row = bisect.bisect_right(row_mass, local)
        within = local - (row_mass[row - 1] if row else 0)
        target = prefix[row + 1] + within // weights[row]
        column = bisect.bisect_right(prefix, target) - 1
        keys_a = by_user[users[index]][threads[row]]
        keys_b = by_user[users[index]][threads[column]]
        pair = (keys_a[rng.randrange(len(keys_a))],
                keys_b[rng.randrange(len(keys_b))])
        if pair in seen:
            continue
        seen.add(pair)
        pairs.append(pair)
    if len(pairs) < k:
        # shortcut: near-exhaustive caps defeat rejection sampling; sorted scan only then
        for user in users:
            thread_map = by_user[user]
            threads = sorted(thread_map)
            for i in range(len(threads)):
                for j in range(i + 1, len(threads)):
                    for anchor in thread_map[threads[i]]:
                        for candidate in thread_map[threads[j]]:
                            if (anchor, candidate) in seen:
                                continue
                            seen.add((anchor, candidate))
                            pairs.append((anchor, candidate))
                            if len(pairs) == k:
                                return pairs, size
    return pairs, size


def sample_different_user(side_units: dict, cap: int, rng: random.Random):
    keys = sorted(side_units)
    n = len(keys)
    if n < 2:
        return [], 0
    users = [side_units[key]["userId"] for key in keys]
    counts = Counter(users)
    size = n * (n - 1) // 2 - sum(c * (c - 1) // 2 for c in counts.values())
    k = min(cap, size)
    if k == 0:
        return [], 0
    if k == size:
        return [(keys[i], keys[j]) for i in range(n)
                for j in range(i + 1, n) if users[i] != users[j]], size

    seen, pairs, draws = set(), [], 0
    limit = max(1000 * k, 100000)
    while len(pairs) < k and draws < limit:
        draws += 1
        i, j = rng.sample(range(n), 2)
        if i > j:
            i, j = j, i
        if users[i] == users[j] or (i, j) in seen:
            continue
        seen.add((i, j))
        pairs.append((keys[i], keys[j]))
    if len(pairs) < k:
        # shortcut: user skew defeats rejection sampling; sorted scan only then
        for i in range(n):
            for j in range(i + 1, n):
                if users[i] != users[j] and (i, j) not in seen:
                    seen.add((i, j))
                    pairs.append((keys[i], keys[j]))
                    if len(pairs) == k:
                        break
            if len(pairs) == k:
                break
    return pairs, size


def build_side(side_units: dict, cap: int, rng: random.Random):
    pools, sizes = {}, {}
    for pair_type, sampler in (
            ("enron-same-thread-positive", sample_same_thread),
            ("enron-same-user-different-thread-negative", sample_same_user),
            ("enron-different-user-negative", sample_different_user)):
        pools[pair_type], sizes[pair_type] = sampler(side_units, cap, rng)
    return pools, sizes


def make_row(side: str, pair_type: str, label: str, ordinal: int,
             anchor: str, candidate: str, units: dict) -> dict:
    return {
        "id": f"{side}-{pair_type}-{ordinal}",
        "textA": units[anchor]["text"],
        "textB": units[candidate]["text"],
        "label": label,
        "provenance": {"themes": [units[anchor]["theme"], units[candidate]["theme"]]},
        "pairType": pair_type,
    }


def rows_for_side(side: str, pools: dict, units: dict) -> list[dict]:
    rows = []
    for pair_type, label in TYPE_ORDER:
        for ordinal, (anchor, candidate) in enumerate(pools[pair_type]):
            rows.append(make_row(side, pair_type, label, ordinal, anchor, candidate, units))
    return rows


def verify_pairs(side: str, pools: dict, units: dict, side_threads: set) -> None:
    for pair_type, pair_list in pools.items():
        for anchor, candidate in pair_list:
            unit_a, unit_b = units.get(anchor), units.get(candidate)
            if unit_a is None or unit_b is None:
                raise TypeInvariantBroken(f"{side} {pair_type} references an unknown unit")
            if unit_a["thread"] not in side_threads or unit_b["thread"] not in side_threads:
                raise ThreadSplitLeak(
                    f"{side} {pair_type} pairs a unit from another split side")
            if pair_type == "enron-same-thread-positive":
                if unit_a["thread"] != unit_b["thread"]:
                    raise TypeInvariantBroken(f"{side} positive pair spans two threads")
            elif pair_type == "enron-same-user-different-thread-negative":
                if (unit_a["userId"] != unit_b["userId"]
                        or unit_a["thread"] == unit_b["thread"]):
                    raise TypeInvariantBroken(
                        f"{side} same-user negative breaks user/thread rules")
            elif unit_a["userId"] == unit_b["userId"]:
                raise TypeInvariantBroken(f"{side} different-user negative shares a user")


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def run(args) -> int:
    source = load_source_metadata(args.source_metadata)
    maildir = Path(args.maildir)
    if args.format == "edrm-zl":
        discovered_users, folders, entries, skipped_non_load = \
            collect_edrm_entries(maildir)
        selected = select_entries(entries, args.sample_users, args.max_emails,
                                  random.Random(args.seed))
        units, records, stats = build_units_edrm(selected)
        threads = build_threads_edrm(units, records)
        edrm_stats = {**stats["threadIndexStats"],
                      "duplicatesSkipped": stats["duplicatesSkipped"],
                      "skippedNonLoadXmlFiles": skipped_non_load}
    else:
        discovered_users, folders, entries = collect_email_paths(maildir)
        selected = select_entries(entries, args.sample_users, args.max_emails,
                                  random.Random(args.seed))
        units, records, stats = build_units(selected)
        threads = build_threads(units, records, args.subject_fallback)
        edrm_stats = None
    if not units:
        raise NoEmailsSelected("no selected email carries a body")

    splits, eval_units = select_split(units, threads, args.eval_fraction)
    verify_split(units, threads, splits)
    eval_threads = set(splits["evalThreadKeys"])
    train_threads = set(splits["trainThreadKeys"])
    for key, thread in threads.items():
        thread["eval"] = key in eval_threads

    rng_pairs = random.Random(args.seed)
    train_units = units_on_side(units, train_threads)
    eval_units_map = units_on_side(units, eval_threads)
    train_pools, train_sizes = build_side(train_units, args.pairs_per_type, rng_pairs)
    eval_pools, eval_sizes = build_side(
        eval_units_map, args.eval_pairs_per_type, rng_pairs)

    caps = {"train": args.pairs_per_type, "eval": args.eval_pairs_per_type}
    # A single-custodian EDRM archive holds one mailbox owner, so its
    # different-user pool is structurally empty; emit zero rows for it rather
    # than fail. maildir keeps the empty-pool gate.
    allow_empty_pool = args.format == "edrm-zl"
    for side, pools in (("train", train_pools), ("eval", eval_pools)):
        for pair_type, _label in TYPE_ORDER:
            if not pools[pair_type] and not allow_empty_pool:
                raise EmptyPool(f"{side} {pair_type} pool is empty")
    verify_pairs("train", train_pools, units, train_threads)
    verify_pairs("eval", eval_pools, units, eval_threads)

    out_dir = Path(args.out)
    train_rows = rows_for_side("train", train_pools, units)
    eval_rows = rows_for_side("eval", eval_pools, units)
    write_json(out_dir / "units.json", units)
    write_json(out_dir / "threads.json", threads)
    write_json(out_dir / "splits.json", splits)
    write_jsonl(out_dir / "train.jsonl", train_rows)
    write_jsonl(out_dir / "eval.jsonl", eval_rows)

    header_threads = sum(1 for thread in threads.values()
                         if thread["headerVerified"])
    heuristic_threads = sum(1 for thread in threads.values()
                            if thread["heuristic"])
    selected_users = sorted({unit["userId"] for unit in units.values()})
    receipt = {
        "kind": "weft-enron-threads-v1",
        "seed": args.seed,
        "threadSource": THREAD_SOURCE[args.format],
        "args": {
            "maildir": args.maildir,
            "format": args.format,
            "out": args.out,
            "seed": args.seed,
            "sampleUsers": args.sample_users,
            "maxEmails": args.max_emails,
            "sourceMetadata": args.source_metadata,
            "subjectFallback": bool(args.subject_fallback),
            "evalFraction": args.eval_fraction,
            "pairsPerType": args.pairs_per_type,
            "evalPairsPerType": args.eval_pairs_per_type,
        },
        "sourceMetadata": {
            "path": str(args.source_metadata),
            "sha256": sha256_file(Path(args.source_metadata)),
        },
        "source": source,
        **({} if edrm_stats is None else {"license": CC_BY_3_LICENSE}),
        "normalization": NORMALIZATION,
        "pairTypeMapping": PAIR_TYPE_MAPPING,
        "counts": {
            "usersDiscovered": len(discovered_users),
            "usersSelected": len(selected_users),
            "folders": folders,
            "emailsDiscovered": len(entries),
            "emailsSelected": len(selected),
            **({} if edrm_stats is None else edrm_stats),
            "units": len(units),
            "unitsWithoutMessageId": stats["unitsWithoutMessageId"],
            "skippedEmptyBody": stats["skippedEmptyBody"],
            "skippedUnreadable": stats["skippedUnreadable"],
            "threads": len(threads),
            "headerVerifiedThreads": header_threads,
            "heuristicThreads": heuristic_threads,
            "singletonThreads": len(threads) - header_threads - heuristic_threads,
            "evalThreads": len(eval_threads),
            "trainThreads": len(train_threads),
            "evalUnits": eval_units,
            "trainUnits": len(units) - eval_units,
            "pairs": {
                "train": {pair_type: len(train_pools[pair_type])
                          for pair_type, _label in TYPE_ORDER},
                "eval": {pair_type: len(eval_pools[pair_type])
                         for pair_type, _label in TYPE_ORDER},
            },
        },
        "poolSizes": {"train": train_sizes, "eval": eval_sizes},
        "shortfalls": {
            side: {pair_type: max(0, caps[side] - len(pools[pair_type]))
                   for pair_type, _label in TYPE_ORDER}
            for side, pools in (("train", train_pools), ("eval", eval_pools))
        },
        "files": {name: {"sha256": sha256_file(out_dir / name),
                         "bytes": (out_dir / name).stat().st_size}
                  for name in OUTPUT_FILES},
        "gates": {
            "threadDisjoint": True,
            "evalUnitsExcluded": True,
            "typeInvariantsHold": True,
            "headerThreadingOnly": not args.subject_fallback,
            **({} if edrm_stats is None else {"threadIndexThreading": True}),
        },
        "mechanicallyVerified": [
            "threads come from Message-ID, In-Reply-To and References only; "
            "In-Reply-To wins, then the last resolving References id",
            "an email without a Message-ID is still a unit and lands in its own "
            "singleton thread, mirroring the Stack Exchange corpus",
            "--subject-fallback groups only lone non-header-linked emails and marks "
            "those threads heuristic; header-verified and heuristic counts stay separate",
            "the mailbox owner is the theme analog, so the three pair types are "
            "same-thread positive, same-user different-thread negative and "
            "different-user negative",
            "train and eval thread sets are disjoint and every unit sits on exactly "
            "one side; the split is stratified: eval takes eval_fraction of the "
            "multi-unit threads (smaller first), then singletons, so both sides "
            "keep a positive pool and train keeps the bulk of the positive mass",
            "pair rows carry the same keys as build-weft-se-pairs.py",
            "the receipt carries counts, hashes and gates only, never unit text",
        ] + ([] if edrm_stats is None else [
            "EDRM threads come from the Outlook Thread-Index header: the first "
            "22 bytes identify the conversation and a reply appends 5 bytes",
            "the colonless 'Microsoft Mail Internet Headers Version 2.0' line is "
            "removed before header parsing, so Thread-Index survives",
            "bodies come from the native .eml; the ZL XML load file only supplies "
            "the DocType=\"Message\" document list and native paths",
            "duplicate Message-IDs across custodian archives are compiled once",
        ]),
    }
    write_json(out_dir / "receipt.json", receipt)
    print(json.dumps({"kind": receipt["kind"], "units": len(units),
                      "threads": len(threads),
                      "trainPairs": len(train_rows), "evalPairs": len(eval_rows),
                      "out": str(out_dir)}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--maildir", required=True)
    parser.add_argument("--format", choices=("maildir", "edrm-zl"),
                        default="maildir")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--sample-users", type=int, default=None)
    parser.add_argument("--max-emails", type=int, default=None)
    parser.add_argument("--source-metadata", default="data/enron/source.json")
    parser.add_argument("--subject-fallback", action="store_true")
    parser.add_argument("--eval-fraction", type=float, default=0.1)
    parser.add_argument("--pairs-per-type", type=int, default=50000)
    parser.add_argument("--eval-pairs-per-type", type=int, default=2000)
    args = parser.parse_args()
    try:
        return run(args)
    except WeftEnronThreadsError as exc:
        print(json.dumps({"error": exc.code, "detail": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
