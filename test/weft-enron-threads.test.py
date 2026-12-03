"""Contract tests for scripts/build-weft-enron-threads.py (issue #84).

Runs the compiler against the committed synthetic maildir fixture, then checks
the corpus contract end to end: receipt hashes, thread split disjointness,
pair-row keys, header-only threading versus the heuristic fallback, byte
determinism, and the typed fail-closed paths (a corrupted split must exit 2
with WEFT_ENRON_THREAD_SPLIT_LEAK and write no receipt).
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import importlib.util
import io
import json
import random
import subprocess
import sys
import tempfile
import tracemalloc
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build-weft-enron-threads.py"
FIXTURE = ROOT / "fixtures" / "enron-threads"
MAILDIR = FIXTURE / "maildir"
SOURCE = FIXTURE / "source.json"
PYTHON = sys.executable
PAIR_KEYS = {"id", "textA", "textB", "label", "provenance", "pairType"}
PAIR_TYPES = {
    "enron-same-thread-positive",
    "enron-same-user-different-thread-negative",
    "enron-different-user-negative",
}
BASE_ARGS = ["--eval-fraction", "0.5", "--pairs-per-type", "1000",
             "--eval-pairs-per-type", "1000"]


def run_cli(out: Path, extra=(), source: Path = SOURCE, maildir: Path = MAILDIR):
    return subprocess.run(
        [PYTHON, str(SCRIPT), "--maildir", str(maildir), "--out", str(out),
         "--source-metadata", str(source), *extra],
        capture_output=True, text=True)


def load_module():
    spec = importlib.util.spec_from_file_location("weft_enron_threads", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def last_json(text: str) -> dict:
    return json.loads(text.strip().splitlines()[-1])


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def run_cli_edrm(out: Path, input_path: Path, extra=()):
    return subprocess.run(
        [PYTHON, str(SCRIPT), "--format", "edrm-zl", "--maildir",
         str(input_path), "--out", str(out), "--source-metadata", str(SOURCE),
         *extra],
        capture_output=True, text=True)


def thread_index(prefix_byte: int, reply: bool = False) -> str:
    """Synthetic 22-byte conversation id, plus 5 bytes for a reply."""
    raw = bytes([prefix_byte]) + bytes(range(1, 22))
    if reply:
        raw += bytes([0, 0, 0, 0, 1])
    return base64.b64encode(raw).decode()


def write_edrm_zip(path: Path, custodian: str, docs: list[dict]) -> None:
    """Synthetic EDRM ZL archive: invented text, no real email."""
    xml = ['<?xml version="1.0" encoding="UTF-8" ?>',
           f'<Root CaseId="{custodian}">', '<Batch name="Batch 1">',
           '<Documents>']
    with zipfile.ZipFile(path, "w") as archive:
        for index, doc in enumerate(docs):
            docid = f"{index}.000"
            headers = [f"Date: Mon, 1 Jan 2001 00:00:{index:02d} +0000",
                       f"Message-ID: <{docid}@example.test>",
                       f"Subject: {doc['subject']}",
                       "From: sender@example.test"]
            if doc.get("trap"):
                headers.append("Microsoft Mail Internet Headers Version 2.0")
            if doc.get("thread_index"):
                headers.append(f"Thread-Index: {doc['thread_index']}")
            archive.writestr(f"native_000/{docid}.eml",
                             "\n".join(headers) + "\n\n" + doc["body"] + "\n")
            archive.writestr(f"text_000/{docid}.txt", doc["body"])
            xml += [
                f'<Document DocID="{docid}" DocType="Message" '
                'MimeType="message/rfc822">',
                '<Tags>',
                f'<Tag TagName="#Subject" TagValue="{doc["subject"]}"/>',
                '</Tags>', '<Files>',
                f'<File FileType="Native"><ExternalFile FilePath="native_000" '
                f'FileName="{docid}.eml"/></File>',
                f'<File FileType="Text"><ExternalFile FilePath="text_000" '
                f'FileName="{docid}.txt"/></File>',
                '</Files>', '<Locations><Location>',
                f'<Custodian>{custodian}</Custodian>',
                f'<LocationURI>{custodian}\\inbox</LocationURI>',
                '</Location></Locations>', '</Document>']
        xml += ['</Documents>', '</Batch>', '</Root>']
        archive.writestr(f"zl_{custodian}_919_GBVA_000.xml", "\n".join(xml))


class EdrmThreadsContractTest(unittest.TestCase):
    def make_archive(self, tmp: Path, docs: list[dict]) -> Path:
        corpus = tmp / "edrm"
        corpus.mkdir()
        write_edrm_zip(corpus / "edrm-enron-v2_alpha_xml.zip", "alpha", docs)
        return corpus

    def success_docs(self) -> list[dict]:
        return [
            {"subject": "Alpha root", "thread_index": thread_index(0xA1),
             "body": "alpha root body"},
            {"subject": "RE: Alpha root",
             "thread_index": thread_index(0xA1, reply=True),
             "body": "alpha reply body", "trap": True},
            {"subject": "Beta root", "thread_index": thread_index(0xB2),
             "body": "beta root body"},
            {"subject": "RE: Beta root",
             "thread_index": thread_index(0xB2, reply=True),
             "body": "beta reply body"},
            {"subject": "Standalone", "body": "standalone body"},
        ]

    def test_edrm_non_load_xml_artifact_is_skipped_and_counted(self):
        # loose .xml artifacts in native_*/ (e.g. 144-byte attachment
        # markers, seen in taylor-m) are not load files: skipped, counted,
        # never parsed
        with tempfile.TemporaryDirectory() as tmp:
            corpus = self.make_archive(Path(tmp), self.success_docs())
            with zipfile.ZipFile(
                    corpus / "edrm-enron-v2_alpha_xml.zip", "a") as archive:
                archive.writestr(
                    "native_001/3.226355.MARKER.2.xml",
                    "Attachment f:\\attachcus\\alpha")
            out = Path(tmp) / "out"
            result = run_cli_edrm(out, corpus, ["--eval-fraction", "0.5"])
            self.assertEqual(result.returncode, 0, result.stderr)
            receipt = json.loads((out / "receipt.json").read_text())
            self.assertEqual(receipt["counts"]["skippedNonLoadXmlFiles"], 1)
            self.assertEqual(receipt["counts"]["messagesParsed"], 5)

    def test_edrm_thread_index_receipt_and_license(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = self.make_archive(Path(tmp), self.success_docs())
            out = Path(tmp) / "out"
            result = run_cli_edrm(
                out, corpus, ["--eval-fraction", "0.5",
                              "--pairs-per-type", "1000",
                              "--eval-pairs-per-type", "1000"])
            self.assertEqual(result.returncode, 0, result.stderr)
            receipt = json.loads((out / "receipt.json").read_text())
            counts = receipt["counts"]

            # The trap line sits before Thread-Index on the reply; Thread-Index
            # must still be read, so 4 of 5 messages carry it.
            self.assertEqual(counts["messagesParsed"], 5)
            self.assertEqual(counts["threadIndexMessages"], 4)
            self.assertAlmostEqual(counts["threadIndexCoverage"], 0.8)
            self.assertEqual(counts["conversationRoots"], 2)
            self.assertEqual(counts["conversationsWithAtLeastTwo"], 2)
            self.assertEqual(counts["largestConversation"], 2)
            self.assertEqual(counts["parentResolvableReplies"], 2)
            self.assertEqual(counts["units"], 5)
            self.assertEqual(counts["threads"], 3)

            self.assertEqual(receipt["threadSource"], "exchange-thread-index")
            self.assertEqual(
                receipt["license"]["attributionParty"],
                "ZL Technologies, Inc. (http://www.zlti.com).")
            self.assertIn("Creative Commons Attribution 3.0 United States",
                          receipt["license"]["attributionNotice"])
            self.assertIn("ZL Technologies, Inc.", receipt["license"]["attributionNotice"])
            self.assertTrue(receipt["gates"]["threadIndexThreading"])

            # Threads come from the shared 22-byte prefix; each reply chain is
            # header-verified. Trap-line reply joins its root.
            threads = json.loads((out / "threads.json").read_text())
            self.assertTrue(threads)
            for thread in threads.values():
                self.assertEqual(thread["threadSource"], "exchange-thread-index")
            units = json.loads((out / "units.json").read_text())
            by_text = {unit["text"]: unit for unit in units.values()}
            self.assertEqual(by_text["alpha root body"]["thread"],
                             by_text["alpha reply body"]["thread"])
            self.assertEqual(by_text["beta root body"]["thread"],
                             by_text["beta reply body"]["thread"])
            self.assertNotEqual(by_text["alpha root body"]["thread"],
                                by_text["beta root body"]["thread"])
            self.assertNotEqual(by_text["standalone body"]["thread"],
                                by_text["alpha root body"]["thread"])
            self.assertEqual(
                sum(1 for t in threads.values() if t["headerVerified"]), 2)

            # Unit text never reaches the receipt.
            raw_receipt = (out / "receipt.json").read_text()
            self.assertNotIn("alpha root body", raw_receipt)

            for side in ("train", "eval"):
                rows = read_jsonl(out / f"{side}.jsonl")
                self.assertTrue(rows)
                for row in rows:
                    self.assertEqual(set(row), PAIR_KEYS)
                    self.assertIn(row["pairType"], PAIR_TYPES)

    def test_edrm_two_seeded_runs_are_byte_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = self.make_archive(Path(tmp), self.success_docs())
            args = ["--eval-fraction", "0.5", "--pairs-per-type", "1000",
                    "--eval-pairs-per-type", "1000"]
            out_a = Path(tmp) / "a"
            out_b = Path(tmp) / "b"
            self.assertEqual(run_cli_edrm(out_a, corpus, args).returncode, 0)
            self.assertEqual(run_cli_edrm(out_b, corpus, args).returncode, 0)
            for name in ("units.json", "threads.json", "splits.json",
                         "train.jsonl", "eval.jsonl"):
                self.assertEqual((out_a / name).read_bytes(),
                                 (out_b / name).read_bytes(), name)

    def test_edrm_all_singleton_split_fails_closed(self):
        docs = [
            {"subject": "One", "thread_index": thread_index(0x10),
             "body": "one body"},
            {"subject": "Two", "thread_index": thread_index(0x20),
             "body": "two body"},
            {"subject": "Three", "thread_index": thread_index(0x30),
             "body": "three body"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            corpus = self.make_archive(Path(tmp), docs)
            out = Path(tmp) / "out"
            result = run_cli_edrm(out, corpus)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(last_json(result.stderr)["error"],
                             "WEFT_ENRON_THREADS_SPLIT_STARVES_POSITIVES")
            self.assertFalse((out / "receipt.json").exists())

    def test_edrm_missing_input_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            result = run_cli_edrm(out, Path(tmp) / "no-edrm")
            self.assertEqual(result.returncode, 2)
            self.assertEqual(last_json(result.stderr)["error"],
                             "WEFT_ENRON_THREADS_EDRM_INPUT_NOT_FOUND")
            self.assertFalse((out / "receipt.json").exists())


class EnronThreadsContractTest(unittest.TestCase):
    def test_success_receipt_hashes_and_pair_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            result = run_cli(out, [*BASE_ARGS, "--subject-fallback"])
            self.assertEqual(result.returncode, 0, result.stderr)
            receipt = json.loads((out / "receipt.json").read_text())

            self.assertEqual(receipt["kind"], "weft-enron-threads-v1")
            self.assertEqual(receipt["seed"], 20261201)
            self.assertTrue(receipt["args"]["subjectFallback"])
            counts = receipt["counts"]
            self.assertEqual(counts["units"], 11)
            self.assertEqual(counts["threads"], 6)
            self.assertEqual(counts["headerVerifiedThreads"], 3)
            self.assertEqual(counts["heuristicThreads"], 1)
            self.assertEqual(counts["singletonThreads"], 2)
            self.assertEqual(counts["unitsWithoutMessageId"], 1)

            # Every emitted corpus file is hashed and the hash matches.
            for name, meta in receipt["files"].items():
                data = (out / name).read_bytes()
                self.assertEqual(meta["sha256"], hashlib.sha256(data).hexdigest(), name)
                self.assertEqual(meta["bytes"], len(data), name)

            # Unit text never reaches the receipt.
            raw_receipt = (out / "receipt.json").read_text()
            self.assertNotIn("SECRET-BODY-MARKER", raw_receipt)
            self.assertEqual(receipt["source"]["dataset"], "Enron Email Dataset")
            self.assertEqual(
                receipt["sourceMetadata"]["sha256"],
                hashlib.sha256(SOURCE.read_bytes()).hexdigest())

            splits = json.loads((out / "splits.json").read_text())
            self.assertFalse(set(splits["evalThreadKeys"])
                             & set(splits["trainThreadKeys"]))
            self.assertTrue(set(splits["evalThreadKeys"]))
            self.assertTrue(set(splits["trainThreadKeys"]))

            units = json.loads((out / "units.json").read_text())
            by_text = {unit["text"]: unit for unit in units.values()}
            thread_side = {}
            for key in splits["evalThreadKeys"]:
                thread_side[key] = "eval"
            for key in splits["trainThreadKeys"]:
                thread_side[key] = "train"

            for side in ("train", "eval"):
                rows = read_jsonl(out / f"{side}.jsonl")
                self.assertTrue(rows)
                for row in rows:
                    self.assertEqual(set(row), PAIR_KEYS)
                    self.assertIn(row["pairType"], PAIR_TYPES)
                    self.assertEqual(len(row["provenance"]["themes"]), 2)
                    unit_a = by_text[row["textA"]]
                    unit_b = by_text[row["textB"]]
                    # No row crosses the split side.
                    self.assertEqual(thread_side[unit_a["thread"]], side)
                    self.assertEqual(thread_side[unit_b["thread"]], side)
                    if row["pairType"] == "enron-same-thread-positive":
                        self.assertEqual(row["label"], "positive")
                        self.assertEqual(unit_a["thread"], unit_b["thread"])
                    elif row["pairType"] == "enron-same-user-different-thread-negative":
                        self.assertEqual(row["label"], "negative")
                        self.assertEqual(unit_a["userId"], unit_b["userId"])
                        self.assertNotEqual(unit_a["thread"], unit_b["thread"])
                    else:
                        self.assertEqual(row["label"], "negative")
                        self.assertNotEqual(unit_a["userId"], unit_b["userId"])

    def test_header_only_threading_has_no_heuristic_threads(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            result = run_cli(out, BASE_ARGS)
            self.assertEqual(result.returncode, 0, result.stderr)
            receipt = json.loads((out / "receipt.json").read_text())
            self.assertEqual(receipt["counts"]["heuristicThreads"], 0)
            self.assertEqual(receipt["counts"]["headerVerifiedThreads"], 3)
            self.assertEqual(receipt["counts"]["singletonThreads"], 4)
            self.assertEqual(receipt["counts"]["threads"], 7)
            self.assertTrue(receipt["gates"]["headerThreadingOnly"])

    def test_two_seeded_runs_are_byte_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            args = [*BASE_ARGS, "--subject-fallback"]
            self.assertEqual(run_cli(out, args).returncode, 0)
            names = ["units.json", "threads.json", "splits.json",
                     "train.jsonl", "eval.jsonl", "receipt.json"]
            baseline = {name: (out / name).read_bytes() for name in names}
            self.assertEqual(run_cli(out, args).returncode, 0)
            for name in names:
                self.assertEqual((out / name).read_bytes(), baseline[name], name)

    def test_corrupted_split_fails_closed_with_exit_2(self):
        module = load_module()
        original_select = module.select_split
        original_argv = sys.argv
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"

            def leaking_split(units, threads, eval_fraction):
                keys = sorted(threads)
                return {
                    "evalThreadKeys": keys,
                    "trainThreadKeys": keys,
                    "exemptUserIds": [],
                    "achievedEvalUnitShare": 1.0,
                }, len(units)

            module.select_split = leaking_split
            sys.argv = [str(SCRIPT), "--maildir", str(MAILDIR), "--out", str(out),
                        "--source-metadata", str(SOURCE), *BASE_ARGS]
            stderr = io.StringIO()
            try:
                with contextlib.redirect_stderr(stderr):
                    code = module.main()
            finally:
                module.select_split = original_select
                sys.argv = original_argv

            self.assertEqual(code, 2)
            self.assertEqual(last_json(stderr.getvalue())["error"],
                             "WEFT_ENRON_THREAD_SPLIT_LEAK")
            self.assertFalse((out / "receipt.json").exists())
            self.assertFalse((out / "units.json").exists())

    def test_sample_users_and_max_emails_bound_the_selection(self):
        module = load_module()
        entries = [(f"u{user}/inbox/cur/{i}.eml", f"u{user}", "inbox",
                    Path(f"u{user}/inbox/cur/{i}.eml"))
                   for user in range(3) for i in range(4)]
        selected = module.select_entries(entries, 2, 5, random.Random(20261201))
        self.assertLessEqual(len({entry[1] for entry in selected}), 2)
        self.assertEqual(len(selected), 5)
        self.assertEqual(selected, sorted(selected, key=lambda entry: entry[0]))

    def test_missing_source_metadata_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            result = run_cli(out, BASE_ARGS,
                             source=Path(tmp) / "does-not-exist.json")
            self.assertEqual(result.returncode, 2)
            self.assertEqual(
                last_json(result.stderr)["error"],
                "WEFT_ENRON_THREADS_SOURCE_METADATA_NOT_FOUND")
            self.assertFalse((out / "receipt.json").exists())

    def test_missing_maildir_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            result = run_cli(out, BASE_ARGS, maildir=Path(tmp) / "no-maildir")
            self.assertEqual(result.returncode, 2)
            self.assertEqual(last_json(result.stderr)["error"],
                             "WEFT_ENRON_THREADS_MAILDIR_NOT_FOUND")
            self.assertFalse((out / "receipt.json").exists())

    def test_stratified_split_keeps_positives_on_both_sides(self):
        # The fixture has four singleton threads and three multi-unit threads.
        # At 0.3 the old smallest-thread-first split starved eval; the
        # stratified split must put a multi-unit thread on each side.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            result = run_cli(out, ["--eval-fraction", "0.3",
                                   "--pairs-per-type", "1000",
                                   "--eval-pairs-per-type", "1000"])
            self.assertEqual(result.returncode, 0, result.stderr)
            threads = json.loads((out / "threads.json").read_text())
            splits = json.loads((out / "splits.json").read_text())
            for side in ("evalThreadKeys", "trainThreadKeys"):
                self.assertTrue(
                    any(len(threads[key]["unitKeys"]) >= 2
                        for key in splits[side]), side)

    def test_split_guarantees_two_multi_unit_threads_minimum(self):
        module = load_module()
        units, threads = {}, {}
        for t in range(2):
            thread = f"mt{t}"
            keys = []
            for u in range(2):
                key = f"{thread}-u{u}"
                units[key] = {"thread": thread}
                keys.append(key)
            threads[thread] = {"unitKeys": keys}
        for s in range(20):
            key = f"s{s}"
            units[key] = {"thread": key}
            threads[key] = {"unitKeys": [key]}
        splits, _ = module.select_split(units, threads, 0.1)
        module.verify_split(units, threads, splits)
        for side in ("evalThreadKeys", "trainThreadKeys"):
            self.assertTrue(any(len(threads[key]["unitKeys"]) >= 2
                                for key in splits[side]), side)

    def test_split_fails_closed_when_positives_cannot_be_split(self):
        module = load_module()
        units, threads = {}, {}
        for s in range(4):
            key = f"s{s}"
            units[key] = {"thread": key}
            threads[key] = {"unitKeys": [key]}
        with self.assertRaises(module.SplitStarvesPositives) as caught:
            module.select_split(units, threads, 0.1)
        self.assertEqual(caught.exception.code,
                         "WEFT_ENRON_THREADS_SPLIT_STARVES_POSITIVES")

    def test_split_keeps_bulk_of_multi_threads_in_train(self):
        # multi-unit threads scarcer than the eval fraction (the #84 full
        # corpus: 5,628 multi vs a 45k-thread eval quota): all-but-one
        # went to eval and train held one thread's pairs. The split must
        # give eval only eval_fraction of the multi-unit threads.
        module = load_module()
        units, threads = {}, {}
        for t in range(10):
            thread = f"mt{t}"
            keys = []
            for u in range(2):
                key = f"{thread}-u{u}"
                units[key] = {"thread": thread}
                keys.append(key)
            threads[thread] = {"unitKeys": keys}
        for s in range(1000):
            key = f"s{s}"
            units[key] = {"thread": key}
            threads[key] = {"unitKeys": [key]}
        splits, _ = module.select_split(units, threads, 0.1)
        module.verify_split(units, threads, splits)
        eval_multi = sum(len(threads[key]["unitKeys"]) >= 2
                         for key in splits["evalThreadKeys"])
        train_multi = sum(len(threads[key]["unitKeys"]) >= 2
                          for key in splits["trainThreadKeys"])
        self.assertEqual(eval_multi, 1)
        self.assertEqual(train_multi, 9)

    def test_same_user_sampler_stays_bounded(self):
        module = load_module()
        side_units = {}
        for t in range(3000):
            key = f"t{t:05d}"
            side_units[key] = {"userId": "u0", "thread": key}
        # ~4.5M cross-thread pairs; eager materialization would need hundreds
        # of megabytes. The sampler must build nothing beyond the cap.
        tracemalloc.start()
        try:
            pairs, size = module.sample_same_user(
                side_units, 40, random.Random(20261201))
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(len(pairs), 40)
        self.assertGreater(size, 4_000_000)
        self.assertLess(peak, 8 * 1024 * 1024)

    def test_nested_mail_folder_without_cur_new_is_discovered(self):
        module = load_module()
        with tempfile.TemporaryDirectory() as tmp:
            maildir = Path(tmp) / "maildir"
            nested = maildir / "dave" / "mail" / "lotus" / "deep"
            nested.mkdir(parents=True)
            (nested / "0001.eml").write_text("x")
            users, folders, entries = module.collect_email_paths(maildir)
            self.assertEqual(users, ["dave"])
            self.assertEqual(folders, 1)
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0][1], "dave")
            self.assertEqual(entries[0][2], "mail")


if __name__ == "__main__":
    unittest.main()
