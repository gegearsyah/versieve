#!/usr/bin/env python3
"""Download the EDRM Enron v2 per-custodian ZIPs for the #84 v2 corpus compile.

Downloads every complete (non-split-archive) custodian zip from the Internet
Archive item edrm.enron.email.data.set.v2.xml, skipping the 4 custodians
already held in data/enron-hunt/ and the kean-s/kaminski split parts per the
founder's GO ruling (skip split archives). Resumable: files that already exist
with a matching md5 are skipped, partial downloads resume via curl -C -.

Usage:
  python scripts/download-edrm-custodians.py --dest D:/enron-full/zips
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ITEM = "edrm.enron.email.data.set.v2.xml"
ITEM_URL = f"https://archive.org/download/{ITEM}"
# Ruled out: kean-s and kaminski are split archives (the parser naming bug is
# moot without them, and they are ~1/3 of the bytes). Already on disk locally:
LOCAL_CUSTODIANS = ("crandall-s", "salisbury-h", "scholtes-d", "semperger-c")


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def custodian_of(name: str) -> str | None:
    # single zips look like edrm-enron-v2_<custodian>_xml.zip; split parts
    # (edrm-enron-v2_kean-s_xml_1of8.zip) carry _xml_NofM and are excluded
    if re.search(r"_xml_\d+of\d+\.zip$", name):
        return None
    if "_xml" not in name or not name.endswith(".zip"):
        return None
    head = name.split("_xml")[0]
    if not head.startswith("edrm-enron-v2_"):
        return None
    return head[len("edrm-enron-v2_"):] or None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", required=True, type=Path)
    ap.add_argument("--meta-cache", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    cache = args.meta_cache or args.dest / "item-metadata.json"

    if cache.exists():
        meta = json.loads(cache.read_text(encoding="utf-8"))
    else:
        with urllib.request.urlopen(f"https://archive.org/metadata/{ITEM}", timeout=60) as r:
            meta = json.loads(r.read().decode("utf-8"))
        cache.write_text(json.dumps(meta), encoding="utf-8")

    files = []
    for entry in meta.get("files", []):
        name = entry.get("name", "")
        custodian = custodian_of(name)
        if custodian is None:
            continue
        if custodian in LOCAL_CUSTODIANS:
            continue
        files.append((name, entry.get("md5", ""), int(entry.get("size", 0))))
    files.sort()
    total = sum(size for _, _, size in files)
    print(f"{len(files)} custodian zips to fetch, {total / 1e9:.1f} GB total", flush=True)

    pending = []
    for name, md5, size in files:
        dest = args.dest / name
        if dest.exists() and dest.stat().st_size == size and (not md5 or md5_of(dest) == md5):
            print(f"skip (done): {name}", flush=True)
            continue
        pending.append((name, md5, size))

    failures = []
    def fetch(item):
        # archive.org throttles ~1MB/s per connection; the link does more,
        # so run several single-custodian transfers at once
        name, md5, size = item
        dest = args.dest / name
        r = subprocess.run(
            ["curl", "-f", "-L", "-C", "-", "--retry", "5", "--retry-delay", "30",
             "--connect-timeout", "60", "-sS", "-o", str(dest), f"{ITEM_URL}/{name}"],
        )
        if r.returncode == 0 and dest.exists() and dest.stat().st_size == size \
                and (not md5 or md5_of(dest) == md5):
            print(f"ok: {name}", flush=True)
            return None
        print(f"FAILED: {name} (rc={r.returncode}, "
              f"size={dest.stat().st_size if dest.exists() else 0}/{size})", flush=True)
        return item

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for round_no in range(1, 4):  # 3 passes, resuming partials
            if not pending:
                break
            print(f"--- pass {round_no}: {len(pending)} files, "
                  f"{args.workers} workers ---", flush=True)
            pending = [x for x in pool.map(fetch, pending) if x is not None]

    if pending:
        print(f"INCOMPLETE: {len(pending)} files failed after 3 passes:", flush=True)
        for name, _, _ in pending:
            print(f"  {name}", flush=True)
        return 1
    print("ALL CUSTODIAN ZIPS DOWNLOADED AND MD5-VERIFIED", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
