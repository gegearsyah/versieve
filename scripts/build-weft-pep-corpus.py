#!/usr/bin/env python3
"""Build the PEP structure-link corpus from a local clone of python/peps.

Units are PEP sections (verbatim text; PEP number and section title kept as
metadata). Links come from PEP headers only: Superseded-By, Supersedes and
Requires. Writes units.jsonl, links.jsonl and a receipt to
D:/weft-v2-corpora/peps/. Run with: python -I scripts/build-weft-pep-corpus.py
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

RAW_DIR = Path("D:/weft-v2-corpora/raw/peps")
PEPS_DIR = RAW_DIR / "peps"
OUT_DIR = Path("D:/weft-v2-corpora/peps")
LINK_TYPES = {"Superseded-By": "superseded-by", "Supersedes": "supersedes", "Requires": "requires"}
FIELD_RE = re.compile(r"([A-Za-z-]+):\s*(.*)$")
UNDERLINE_RE = re.compile(r"^([^\w\s])\1*$")
PEP_FILE_RE = re.compile(r"^pep-(\d+)\.(rst|md)$")
HEADER_LIMIT = 60


def parse_header(lines: list[str]) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in lines[:HEADER_LIMIT]:
        if not line.strip():
            break
        m = FIELD_RE.match(line)
        if m:
            fields[m.group(1)] = m.group(2).strip()
        elif line[:1] in (" ", "\t"):
            continue
        else:
            break
    return fields


def parse_sections(lines: list[str]) -> list[tuple[str, str]]:
    """(title, verbatim block) per RST section; the PEP title itself is not a section."""
    heads: list[int] = []
    for i, t in enumerate(lines[:-1]):
        if not t.strip() or t.startswith((" ", "\t")) or UNDERLINE_RE.match(t):
            continue
        u = lines[i + 1]
        if UNDERLINE_RE.match(u) and len(u) >= len(t) and len(u) >= 2:
            heads.append(i)
    out: list[tuple[str, str]] = []
    for j in range(1, len(heads)):
        end = heads[j + 1] if j + 1 < len(heads) else len(lines)
        out.append((lines[heads[j]].strip(), "\n".join(lines[heads[j]:end]).rstrip()))
    return out


def main() -> int:
    assert RAW_DIR.is_dir() and PEPS_DIR.is_dir(), "clone python/peps into D:/weft-v2-corpora/raw/peps first"
    files = sorted(PEPS_DIR.glob("pep-*.rst"), key=lambda p: p.name) + sorted(PEPS_DIR.glob("pep-*.md"), key=lambda p: p.name)
    assert files, "no PEP documents found"

    commit = subprocess.run(
        ["git", "-C", str(RAW_DIR), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()

    manifest: list[str] = []
    units: list[dict] = []
    links: list[dict] = []
    n_sections = 0
    zero_section_files: list[str] = []
    pep_numbers: set[int] = set()
    for path in files:
        m = PEP_FILE_RE.match(path.name)
        assert m, f"unexpected file name {path.name}"
        pep = int(m.group(1))
        assert pep not in pep_numbers, f"duplicate PEP number {pep}"
        pep_numbers.add(pep)
        manifest.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}")
        data = path.read_text(encoding="utf-8", errors="replace")
        lines = data.split("\n")
        header = parse_header(lines)
        header_pep = header.get("PEP")
        assert header_pep is not None and int(header_pep) == pep, (
            f"{path.name}: header PEP {header_pep!r} does not match file number {pep}"
        )
        sections = parse_sections(lines)
        n_sections += len(sections)
        if not sections:
            zero_section_files.append(path.name)
        for pos, (title, text) in enumerate(sections):
            assert text.strip(), f"{path.name} section {pos} empty"
            units.append({"pep": pep, "file": path.name, "section": title, "position": pos, "text": text})
        for key, link_type in LINK_TYPES.items():
            if key not in header:
                continue
            for target in re.findall(r"\d+", header[key]):
                links.append({"type": link_type, "source": pep, "target": int(target), "file": path.name})

    assert len(units) == n_sections, "unit count differs from sections parsed"
    bad = [l for l in links if l["source"] not in pep_numbers or l["target"] not in pep_numbers]
    assert not bad, f"declared links pointing outside the corpus: {bad[:10]}"

    manifest.sort()
    manifest_sha = hashlib.sha256(("\n".join(manifest) + "\n").encode("utf-8")).hexdigest()
    by_type: dict[str, int] = {}
    for l in links:
        by_type[l["type"]] = by_type.get(l["type"], 0) + 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "units.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for u in units:
            fh.write(json.dumps(u, ensure_ascii=False) + "\n")
    with (OUT_DIR / "links.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for l in links:
            fh.write(json.dumps(l) + "\n")

    receipt = {
        "kind": "weft-pep-corpus",
        "source": {"repo": "python/peps", "url": "https://github.com/python/peps", "commit": commit,
                   "localDir": str(RAW_DIR)},
        "files": len(files),
        "manifestSha256": manifest_sha,
        "peps": len(pep_numbers),
        "sections": n_sections,
        "links": by_type,
        "zeroSectionPeps": zero_section_files,
        "generatorScriptSha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "createdUtc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (OUT_DIR / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"kind": receipt["kind"], "peps": receipt["peps"], "sections": receipt["sections"],
                      "links": receipt["links"], "receipt": str(OUT_DIR / "receipt.json")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
