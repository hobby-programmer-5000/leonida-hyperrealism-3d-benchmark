#!/usr/bin/env python3
"""
Step 4 Helper — Live Crossref API DOI Verifier (Zero External Dependencies).
Extracts all DOIs (`10.xxxx/...`) from one or more Markdown files and queries
https://api.crossref.org/works/<doi> to verify real titles, years, and authors.

Usage:
    python verify_crossref_dois.py <path/to/REFERENCES.md> [...]
"""
from __future__ import annotations

import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DOI_RE = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)")


def clean_doi(raw: str) -> str:
    return raw.rstrip(".,);]>\"'")


def verify_doi(doi: str) -> tuple[bool, str]:
    url = f"https://api.crossref.org/works/{urllib.parse.quote(doi, safe='/')}"
    req = urllib.request.Request(url, headers={"User-Agent": "AgyBenchmarkWorkflow/3.0"})
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            msg = json.loads(resp.read().decode("utf-8")).get("message", {})
        title = (msg.get("title") or ["?"])[0]
        dp = (
            msg.get("published", {}).get("date-parts")
            or msg.get("issued", {}).get("date-parts")
            or [["?"]]
        )
        year = dp[0][0] if dp and dp[0] else "?"
        authors = ", ".join(a.get("family", "?") for a in (msg.get("author") or [])[:4]) or "?"
        return True, f"VERIFIED | {doi} | {year} | {authors} | {title}"
    except urllib.error.HTTPError as e:
        return False, f"FAIL (HTTP {e.code}) | {doi}"
    except Exception as e:
        return False, f"FAIL ({type(e).__name__}: {e}) | {doi}"


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python verify_crossref_dois.py <file.md> [...]", file=sys.stderr)
        return 2

    found: list[str] = []
    seen: set[str] = set()
    for arg in sys.argv[1:]:
        p = Path(arg)
        if not p.is_file():
            print(f"ERROR: File not found: {p}", file=sys.stderr)
            return 2
        text = p.read_text(encoding="utf-8", errors="replace")
        for m in DOI_RE.findall(text):
            d = clean_doi(m)
            if d.lower() not in seen:
                seen.add(d.lower())
                found.append(d)

    if not found:
        print("No DOIs found in provided file(s).")
        return 0

    failures = 0
    for d in found:
        ok, line = verify_doi(d)
        print(line, flush=True)
        if not ok:
            failures += 1

    print(f"SUMMARY: verified={len(found) - failures}/{len(found)}, failures={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
