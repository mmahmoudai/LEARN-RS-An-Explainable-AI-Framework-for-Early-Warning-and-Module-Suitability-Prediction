#!/usr/bin/env python
"""Download and extract OULAD into ./data/oulad.

OULAD is released under CC BY 4.0.  The historical analyse.kmi endpoint now
returns an HTML landing page, so we use the CDN zip (with the UCI mirror as a
fallback) and verify the ZIP signature before extracting.

    python scripts/download_data.py
"""
from __future__ import annotations

import io
import os
import sys
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(ROOT, "data", "oulad")

URLS = [
    "http://schools.stem.open.ac.uk/cdn/files/anonymisedData.zip",
    "https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip",
]
EXPECTED = {"studentInfo.csv", "studentVle.csv", "vle.csv", "assessments.csv",
            "studentAssessment.csv", "studentRegistration.csv", "courses.csv"}


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.read()


def main() -> int:
    os.makedirs(DEST, exist_ok=True)
    have = {f for f in EXPECTED if os.path.exists(os.path.join(DEST, f))}
    if have == EXPECTED:
        print(f"OULAD already present in {DEST}")
        return 0

    blob = None
    for url in URLS:
        try:
            print(f"Downloading {url} ...")
            data = fetch(url)
            if data[:2] == b"PK":          # ZIP signature
                blob = data
                print(f"  -> {len(data)/1e6:.1f} MB OK")
                break
            print("  -> not a ZIP (likely an HTML page); trying next mirror")
        except Exception as e:                      # noqa: BLE001
            print(f"  -> error: {e}")
    if blob is None:
        print("ERROR: could not download a valid OULAD zip from any mirror.",
              file=sys.stderr)
        return 1

    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        z.extractall(DEST)
    missing = EXPECTED - set(os.listdir(DEST))
    if missing:
        print(f"ERROR: missing files after extraction: {missing}", file=sys.stderr)
        return 1
    print(f"Extracted {len(EXPECTED)} CSVs to {DEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
