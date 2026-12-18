#!/usr/bin/env python3
"""Download the public inputs of the validation and check their SHA-256 sums.

The HEPData files are too large to keep in this repository (the HH->bbyy
workspace is 22 MB), so they are fetched from their DOI-registered sources.
The VH->WW* workspace is then given unique modifier names (see
../hww/dedup_hww_modifiers.py) for use with pyhs3.

Usage: python inputs/fetch_inputs.py
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent

# (local name, URL, sha256, source)
FILES = [
    (
        "HWW_inclusive_hs3_02.json",
        "https://www.hepdata.net/record/resource/3969484?view=true",
        "4db7581f9ed3c97beb69f45f9613185cfab9b3341803d27cc12f7c2c22f1cb60",
        "ATLAS VH->WW*, HEPData 10.17182/hepdata.157861.v1/r1",
    ),
    (
        "WS-bbyy-non-resonant-non-param.json",
        "https://www.hepdata.net/record/resource/4345316?view=true",
        "7ae9402c1ded3296ecff6f3c83ee5120397c2bdd1a20197807c59048efbc973f",
        "ATLAS HH->bbyy, HEPData 10.17182/hepdata.160696.v2/r1",
    ),
    (
        "WS-bbyy-non-resonant-non-param-isofix_muscan.json",
        "https://raw.githubusercontent.com/scipp-atlas/workspace-scripts/"
        "cb1e41e2ad8a690895db737c9f8b2a9005b4aff0/scans/WS-bbyy-non-resonant-non-param-isofix_muscan.json",
        "942897b59457330a214853938194936c45c2c84d232d70b1c30ef1628d082a27",
        "quickFit mu_HH scan with conditional best-fit snapshots, scipp-atlas/workspace-scripts@cb1e41e",
    ),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    for name, url, expected, source in FILES:
        path = HERE / name
        if not path.exists():
            print(f"fetching {name} ({source})")
            urllib.request.urlretrieve(url, path)
        got = sha256(path)
        if got != expected:
            print(f"SHA-256 mismatch for {name}: expected {expected}, got {got}", file=sys.stderr)
            return 1
        print(f"ok  {name}")
    dedup = HERE / "HWW_inclusive_hs3_02_dedup.json"
    if not dedup.exists():
        subprocess.run(
            [sys.executable, str(HERE.parent / "hww" / "dedup_hww_modifiers.py"),
             str(HERE / "HWW_inclusive_hs3_02.json"), str(dedup)],
            check=True,
        )
        print(f"ok  {dedup.name} (repeated modifier names made unique)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
