#!/usr/bin/env python3
"""Download the public inputs of the validation and check their content hashes.

The HEPData files are too large to keep in this repository (the HH->bbyy
workspace is 22 MB), so they are fetched from their DOI-registered sources.
The VH->WW* workspace is then given unique modifier names (see
../hww/dedup_hww_modifiers.py) for use with pyhs3.

Usage: python inputs/fetch_inputs.py
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# (local name, URL, content SHA-256 as computed by content_sha256, source)
FILES = [
    (
        "HWW_inclusive_hs3_02.json",
        "https://www.hepdata.net/record/resource/3969484?view=true",
        "2c20bc443296e411e9f74cd3852bbf70b4068cc5f38c89f7cba76068d163f71e",
        "ATLAS VH->WW*, HEPData 10.17182/hepdata.157861.v1/r1",
    ),
    (
        "WS-bbyy-non-resonant-non-param.json",
        "https://www.hepdata.net/record/resource/4345316?view=true",
        "3728ed8c2e9216351c6bb800d8ac7fbd0c8c9d84cd274dd7c62d3c203692531c",
        "ATLAS HH->bbyy, HEPData 10.17182/hepdata.160696.v2/r1",
    ),
    (
        "WS-bbyy-non-resonant-non-param-isofix_muscan.json",
        "https://raw.githubusercontent.com/scipp-atlas/workspace-scripts/"
        "cb1e41e2ad8a690895db737c9f8b2a9005b4aff0/scans/WS-bbyy-non-resonant-non-param-isofix_muscan.json",
        "974fd06cd347ed828256bf8a520d6cb89ae7b99b07b853d8a1f5f50ab37be12a",
        "quickFit mu_HH scan with conditional best-fit snapshots, scipp-atlas/workspace-scripts@cb1e41e",
    ),
]


def content_sha256(path: Path) -> str:
    """SHA-256 of the JSON content in canonical form (sorted keys, no whitespace).

    HEPData serves the same JSON with different formatting depending on the
    request, so the raw bytes are not stable; the parsed content is.
    """
    canonical = json.dumps(json.loads(path.read_text()), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def main() -> int:
    for name, url, expected, source in FILES:
        path = HERE / name
        if not path.exists():
            print(f"fetching {name} ({source})")
            # curl rather than urllib: HEPData refuses urllib's requests (HTTP 403).
            subprocess.run(["curl", "-sSfL", "-o", str(path), url], check=True)
        got = content_sha256(path)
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
