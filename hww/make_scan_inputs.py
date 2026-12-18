#!/usr/bin/env python3
"""Build scans/muWH_nlls.json and scans/muZH_nlls.json from the gallery profiles.

Inputs (hww/reference/, copied from the HS3 gallery bundle of 2026-12-15):
  xroofit/xroofit_<poi>_profile.json   xRooFit, value "xroofit_nll"  = -ln L
  pyhs3/pyhs3_iminuit_<poi>_profile.json pyhs3,  value "pyhs3_minus2logL" = -2 ln L

Output: one entry per figure with the scan points common to both tools and the
absolute -ln L of each ("qf_nlls" is the reference, as for the bbyy file).
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF = HERE / "reference"
OUT = HERE.parent / "scans"


def load(path: Path, key: str, scale: float) -> dict[float, float]:
    points = json.loads(path.read_text())["points_scan_order"]
    return {round(p["poi"], 6): scale * p[key] for p in points}


def main() -> None:
    for poi in ("muWH", "muZH"):
        xroofit = load(REF / "xroofit" / f"xroofit_{poi}_profile.json", "xroofit_nll", 1.0)
        pyhs3 = load(REF / "pyhs3" / f"pyhs3_iminuit_{poi}_profile.json", "pyhs3_minus2logL", 0.5)
        mus = sorted(set(xroofit) & set(pyhs3))
        entry = {
            "workspace": "HWW_inclusive_hs3_02.json (pyhs3) / HS3 0.3 re-export (xRooFit)",
            "scan": f"HS3 gallery bundle 2026-12-15, reference/*/{poi}_profile",
            "mus": mus,
            "qf_nlls": [xroofit[m] for m in mus],
            "pyhs3_nlls": [pyhs3[m] for m in mus],
            "units": "-ln L (absolute); qf_nlls = xRooFit",
        }
        (OUT / f"{poi}_nlls.json").write_text(json.dumps([entry], indent=1))
        print(f"{poi}: {len(mus)} common points")


if __name__ == "__main__":
    main()
