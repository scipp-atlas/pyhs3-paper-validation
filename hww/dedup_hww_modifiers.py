#!/usr/bin/env python3
"""Make the HWW HEPData export (resource 3969484) loadable by pyhs3 for timing.

Ten samples list two different normsys modifiers under one name, both acting on
the same nuisance parameter (pyhs3 issue #252, closed as an export defect).
This renames every repeat to ``<name>__dup<k>`` and keeps its ``parameter``, so
both multiplicative factors still apply and the constraint, keyed by parameter
name, is still added once. Used only for the Section 6 timings.

Usage: python dedup_hww_modifiers.py IN.json OUT.json
"""

import collections
import json
import sys

src, dst = sys.argv[1], sys.argv[2]
ws = json.load(open(src))
renamed = 0
for dist in ws["distributions"]:
    if dist.get("type") != "histfactory_dist":
        continue
    for sample in dist["samples"]:
        seen: collections.Counter = collections.Counter()
        for mod in sample["modifiers"]:
            key = (mod["type"], mod["name"])
            if seen[key]:
                mod["name"] = f"{mod['name']}__dup{seen[key]}"
                renamed += 1
            seen[key] += 1
json.dump(ws, open(dst, "w"))
print(f"renamed {renamed} repeated modifiers")
