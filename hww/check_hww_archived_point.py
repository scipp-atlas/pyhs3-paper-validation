#!/usr/bin/env python3
"""Evaluate -2 ln L of the HS3 v0.2 HWW export at the archived pyhs3 fit point.

Reproduces the gallery bundle's check-pyhs3 with a given pyhs3: rename the
repeated modifier names (dedup_hww_modifiers.py), build the analysis model,
evaluate -2*log_prob with PyTensor's Python linker and no graph rewrites (no C
compilation), and compare with the archived value from pyhs3 56527f28f.

The Python linker evaluates elementwise operations of at most 32 operands
(inputs plus output), so wide sums and products are first split into nested
chunks of at most 31 inputs, which leaves the value unchanged.

Usage: python check_hww_archived_point.py HWW_inclusive_hs3_02.json FIT_POINT.json
FIT_POINT.json is the "fit_values" mapping of the bundle's
reference/pyhs3/pyhs3_iminuit_unconditional.json.

Result at pyhs3 ba9d654 (2026-12-18, UChicago AF): -2 ln L = 1491.4711602880488,
archived 1491.4711602893658, difference -1.3e-9.
"""

import json
import subprocess
import tempfile
import sys
import time
from pathlib import Path

import numpy as np
import pytensor
import pytensor.tensor as pt
from pytensor.graph.fg import FunctionGraph
from pytensor.graph.traversal import explicit_graph_inputs
from pytensor.scalar import basic as ps
from pytensor.tensor.elemwise import Elemwise

import pyhs3

ARCHIVED = 1491.4711602893658  # pyhs3_minus2logL in pyhs3_iminuit_unconditional.json
MAX_INPUTS = 31

src, point = sys.argv[1], sys.argv[2]
dedup_path = str(Path(tempfile.mkdtemp()) / "hww02_dedup.json")
dedup = Path(__file__).with_name("dedup_hww_modifiers.py")
subprocess.run([sys.executable, str(dedup), src, dedup_path], check=True)
ws = pyhs3.Workspace.load(dedup_path)
t0 = time.perf_counter()
model = ws.model("combPdf_obsData", parameter_set="SnSh_AllVars_Unconditional_obsData", progress=False)
print(f"pyhs3 {pyhs3.__version__}, pytensor {pytensor.__version__}; model built in {time.perf_counter() - t0:.1f} s", flush=True)

out = -2 * model.log_prob
inputs = [v for v in explicit_graph_inputs([out]) if v.name is not None]
fg = FunctionGraph(inputs, [out], clone=False)
for node in list(fg.toposort()):
    if isinstance(node.op, Elemwise) and len(node.inputs) > MAX_INPUTS:
        scalar = node.op.scalar_op
        if isinstance(scalar, ps.Add):
            combine = pt.add
        elif isinstance(scalar, ps.Mul):
            combine = pt.mul
        else:
            raise SystemExit(f"cannot split {node.op} with {len(node.inputs)} inputs")
        terms = list(node.inputs)
        while len(terms) > MAX_INPUTS:
            terms = [
                combine(*terms[i : i + MAX_INPUTS]) if len(terms[i : i + MAX_INPUTS]) > 1 else terms[i]
                for i in range(0, len(terms), MAX_INPUTS)
            ]
        fg.replace(node.outputs[0], combine(*terms), import_missing=True)
out = fg.outputs[0]

fn = pytensor.function(
    inputs, out, mode=pytensor.compile.mode.Mode(linker="py", optimizer=None), on_unused_input="ignore"
)
fit = json.load(open(point))
missing = [v.name for v in inputs if v.name not in fit]
if missing:
    raise SystemExit(f"inputs missing from the fit point: {missing[:10]}")
values = [np.asarray(fit[v.name], dtype=v.type.dtype) for v in inputs]  # all scalar parameters
value = float(np.asarray(fn(*values)).squeeze())
print(json.dumps({"pyhs3": pyhs3.__version__, "minus2logL": value, "archived": ARCHIVED, "difference": value - ARCHIVED}))
