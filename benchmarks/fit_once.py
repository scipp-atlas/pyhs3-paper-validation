#!/usr/bin/env python3
"""Time one unconditional iminuit fit (migrad, strategy 0, analytic gradient).

Usage: python fit_once.py WORKSPACE.json ANALYSIS PARAMETER_SET BACKEND OUT.jsonl
"""

import json
import resource
import sys
import time

from iminuit import Minuit

import pyhs3

path, analysis, pset, backend, out = sys.argv[1:6]
row = {"workspace": path.rsplit("/", 1)[-1], "backend": backend, "pyhs3": pyhs3.__version__}
model = pyhs3.Workspace.load(path).model(analysis, parameter_set=pset, progress=False)
t0 = time.perf_counter()
nll = model.compile_nll(backend=backend)
row["compile_s"] = time.perf_counter() - t0
minuit = Minuit(nll.value, nll.initial, grad=nll.grad, name=nll.parameter_names)
minuit.limits = nll.bounds
minuit.errordef = Minuit.LIKELIHOOD
minuit.strategy = 0
t0 = time.perf_counter()
minuit.migrad()
row["fit_s"] = time.perf_counter() - t0
row["nfcn"] = minuit.nfcn
row["ngrad"] = minuit.ngrad
row["valid"] = bool(minuit.valid)
row["fval"] = float(minuit.fval)
row["poi"] = {name: float(minuit.values[name]) for name in nll.parameters_of_interest[:3]}
row["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
open(out, "a").write(json.dumps(row) + "\n")
print(json.dumps(row))
