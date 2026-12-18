#!/usr/bin/env python3
"""
F14 batching: pyhs3 NLL as one batched call vs a Python loop over events.

Reuses diagnostic_nll_batching() and prepare_pyhs3() verbatim from Daryna
Shevchuk's pyhs3-benchmarks commit 06f7f71a
(src/run_roofit_cache_and_batch_diagnostics.py, copied here as
daryna_diag_06f7f71a.py); the RooFit parts of that script are not run.
Inputs are her public toy workspaces (pyhs3-benchmarks inputs/ @06f7f71a).

Usage: python bench_batching.py OUT.csv [--n-repeats N]
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import pytensor

import pyhs3
from daryna_diag_06f7f71a import diagnostic_nll_batching, prepare_pyhs3

HERE = Path(__file__).resolve().parent
CASES = [
    # (workspace file, analysis, target distribution, data name, poi)
    ("1ch_bkgRooExp_sigGauss_shapeFloat_npOn_constrGauss_yield10x.json", "L_ch0", "model_ch0", "combData_ch0", "mu_sig"),
    ("5ch_bkgRooExp_sigGeneric_shapeFloat_npOn_constrGauss_yield10x.json", "L_ch0", "model_ch0", "combData_ch0", "mu_sig"),
]
MODES = ["FAST_RUN", "CVM"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n-repeats", type=int, default=20)
    args = ap.parse_args()
    rows = []
    for fname, analysis, target, data_name, poi in CASES:
        for mode in MODES:
            t0 = time.perf_counter()
            model, params, x_values = prepare_pyhs3(
                workspace_path=HERE / fname,
                analysis=analysis,
                data_name=data_name,
                observable_name="x",
                observable_index=0,
                mode=mode,
                parameter_point_name=None,
            )
            construct = time.perf_counter() - t0
            t0 = time.perf_counter()
            model.logpdf(target, **params)  # first call compiles the log-pdf
            compile_s = time.perf_counter() - t0
            res = diagnostic_nll_batching(
                model=model, params=params, target=target, poi_name=poi,
                x_values=x_values, observable_name="x", mu_value=1.0,
                n_repeats=args.n_repeats,
            )
            row = {
                "workspace": fname, "analysis": analysis, "target": target, "mode": mode,
                "n_events": res["n_events"], "n_repeats": res["n_repeats"],
                "construct_s": construct, "first_logpdf_call_s": compile_s,
                "batched_median_us": res["pyhs3_batched_median_seconds"] * 1e6,
                "nonbatched_median_us": res["pyhs3_nonbatched_median_seconds"] * 1e6,
                "nonbatched_over_batched": res["pyhs3_nonbatched_over_batched"],
                "batched_nll": res["pyhs3_batched_nll"], "abs_nll_diff": res["pyhs3_abs_nll_diff"],
                "pyhs3": pyhs3.__version__, "pytensor": pytensor.__version__, "numpy": np.__version__,
                "python": sys.version.split()[0],
            }
            rows.append(row)
            print({k: row[k] for k in ("workspace", "mode", "n_events", "batched_median_us", "nonbatched_median_us", "nonbatched_over_batched", "abs_nll_diff", "construct_s", "first_logpdf_call_s")}, flush=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
