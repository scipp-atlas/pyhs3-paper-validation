#!/usr/bin/env python3
"""
Section 6 re-measurement at pyhs3 main: build, compile and evaluate the NLL of
one analysis of one workspace, with one backend, in a fresh process.

Measures, in order:
  load_s         Workspace.load
  model_s        ws.model(analysis, ...)            (graph construction)
  nodes_before   apply nodes in the graph of model.log_prob before rewriting
  compile_s      model.compile_nll(backend=..., gradient=True), cold caches
  nodes_after    apply nodes of the compiled function (C backend only)
  eval_*_ms      nll.value_and_grad(x0): one warm-up, then repeated calls
  batch_*        JAX only: compile_nll(batched=True) on K parameter vectors
  peak_rss_mib   ru_maxrss of this process at the end

Run one (workspace, backend) per process so that peak memory and the cold
compile are not polluted by earlier runs; the driver run_section6.sh does this.

Usage:
  python bench_workspace.py WORKSPACE.json ANALYSIS BACKEND OUT.jsonl
         [--parameter-set NAME] [--eval-seconds S] [--batch K]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pytensor
from pytensor.graph.traversal import ancestors

import pyhs3


T_START = time.perf_counter()


def stage(msg: str) -> None:
    """Progress marker, so a long run that dies still shows where it was."""
    print(f"[stage +{time.perf_counter() - T_START:8.1f}s] {msg}", flush=True)


def count_apply_nodes(output) -> int:
    return len({v.owner for v in ancestors([output]) if v.owner is not None})


def time_calls(fn, seconds: float, max_calls: int = 1000) -> list[float]:
    fn()  # warm-up
    samples: list[float] = []
    t_end = time.perf_counter() + seconds
    while len(samples) < max_calls and (len(samples) < 5 or time.perf_counter() < t_end):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return samples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("workspace", type=Path)
    ap.add_argument("analysis")
    ap.add_argument("backend", choices=["c", "jax"])
    ap.add_argument("out", type=Path)
    ap.add_argument("--parameter-set", default=None)
    ap.add_argument("--eval-seconds", type=float, default=20.0)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    row: dict = {
        "workspace": args.workspace.name,
        "analysis": args.analysis,
        "backend": args.backend,
        "parameter_set": args.parameter_set,
        "pyhs3": pyhs3.__version__,
        "pytensor": pytensor.__version__,
        "numpy": np.__version__,
        "python": sys.version.split()[0],
        "host": platform.node(),
        "compiledir": str(pytensor.config.compiledir),
    }

    def checkpoint() -> None:
        row["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        with args.out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")

    stage(f"load {args.workspace.name} backend={args.backend}")
    t0 = time.perf_counter()
    ws = pyhs3.Workspace.load(args.workspace)
    row["load_s"] = time.perf_counter() - t0

    kwargs = {"progress": False}
    if args.parameter_set:
        kwargs["parameter_set"] = args.parameter_set
    stage("build model")
    t0 = time.perf_counter()
    model = ws.model(args.analysis, **kwargs)
    row["model_s"] = time.perf_counter() - t0
    row["nodes_before"] = count_apply_nodes(model.log_prob)

    stage(f"compile_nll start (nodes_before={row['nodes_before']})")
    t0 = time.perf_counter()
    nll = model.compile_nll(backend=args.backend, gradient=True)
    row["compile_s"] = time.perf_counter() - t0
    row["n_free"] = len(nll.parameter_names)
    fgraph = getattr(getattr(getattr(nll, "_fn", None), "maker", None), "fgraph", None)
    row["nodes_after"] = len(fgraph.apply_nodes) if fgraph is not None else None

    x0 = np.asarray(nll.initial, dtype=np.float64)
    value, grad = nll.value_and_grad(x0)
    row["nll_at_initial"] = float(value)
    row["grad_norm_at_initial"] = float(np.linalg.norm(grad))
    checkpoint()  # keep the compile numbers even if evaluation fails
    stage(f"compiled in {row['compile_s']:.1f} s; timing evaluations")

    # CompiledNLL caches the last evaluation per parameter vector, so repeated
    # calls at one x would time a cache hit; alternate between two vectors that
    # differ by 1e-9 so every timed call evaluates the compiled function.
    x_pair = (x0, x0 + 1e-9)
    state = {"i": 0}

    def next_x(pair):
        state["i"] ^= 1
        return pair[state["i"]]

    samples = time_calls(lambda: nll.value_and_grad(next_x(x_pair)), args.eval_seconds)
    row["eval_n"] = len(samples)
    row["eval_median_ms"] = statistics.median(samples) * 1e3
    row["eval_min_ms"] = min(samples) * 1e3

    if args.backend == "jax" and args.batch > 1:
        t0 = time.perf_counter()
        bnll = model.compile_nll(backend="jax", gradient=True, batched=True)
        row["batch_compile_s"] = time.perf_counter() - t0
        rng = np.random.default_rng(1)
        # (K, P): K parameter vectors scattered by 1e-3 around the start point
        xs = x0[None, :] + 1e-3 * rng.standard_normal((args.batch, x0.size))
        t0 = time.perf_counter()
        bnll.value_and_grad(xs)  # first call with this K compiles in XLA
        row["batch_first_call_s"] = time.perf_counter() - t0
        xs_pair = (xs, xs + 1e-9)
        bsamples = time_calls(lambda: bnll.value_and_grad(next_x(xs_pair)), args.eval_seconds)
        row["batch_k"] = args.batch
        row["batch_median_ms"] = statistics.median(bsamples) * 1e3
        row["batch_per_point_ms"] = row["batch_median_ms"] / args.batch

    row["done"] = True
    checkpoint()
    print(json.dumps(row, indent=1))


if __name__ == "__main__":
    main()
