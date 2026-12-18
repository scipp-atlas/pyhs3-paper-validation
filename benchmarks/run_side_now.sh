#!/bin/bash
# Batching rerun and one-fit timings at ba9d654, on a different core from the
# HWW runs (which are pinned to the first allowed CPU).
cd "$(dirname "$0")"
ROOT=..
FIRST=$(taskset -pc $$ | awk -F: '{print $2}' | tr -d ' ' | cut -d, -f1 | cut -d- -f1)
CPU=$((FIRST + 2))
ENVV="env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin TERM=dumb OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 JAX_PLATFORMS=cpu"
XF="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
echo "=== batching start cpu=$CPU $(date -u +%FT%TZ)" >> side.log
$ENVV XLA_FLAGS="$XF" PYTENSOR_FLAGS="compiledir=${TMPDIR:-/tmp}/pt-batch" taskset -c $CPU pixi run --manifest-path $ROOT/pixi.toml python batching/bench_batching.py batching/bench_batching_ba9d654.csv --n-repeats 50 >> side.log 2>&1
echo "=== batching exit $? $(date -u +%FT%TZ)" >> side.log
BBYY=$ROOT/inputs/WS-bbyy-non-resonant-non-param.json
for b in jax c; do
  echo "=== fit_bbyy_$b start $(date -u +%FT%TZ)" >> side.log
  $ENVV XLA_FLAGS="$XF" PYTENSOR_FLAGS="compiledir=${TMPDIR:-/tmp}/pt-fit-$b" timeout 3h taskset -c $CPU pixi run --manifest-path $ROOT/pixi.toml python fit_once.py $BBYY CombinedPdf_combData default_values $b fits.jsonl >> side.log 2>&1
  echo "=== fit_bbyy_$b exit $? $(date -u +%FT%TZ)" >> side.log
done
echo "=== SIDE DONE $(date -u +%FT%TZ)" >> side.log
