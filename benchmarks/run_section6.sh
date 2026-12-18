#!/bin/bash
# Section 6 (Table 2) driver; run from any directory. Measured on the UChicago AF.
# One process per (workspace, backend), single core, clean env, fresh PyTensor
# compiledir per run so every compile is cold. Results append to section6.jsonl.
cd "$(dirname "$0")"
ROOT=..
OUT=section6.jsonl
BBYY=$ROOT/inputs/WS-bbyy-non-resonant-non-param.json
HWWD=$ROOT/inputs/HWW_inclusive_hs3_02_dedup.json
TOY=batching/1ch_bkgRooExp_sigGauss_shapeFloat_npOn_constrGauss_yield10x.json
CPU=$(taskset -pc $$ | awk -F: '{print $2}' | tr -d ' ' | cut -d, -f1 | cut -d- -f1)
run() {  # tag, then bench_workspace.py arguments
  local tag=$1; shift
  local cdir=${TMPDIR:-/tmp}/pt-$tag
  rm -rf "$cdir"
  echo "=== $tag start $(date -u +%FT%TZ)" >> section6.log
  env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin TERM=dumb \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" JAX_PLATFORMS=cpu \
    PYTENSOR_FLAGS="compiledir=$cdir" \
    timeout 5h taskset -c $CPU pixi run --manifest-path $ROOT/pixi.toml python bench_workspace.py "$@" >> section6.log 2>&1
  echo "=== $tag exit $? $(date -u +%FT%TZ)" >> section6.log
}
#run toy_c    $TOY L_ch0 c   $OUT
#run toy_jax  $TOY L_ch0 jax $OUT
run hwwd_jax $HWWD combPdf_obsData jax $OUT --parameter-set SnSh_AllVars_Unconditional_obsData
run hwwd_c   $HWWD combPdf_obsData c   $OUT --parameter-set SnSh_AllVars_Unconditional_obsData
run bbyy_jax $BBYY CombinedPdf_combData jax $OUT --parameter-set default_values
run bbyy_c   $BBYY CombinedPdf_combData c   $OUT --parameter-set default_values
echo "=== DONE $(date -u +%FT%TZ)" >> section6.log
