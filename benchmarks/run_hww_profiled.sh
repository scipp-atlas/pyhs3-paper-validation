#!/bin/bash
# HWW (de-duplicated modifier names) timing at the pinned pyhs3, C and JAX run
# concurrently on separate cores, each sampled by py-spy (10 Hz, non-blocking)
# so the profile shows where compile time goes. Logs: hww_<backend>.log;
# profiles: hww_<backend>.pyspy.txt (collapsed stacks).
cd "$(dirname "$0")"
ROOT=..
HWWD=$ROOT/inputs/HWW_inclusive_hs3_02_dedup.json
FIRST=$(taskset -pc $$ | awk -F: '{print $2}' | tr -d ' ' | cut -d, -f1 | cut -d- -f1)
launch() {  # backend, cpu
  local b=$1 cpu=$2 cdir=${TMPDIR:-/tmp}/pt-hwwp-$1
  rm -rf "$cdir"
  (
    echo "=== hww_$b start cpu=$cpu $(date -u +%FT%TZ)"
    env -i HOME=$HOME PATH=$PWD/$ROOT/.pixi/envs/default/bin:/usr/local/bin:/usr/bin:/bin CONDA_PREFIX=$PWD/$ROOT/.pixi/envs/default TERM=dumb \
      OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
      XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" JAX_PLATFORMS=cpu \
      PYTENSOR_FLAGS="compiledir=$cdir" \
      timeout 6h taskset -c $cpu $ROOT/.pixi/envs/default/bin/py-spy record --nonblocking -r 10 --format raw \
        -o hww_$b.pyspy.txt -- $ROOT/.pixi/envs/default/bin/python bench_workspace.py $HWWD combPdf_obsData $b hww_profiled.jsonl \
        --parameter-set SnSh_AllVars_Unconditional_obsData
    echo "=== hww_$b exit $? $(date -u +%FT%TZ)"
  ) > hww_$b.log 2>&1 &
}
launch jax $FIRST
launch c $((FIRST + 2))
wait
echo "=== HWW PROFILED DONE $(date -u +%FT%TZ)" >> hww_jax.log
