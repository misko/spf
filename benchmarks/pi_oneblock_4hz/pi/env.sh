#!/usr/bin/env bash

job=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$job"

python=/home/pi/spf-virtualenv/bin/python
bundle=$(realpath "$job/../2026_11_28_fp32_paired_100k")
source_tree=$(realpath "$job/../2026_11_29_dsp_promotion/promoted")
buffer_job=$(realpath "$job/../2026_12_02_buffer_4hz.Tj6qxM")
armed_job=$(realpath "$job/../2026_12_02_armed_4hz.SWsWl9")
handoff_job=$(realpath "$job/../2026_12_02_handoff_4hz.pIwrd4")

export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$job:$source_tree" GIT_OPTIONAL_LOCKS=0
export MPLCONFIGDIR="$job/caches/mpl" NUMBA_CACHE_DIR="$job/caches/numba"
export XDG_CACHE_HOME="$job/caches/xdg" TMPDIR="$job/scratch"
export NUMBA_THREADING_LAYER=omp NUMBA_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p -- "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$XDG_CACHE_HOME" "$TMPDIR" results raw probes
