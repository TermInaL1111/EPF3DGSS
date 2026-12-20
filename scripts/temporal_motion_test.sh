#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
export LANG=C.UTF-8 LC_ALL=C.UTF-8 PYTHONUTF8=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH:/data/userwj/projects/epf-deps/OctreeSplat:/data/userwj/projects/epf-deps/octree-cpu-deps"
[[ "$1" == 0 || "$1" == 1 ]]
export CUDA_VISIBLE_DEVICES="$1"
exec 9<"/data/userwj/epf-runs/epf-gpu$1.lock"
flock 9
exec python -Bu scripts/temporal_motion_test.py "$1"
