#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
export PYTHONUTF8=1 LANG=C.UTF-8 LC_ALL=C.UTF-8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH:/data/userwj/projects/epf-deps/OctreeSplat:/data/userwj/projects/epf-deps/octree-cpu-deps"
exec 9<"/data/userwj/epf-runs/epf-gpu1.lock"
flock 9
exec python -Bu scripts/dense_tartan.py check
