#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PYTHONPATH:/data/userwj/projects/epf-deps/enerf-python" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
if [[ "${1:-}" == balanced ]]; then exec python -Bu scripts/dense_balanced.py score; fi
exec python -Bu scripts/dense_replica_score.py "$@"
