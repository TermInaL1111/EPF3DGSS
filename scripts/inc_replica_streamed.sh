#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
[[ "$1" == 0 || "$1" == 1 ]]
repo="$PWD"
deps=/data/userwj/projects/epf-deps
export PYTHONPATH="$deps/inceventgs-python:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES="$1" TORCH_EXTENSIONS_DIR="/data/userwj/epf-runs/inceventgs/torch_extensions/gpu$1"
exec 9<"/data/userwj/epf-runs/epf-gpu$1.lock"
flock 9
cd "$deps/IncEventGS"
exec python -Bu "$repo/scripts/inc_replica_streamed.py" "$1"
