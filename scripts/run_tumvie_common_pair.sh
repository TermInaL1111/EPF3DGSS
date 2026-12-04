#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
phase="${1:?Specify check, epf-smoke, score or all}"
gpu="${2:?Specify physical GPU 0 or 1}"
scene="${3:-desk2}"
case "$phase" in check|epf-smoke|score|all) ;; *) exit 2 ;; esac
case "$gpu" in 0|1) export CUDA_VISIBLE_DEVICES="$gpu" ;; *) exit 2 ;; esac
case "$scene" in desk|desk2) ;; *) exit 2 ;; esac
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
prepared="$run/inceventgs/tumvie_${scene}_upstream"
work="$run/inceventgs/tumvie_${scene}_common"
audit="$work/upstream_fit_audit.json"
protocol="results/tumvie/${scene}_common_query_protocol.json"
trajectory="results/tumvie/five_sequences/mocap-${scene}.json"
weights="$run/weight_backups/2026-12-02_photometric_sweep/octree_visibility_12k.pt"
if [[ ! -s "$audit" ]]; then
    EPF_INCEVENTGS_GPU="$gpu" bash scripts/run_inceventgs_tumvie.sh "$prepared" "$work" common-check "$protocol"
fi
if [[ "$phase" == all && ! -s "$work/event_only/scene.pt" ]]; then
    EPF_INCEVENTGS_GPU="$gpu" bash scripts/run_inceventgs_tumvie.sh "$prepared" "$work" common-run "$protocol"
fi
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
if [[ "$phase" == all || "$phase" == score || "$phase" == epf-smoke ]]; then
    if [[ "$phase" == all ]]; then phase=score; fi
    lock="$run/epf-gpu$gpu.lock"
    if [[ "$phase" == epf-smoke && "${EPF_TUMVIE_SMOKE_SHARE:-0}" == 1 ]]; then
        available=$(nvidia-smi --id="$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
        (( available >= 32000 ))
        lock="$run/epf-gpu$gpu-tumvie-smoke.lock"
    fi
    exec 9>"$lock"
    flock 9
fi
python -u evaluate_tumvie_pair.py "$phase" /data/userwj/datasets/TUM-VIE "$prepared" \
    "$protocol" "$work" "$trajectory" "$EPF_ASSETS" "$weights" "$work/paired.json"
