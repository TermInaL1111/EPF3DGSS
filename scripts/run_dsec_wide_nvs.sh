#!/usr/bin/env bash
# Run from this checkout with the DSEC data and local dependencies on this server.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh

run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
wide="$run/dsec_wide_nvs"
teacher="$run/source_view_supervision/rgb_teacher_12000"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
mkdir -p "$wide"

case "${1:-}" in
    cameras)
        export PYTHONPATH="$PYTHONPATH:$deps/kiss-icp-1.3.0"
        python -u scripts/prepare_dsec_wide_nvs.py "$EPF_DSEC" /data/userwj/datasets/DSEC/odometry \
            "$teacher/config.json" "$wide/cameras.json"
        ;;
    epf)
        export CUDA_VISIBLE_DEVICES=0
        python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$wide/cameras.json" \
            "$deps/fast-feature-fields" "$teacher/latest.pt" "$wide/epf.json" \
            --assets "$EPF_ASSETS" --preview "$wide/epf.png"
        ;;
    evggs)
        export CUDA_VISIBLE_DEVICES=1
        python -u evaluate_dsec_wide_nvs.py evggs "$EPF_DSEC" "$wide/cameras.json" \
            "$deps/EvGGS" "$EPF_ASSETS/evggs/CKPT/pretrain_evggs.pth" "$wide/evggs.json" \
            --preview "$wide/evggs.png"
        ;;
    *) printf 'Usage: %s {cameras|epf|evggs}\n' "$0" >&2; exit 2 ;;
esac
