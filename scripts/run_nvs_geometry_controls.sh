#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
export CUDA_VISIBLE_DEVICES=1
deps=/data/userwj/projects/epf-deps
run=/data/userwj/epf-runs
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
out="$run/nvs_geometry_controls"
mkdir -p "$out"
weights="$run/visibility_fusion/visibility/step_012000.pt"
case "${1:-full}" in
    smoke) dsec=(--sequences thun_00_a --per-sequence 1); mvsec=(--count 1); suffix=_smoke ;;
    full) dsec=(); mvsec=(); suffix= ;;
    *) exit 2 ;;
esac
python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
    "$deps/fast-feature-fields" "$weights" "$out/dsec$suffix.json" --geometry-controls \
    --assets "$EPF_ASSETS" --preview "$out/dsec$suffix.png" "${dsec[@]}"
flight="$EPF_MVSEC/indoor_flying"
python -u dvlt_real_transfer.py "$flight" "$flight/calibration/camchain-imucam-indoor_flying.yaml" \
    "$EPF_ASSETS" "$weights" "$deps/fast-feature-fields" "$EPF_ASSETS/f3.pth" \
    "$out/mvsec$suffix.json" --known-source-intrinsics --calibrated-source-control --geometry-controls --lpips "${mvsec[@]}"
if [[ -z "$suffix" ]]; then
    python scripts/summarize_nvs_geometry_controls.py "$out" results/dsec_wide_nvs \
        results/visibility_fusion/test_visibility/mvsec.json "$out/comparison.json"
fi
