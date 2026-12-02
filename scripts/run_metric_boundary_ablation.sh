#!/usr/bin/env bash
# Compare shape-only and metric supervision with the same frozen geometry.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
case "${EPF_METRIC_GPU:-1}" in
    0|1) export CUDA_VISIBLE_DEVICES="${EPF_METRIC_GPU:-1}" ;;
    *) exit 2 ;;
esac

run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
geometry="$run/eventscape_realm_20k/geometry/latest.pt"
weights="$run/visibility_fusion/visibility/step_012000.pt"
eventscape=/data/userwj/datasets/EventScape
flight="$EPF_MVSEC/indoor_flying"
calib="$flight/calibration/camchain-imucam-indoor_flying.yaml"
out="$run/${EPF_METRIC_BOUNDARY_DIR:-eventscape_metric_boundary}"
case "${1:-full}" in
    smoke) out="${out}_smoke"; steps=8; val=3; limits=(--limit 3); count=1 ;;
    full) steps=2000; val=96; limits=(); count=24 ;;
    *) exit 2 ;;
esac
mkdir -p "$out"
exec 9>"$run/${EPF_METRIC_GPU_LOCK:-epf-gpu1.lock}"
flock 9
gradient=()
if [[ "${EPF_METRIC_EXACT_GRADIENT:-0}" == 1 ]]; then
    gradient=(--exact-scale-gradient)
fi
python -u train_event_depth_boundary.py "$eventscape" "$EPF_ASSETS" "$geometry" "$out/training" \
    --steps "$steps" --val-windows "$val" --metric-weight "${EPF_METRIC_WEIGHT:-.20}" \
    --tile-weight "${EPF_METRIC_TILE_WEIGHT:-0}" "${gradient[@]}"
head="$out/training/latest.pt"
for dataset in eventscape dsec mvsec; do
    case "$dataset" in
        eventscape) root="$eventscape"; frames=1 ;;
        dsec) root="$EPF_DSEC"; frames=24 ;;
        mvsec) root="$flight"; frames=24 ;;
    esac
    python -u evaluate_event_depth_boundary.py "$dataset" "$root" "$EPF_ASSETS" "$geometry" \
        "$head" "$out/${dataset}_depth.json" --frames "$frames" "${limits[@]}"
done
render=("$flight" "$calib" "$EPF_ASSETS" "$weights" "$deps/fast-feature-fields" "$EPF_ASSETS/f3.pth")
options=(--boundary "$head" --preserve-boundary-scale --known-source-intrinsics --lpips --count "$count")
python -u dvlt_real_transfer.py "${render[@]}" "$out/mvsec_nvs.json" "${options[@]}"
if (( count==24 )); then
    python -u dvlt_real_transfer.py "${render[@]}" "$out/mvsec_previews.json" "${options[@]}" --preview-dir "$out/previews"
fi
