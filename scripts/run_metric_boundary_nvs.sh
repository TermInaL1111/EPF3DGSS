#!/usr/bin/env bash
# Reuse the held-out DSEC/EventScape NVS cohorts with a frozen 12k head.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
case "${EPF_METRIC_GPU:-1}" in
    0|1) export CUDA_VISIBLE_DEVICES="${EPF_METRIC_GPU:-1}" ;;
    *) exit 2 ;;
esac
deps=/data/userwj/projects/epf-deps
run=/data/userwj/epf-runs
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
out="$run/${EPF_METRIC_BOUNDARY_DIR:-eventscape_metric_boundary}"
case "${1:-full}" in
    smoke) out="${out}_smoke"; limits=(--test-limit 2) ;;
    full) limits=() ;;
    *) exit 2 ;;
esac

head="$out/training/latest.pt"
test -s "$head"
exec 9>"$run/${EPF_METRIC_GPU_LOCK:-epf-gpu1.lock}"
flock 9
python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
    "$run/eventscape_realm_20k/geometry/latest.pt" "$out/render_dsec_eventscape" \
    --eventscape-root /data/userwj/datasets/EventScape \
    --eventscape-cameras "$run/eventscape_rgbd_cameras" \
    --dsec-temporal-cameras "$run/dsec_temporal_cameras" \
    --head octree_pixel_visibility_only --geometry predicted --known-source-intrinsics \
    --target-offset 4 --steps 0 --init-head "$run/visibility_fusion/visibility/step_012000.pt" \
    --metric-boundary-comparison "$head" --lpips --seed 11 "${limits[@]}"
if [[ "${1:-full}" == full ]]; then
    python scripts/summarize_metric_boundary_ablation.py "$out" \
        results/visibility_fusion/test_visibility "$head" "$out/comparison.json"
fi
