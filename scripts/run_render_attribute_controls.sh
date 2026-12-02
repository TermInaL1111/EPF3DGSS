#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh

deps=/data/userwj/projects/epf-deps
repo="$PWD"
run=/data/userwj/epf-runs
backup="$run/weight_backups/2026-12-02_photometric_sweep"
export CUDA_VISIBLE_DEVICES=1
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
mkdir -p "$TORCH_EXTENSIONS_DIR"
sha256sum -c "$backup/input_sha256.txt"
out="$run/render_attribute_controls"
source_color=()
case "${1:-attributes}" in
    attributes) ;;
    source-color)
        out="$run/render_source_color"
        source_color=(--render-source-color)
        ;;
    e2vid)
        out="$run/render_e2vid_color"
        intensity="$run/e2vid_color_source/intensity.npz"
        (
            cd "$deps/rpg_e2vid"
            python -u -m scripts.precompute_e2vid "$EPF_ASSETS/e2vid/E2VID_lightweight.pth.tar" \
                "$repo/results/render_source_color/comparison.json" "$EPF_DSEC" "$run/dsec_temporal_cameras" \
                /data/userwj/datasets/EventScape "$run/eventscape_rgbd_cameras" "$intensity"
        )
        source_color=(--event-source-intensity "$intensity")
        ;;
    e2vid-detail)
        out="$run/render_e2vid_detail"
        intensity="$run/e2vid_color_source/intensity.npz"
        source_color=(--event-source-intensity "$intensity" --event-detail-control)
        ;;
    e2vid-history)
        history="${2:?specify the number of preceding packets}"
        out="$run/render_e2vid_history_$history"
        intensity="$run/e2vid_history_source/$history/intensity.npz"
        if [[ ! -f "$intensity" ]]; then
            (
                cd "$deps/rpg_e2vid"
                python -u -m scripts.precompute_e2vid "$EPF_ASSETS/e2vid/E2VID_lightweight.pth.tar" \
                    "$repo/results/render_source_color/comparison.json" "$EPF_DSEC" "$run/dsec_temporal_cameras" \
                    /data/userwj/datasets/EventScape "$run/eventscape_rgbd_cameras" "$intensity" \
                    --history-packets "$history"
            )
        fi
        source_color=(--event-source-intensity "$intensity" --event-detail-control)
        ;;
    *) exit 2 ;;
esac
python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
    "$backup/event_dvlt_realm_20k.pt" "$out" \
    --eventscape-root /data/userwj/datasets/EventScape \
    --eventscape-cameras "$run/eventscape_rgbd_cameras" \
    --dsec-temporal-cameras "$run/dsec_temporal_cameras" \
    --geometry predicted --known-source-intrinsics --target-offset 4 --head octree_pixel_visibility_only \
    --init-head "$backup/octree_visibility_12k.pt" --steps 0 --seed 11 --lpips \
    --render-attribute-controls --test-limit 12 "${source_color[@]}"
