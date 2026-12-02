#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
stash="$run/weight_backups/2026-12-02_geometry_interpolation"
out="$run/warm_geometry_interpolation_20261202"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
mode="${1:?Specify prepare, 0, 1, wide0, or wide1}"
case "$mode" in
  prepare)
    original="$run/weight_backups/2026-12-02_photometric_sweep"
    parent="$run/weight_backups/2026-12-02_warm_geometry/depth_pose"
    (cd "$parent" && sha256sum -c SHA256SUMS)
    sha256sum -c "$original/input_sha256.txt"
    python scripts/prepare_geometry_interpolation.py "$original/event_dvlt_realm_20k.pt" \
      "$parent/step_002000.pt" "$original/octree_visibility_12k.pt" "$stash"
    exit ;;
  0) export CUDA_VISIBLE_DEVICES=0; arms=(original blend250 refined) ;;
  1) export CUDA_VISIBLE_DEVICES=1; arms=(blend125 blend500) ;;
  wide0) export CUDA_VISIBLE_DEVICES=0; arms=(blend250) ;;
  wide1) export CUDA_VISIBLE_DEVICES=1; arms=(blend125 blend500) ;;
  *) exit 2 ;;
esac
mkdir -p "$out"
test -s "$stash/weights.json"
exec 9>"$run/epf-gpu$CUDA_VISIBLE_DEVICES.lock"
flock 9
common=(--eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$run/eventscape_rgbd_cameras"
        --dsec-temporal-cameras "$run/dsec_temporal_cameras" --geometry predicted --known-source-intrinsics
        --target-offset 4 --head octree_pixel_visibility_only --seed 11 --lpips --validation-only --steps 0)
for arm in "${arms[@]}"; do
  if [[ "$mode" == wide* ]]; then
    test -s "$out/$arm/val_000000.json"
    python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
      "$deps/fast-feature-fields" "$stash/$arm/scene.pt" "$out/$arm/wide_validation.json" \
      --assets "$EPF_ASSETS" --sequences zurich_city_01_{a,b,c,d,e,f} > "$out/$arm/wide.log" 2>&1
  else
    python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
      "$stash/$arm/geometry.pt" "$out/$arm" "${common[@]}" --init-head "$stash/$arm/scene.pt" \
      --val-limit 144 > "$out/$arm.log" 2>&1
  fi
done
