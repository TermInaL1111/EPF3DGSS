#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
export CUDA_VISIBLE_DEVICES=1
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
backup="$run/weight_backups/2026-12-02_photometric_sweep"
out="$run/event_fpa_color_20261202"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
mkdir -p "$out"
sha256sum -c "$backup/input_sha256.txt"
exec 9>"$run/epf-gpu1.lock"
flock 9
common=("$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" "$backup/event_dvlt_realm_20k.pt"
        --eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$run/eventscape_rgbd_cameras"
        --dsec-temporal-cameras "$run/dsec_temporal_cameras" --geometry predicted --known-source-intrinsics
        --target-offset 4 --head octree_pixel_visibility_fpa --init-head "$backup/octree_visibility_12k.pt"
        --seed 11 --lpips --lr 1e-4 --validation-only --color-head-only)
python -u train_dsec_gaussians.py "${common[@]}" "$out/smoke" --steps 2 --val-limit 2 > "$out/smoke.log" 2>&1
python -u train_dsec_gaussians.py "${common[@]}" "$out/fpa" --steps 2000 --val-limit 144 --save-every 1000 \
    > "$out/fpa.log" 2>&1
stash="$run/weight_backups/2026-12-02_event_fpa"
mkdir -p "$stash"
cp --reflink=auto "$out/fpa/config.json" "$out/fpa"/step_*.pt "$stash/"
(cd "$stash" && sha256sum config.json step_*.pt > SHA256SUMS && sha256sum -c SHA256SUMS)
