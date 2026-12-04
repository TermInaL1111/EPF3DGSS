#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
arm="${1:?Specify original, short or varying}"
gpu="${2:?Specify physical GPU 0 or 1}"
case "$arm" in original|short|varying) ;; *) exit 2 ;; esac
case "$gpu" in 0|1) export CUDA_VISIBLE_DEVICES="$gpu" ;; *) exit 2 ;; esac
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
base="$run/weight_backups/2026-12-02_photometric_sweep"
work="${3:-$run/span_training_20261204}"
out="$work/${arm}_holdout"
head=octree_pixel_visibility_only
weights="$base/octree_visibility_12k.pt"
python - "$work/selection.json" "$arm" <<'PY'
import json
from pathlib import Path
import sys

selection = json.loads(Path(sys.argv[1]).read_bytes())
eligible = {
    'short': selection['selection']['short']['selected'],
    'varying': selection['varying_selected'],
}
method = sys.argv[2]
sys.exit(not (any(eligible.values()) if method == 'original' else eligible[method]))
PY
if [[ "$arm" != original ]]; then
    head=octree_pixel_visibility_feature_readout
    weights="$work/${arm}_train/step_012000.pt"
    (cd "$run/weight_backups/2026-12-04_span_features/$arm" && sha256sum -c SHA256SUMS)
fi
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
exec 9>"$run/epf-gpu$gpu.lock"
flock 9
sha256sum -c "$base/input_sha256.txt"
python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
    "$base/event_dvlt_realm_20k.pt" "$out" --eventscape-root /data/userwj/datasets/EventScape \
    --eventscape-cameras "$run/eventscape_rgbd_cameras" --dsec-temporal-cameras "$run/dsec_temporal_cameras" \
    --geometry predicted --known-source-intrinsics --target-offset 4 --head "$head" --init-head "$weights" \
    --seed 11 --lpips --report-source-depth --steps 0
if [[ ! -s "$out/wide.json" ]]; then
    python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
        "$deps/fast-feature-fields" "$weights" "$out/wide.json" --assets "$EPF_ASSETS" \
        --report-source-geometry --sequences thun_00_a --preview "$out/wide.png"
fi
