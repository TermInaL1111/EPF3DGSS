#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
arm="${1:?Specify original, query or aligned}"
device="${2:?Specify physical GPU 0 or 1}"
case "$arm" in original|query|aligned) ;; *) exit 2 ;; esac
case "$device" in 0|1) export CUDA_VISIBLE_DEVICES="$device" ;; *) exit 2 ;; esac
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
base="$run/weight_backups/2026-12-02_photometric_sweep"
work="${3:-$run/source_raster_color_20261204}"
out="$work/${arm}_holdout"
head=octree_pixel_visibility_only
weights="$base/octree_visibility_12k.pt"
if [[ "$arm" != original ]]; then
    head=octree_pixel_visibility_source_raster
    weights="$work/${arm}_train/step_012000.pt"
fi
python - "$work/selection.json" "$arm" "$weights" <<'PY'
from hashlib import file_digest
import json
from pathlib import Path
import sys

path, arm, weights = sys.argv[1:]
report = json.loads(Path(path).read_bytes())
selected = {name for name, row in report['gates'].items() if row['selected']}
if not (bool(selected) if arm == 'original' else arm in selected):
    sys.exit('The locked validation gate did not select this arm')
audits = report['audits']
expected = audits['query']['original'] if arm == 'original' else audits[arm]['weights']['12000']
with Path(weights).open('rb') as stream:
    if file_digest(stream, 'sha256').hexdigest() != expected:
        sys.exit('The checkpoint differs from the validated snapshot')
PY
exec 9>"$run/epf-gpu$device.lock"
flock 9
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
sha256sum -c "$base/input_sha256.txt"
arguments=(
    "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields"
    "$base/event_dvlt_realm_20k.pt" "$out" --eventscape-root /data/userwj/datasets/EventScape
    --eventscape-cameras "$run/eventscape_rgbd_cameras" --dsec-temporal-cameras "$run/dsec_temporal_cameras"
    --geometry predicted --known-source-intrinsics --target-offset 4 --head "$head"
    --init-head "$weights" --seed 11 --lpips --report-source-depth --steps 0
)
python -u train_dsec_gaussians.py "${arguments[@]}"
if [[ ! -s "$out/wide.json" ]]; then
    wide=(
        epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" "$deps/fast-feature-fields"
        "$weights" "$out/wide.json" --assets "$EPF_ASSETS" --report-source-geometry
        --preview "$out/wide.png" --sequences thun_00_a
    )
    python -u evaluate_dsec_wide_nvs.py "${wide[@]}"
fi
