#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
base="$run/weight_backups/2026-12-02_photometric_sweep"
old="$run/weight_backups/2026-12-03_gaussian_adapters/subpixel"
arm=${1:?initial or frozen}
phase=${2:?smoke or validation}
gpu=${3:?GPU 0 or 1}
case "$gpu" in 0|1) export CUDA_VISIBLE_DEVICES="$gpu";; *) exit 2;; esac
case "$phase" in smoke) limit=2; extra=(--per-sequence 1 --sequences zurich_city_01_a);;
    validation) limit=144; extra=(--sequences zurich_city_01_{a,b,c,d,e,f});;
    *) exit 2;; esac
[[ "$arm" == initial || "$arm" == frozen ]] || exit 2
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
out="$run/surface_subpixel_1204/${arm}_$phase"
mkdir -p "$out"
exec 9>"$run/epf-gpu$gpu-surface-smoke.lock"
flock 9
test "$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 32768
sha256sum -c "$base/input_sha256.txt"
head=octree_pixel_visibility_surface_subpixel
init="$base/octree_visibility_12k.pt"
if [[ "$arm" == frozen ]]; then
    (cd "$old" && sha256sum -c SHA256SUMS)
    init="$out/surface.pt"
    python - "$old/step_012000.pt" "$init" "$head" <<'PY'
import sys, torch
source, target, head = sys.argv[1:]
state = torch.load(source, map_location='cpu', weights_only=True)
assert state['head'] == 'octree_pixel_visibility_subpixel' and state['step'] == 12000
torch.save(dict(state, head=head), target)
copy = torch.load(target, map_location='cpu', weights_only=True)
assert copy['model'].keys() == state['model'].keys()
assert all(torch.equal(value, copy['model'][k]) for k, value in state['model'].items())
PY
    sha256sum "$old/step_012000.pt" "$init" > "$out/weights.sha256"
fi
python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
    "$base/event_dvlt_realm_20k.pt" "$out/short" --eventscape-root /data/userwj/datasets/EventScape \
    --eventscape-cameras "$run/eventscape_rgbd_cameras" --dsec-temporal-cameras "$run/dsec_temporal_cameras" \
    --geometry predicted --known-source-intrinsics --target-offset 4 --head "$head" \
    --init-head "$init" --seed 11 --lpips --validation-only --steps 0 --val-limit "$limit"
if [[ "$arm" == frozen ]]; then
    python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
        "$deps/fast-feature-fields" "$init" "$out/wide_validation.json" --assets "$EPF_ASSETS" \
        --report-source-geometry "${extra[@]}" --preview "$out/wide_validation.png"
fi
