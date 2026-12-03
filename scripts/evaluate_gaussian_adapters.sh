#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
base="$run/weight_backups/2026-12-02_photometric_sweep"
out="${1:-$run/gaussian_adapters_20261203}"
cameras="$run/dsec_wide_nvs/cameras.json"
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
for arm in control subpixel multiscale; do
    test -s "$out/${arm}_train/val_012000.json"
    stash="$run/weight_backups/2026-12-03_gaussian_adapters/$arm"
    (cd "$stash" && sha256sum -c SHA256SUMS)
done
python scripts/summarize_gaussian_adapters.py "$out" results --smoke
exec 9>"$run/epf-gpu0.lock"
flock 9
for arm in control subpixel multiscale; do
    folder="$out/${arm}_train"
    [[ -s "$folder/wide_validation.json" ]] && continue
    python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$cameras" \
        "$deps/fast-feature-fields" "$folder/step_012000.pt" "$folder/wide_validation.json" \
        --assets "$EPF_ASSETS" --sequences zurich_city_01_{a,b,c,d,e,f} --preview "$folder/wide_validation.png"
done
if [[ ! -s "$out/selection.json" ]]; then
    python scripts/summarize_gaussian_adapters.py "$out" results --out "$out/selection.json"
fi
winner=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"] or "")' "$out/selection.json")
if [[ -z "$winner" ]]; then
    exit 0
fi
for arm in control "$winner"; do
    folder="$out/${arm}_train"
    head=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["head"])' "$folder/config.json")
    python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
        "$base/event_dvlt_realm_20k.pt" "$out/${arm}_holdout" --eventscape-root /data/userwj/datasets/EventScape \
        --eventscape-cameras "$run/eventscape_rgbd_cameras" --dsec-temporal-cameras "$run/dsec_temporal_cameras" \
        --geometry predicted --known-source-intrinsics --target-offset 4 --head "$head" \
        --init-head "$folder/step_012000.pt" --seed 11 --lpips --steps 0
    [[ -s "$folder/wide_holdout.json" ]] && continue
    python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$cameras" \
        "$deps/fast-feature-fields" "$folder/step_012000.pt" "$folder/wide_holdout.json" \
        --assets "$EPF_ASSETS" --sequences thun_00_a --preview "$folder/wide_holdout.png"
done
if [[ ! -s "$out/holdout.json" ]]; then
    python scripts/summarize_gaussian_adapters.py "$out" results --holdout --out "$out/holdout.json"
fi
