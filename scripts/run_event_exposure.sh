#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
phase="${1:?Specify smoke, train or holdout}"
gpu="${2:?Specify physical GPU 0 or 1}"
case "$gpu" in 0|1) export CUDA_VISIBLE_DEVICES="$gpu" ;; *) exit 2 ;; esac
run=/data/userwj/epf-runs
work="${3:-$run/event_exposure_20261204}"
deps=/data/userwj/projects/epf-deps
base="$run/weight_backups/2026-12-02_photometric_sweep"
initial="$base/octree_visibility_12k.pt"
f3="$deps/fast-feature-fields"
cameras="$run/dsec_wide_nvs/cameras.json"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
mkdir -p "$work"
lock="$run/epf-gpu$gpu.lock"
if [[ "$phase" == smoke && "${EPF_EXPOSURE_SMOKE_SHARE:-0}" == 1 ]]; then
    available=$(nvidia-smi --id="$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
    (( available >= 24000 ))
    lock="$run/epf-gpu$gpu-exposure-smoke.lock"
fi
exec 9>"$lock"
flock 9
sha256sum -c "$base/input_sha256.txt"
common=("$EPF_DSEC" "$EPF_ASSETS" "$f3" "$base/event_dvlt_realm_20k.pt")
options=(--eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$run/eventscape_rgbd_cameras"
         --dsec-temporal-cameras "$run/dsec_temporal_cameras" --geometry predicted --known-source-intrinsics
         --target-offset 4 --head octree_pixel_visibility_only --seed 11 --lpips --report-source-depth)
wide() {
    local weights="$1" out="$2"
    shift 2
    if [[ ! -s "$out/wide.json" ]]; then
        python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$cameras" "$f3" "$weights" "$out/wide.json" \
            --assets "$EPF_ASSETS" --report-source-geometry --preview "$out/wide.png" "$@"
    fi
}
case "$phase" in
    smoke)
        python -u train_dsec_gaussians.py "${common[@]}" "$work/smoke" "${options[@]}" \
            --init-head "$initial" --exposure-only --validation-only --steps 24 --val-limit 2 --save-every 24 --lr 1e-4
        weights="$work/smoke/step_000024.pt"
        python -u train_dsec_gaussians.py "${common[@]}" "$work/reload" "${options[@]}" \
            --init-head "$weights" --validation-only --steps 0 --val-limit 2
        wide "$weights" "$work/smoke" --sequences zurich_city_01_a --per-sequence 1
        if [[ ! -s "$work/smoke_audit.json" ]]; then
            python scripts/summarize_event_exposure.py smoke "$work" results \
                "$run/gaussian_adapters_20261203/subpixel_smoke/train.jsonl" "$work/smoke_audit.json"
        fi
        ;;
    train)
        test -s "$work/smoke_audit.json"
        python -u train_dsec_gaussians.py "${common[@]}" "$work/train" "${options[@]}" \
            --init-head "$initial" --exposure-only --validation-only --steps 12000 --val-limit 144 \
            --save-every 4000 --lr 1e-4
        wide "$work/train/step_012000.pt" "$work/train" --sequences zurich_city_01_{a,b,c,d,e,f}
        stash="$run/weight_backups/2026-12-04_event_exposure"
        mkdir -p "$stash"
        cp --reflink=auto "$work/train/config.json" "$work/train"/step_*.pt "$stash/"
        (cd "$stash" && sha256sum config.json step_*.pt > SHA256SUMS && sha256sum -c SHA256SUMS)
        if [[ ! -s "$work/selection.json" ]]; then
            python scripts/summarize_event_exposure.py train "$work" results \
                "$run/gaussian_adapters_20261203/control_train/train.jsonl" "$work/selection.json"
        fi
        ;;
    holdout)
        python -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["selected"])' "$work/selection.json"
        for arm in original exposure; do
            weights="$initial"
            [[ "$arm" == original ]] || weights="$work/train/step_012000.pt"
            out="$work/${arm}_holdout"
            python -u train_dsec_gaussians.py "${common[@]}" "$out" "${options[@]}" \
                --init-head "$weights" --steps 0
            wide "$weights" "$out" --sequences thun_00_a
        done
        if [[ ! -s "$work/holdout.json" ]]; then
            python scripts/summarize_event_exposure.py holdout "$work" results \
                "$run/gaussian_adapters_20261203/control_train/train.jsonl" "$work/holdout.json"
        fi
        ;;
    *) exit 2 ;;
esac
