#!/usr/bin/env bash
# Run the DSEC metric calibration experiment on GPU 1.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
export CUDA_VISIBLE_DEVICES=1
deps=/data/userwj/projects/epf-deps
run=/data/userwj/epf-runs
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps:$deps/kiss-icp-1.3.0"
weights="$run/visibility_fusion/visibility/step_012000.pt"
odometry=/data/userwj/datasets/DSEC/odometry
out="$run/dsec_metric_readout"
case "${1:-full}" in
    smoke)
        out="${out}_smoke"
        drives=(zurich_city_03)
        per_gap=2
        steps=20
        limits=(--sequences zurich_city_01_a --per-sequence 1)
        ;;
    pilot)
        out="${out}_pilot"
        drives=(zurich_city_03)
        per_gap=32
        steps=2000
        limits=()
        ;;
    full)
        drives=(zurich_city_03 zurich_city_05 zurich_city_06 zurich_city_07 zurich_city_08)
        per_gap=32
        steps=2000
        limits=()
        ;;
    *) exit 2 ;;
esac
mkdir -p "$out"
if [[ ! -s "$out/pairs.json" ]]; then
    python -u scripts/prepare_dsec_metric_pairs.py "$EPF_DSEC" "$odometry" scripts/dsec_full_split.json \
        "$out/pairs.json" --drives "${drives[@]}" --per-gap "$per_gap"
fi
exec 9>"$run/epf-gpu1.lock"
flock 9
if [[ ! -s "$out/features.json" ]]; then
    python -u train_dsec_metric_readout.py collect "$EPF_DSEC" "$EPF_ASSETS" "$out/pairs.json" "$weights" "$out/features.json"
fi
for arm in scale constant conditioned; do
    python -u train_dsec_metric_readout.py fit "$out/features.json" "$out/$arm.pt" --mode "$arm" --steps "$steps"
done
python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
    "$deps/fast-feature-fields" "$weights" "$out/dsec.json" --assets "$EPF_ASSETS" \
    --metric-readouts "$out/scale.pt" "$out/constant.pt" "$out/conditioned.pt" \
    --preview "$out/dsec.png" "${limits[@]}"
python scripts/summarize_dsec_metric_readout.py "$out" "$out/comparison.json"
