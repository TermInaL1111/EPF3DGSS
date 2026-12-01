#!/usr/bin/env bash
# Compare the same six DSEC event timestamps on GPU 1.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
export CUDA_VISIBLE_DEVICES=1
deps=/data/userwj/projects/epf-deps
run=/data/userwj/epf-runs
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps:$deps/kiss-icp-1.3.0"
out="$run/dsec_pose_chain"
mode="${1:-pose}"
if [[ "$mode" == strict ]]; then
    out="$run/dsec_pose_chain_strict"
    cohort=(--strict-holdout)
else
    cohort=()
fi
mkdir -p "$out"
if [[ ! -s "$out/cohort.json" ]]; then
    python -u scripts/prepare_dsec_pose_chain.py "$EPF_DSEC" /data/userwj/datasets/DSEC/odometry \
        "$run/dsec_wide_nvs/cameras.json" scripts/dsec_full_split.json "$out/cohort.json" "${cohort[@]}"
fi
exec 9>"$run/epf-gpu1.lock"
flock 9
weights="$run/visibility_fusion/visibility/step_012000.pt"
case "$mode" in
    pose)
        python -u evaluate_dsec_pose_chain.py "$EPF_DSEC" "$EPF_ASSETS" \
            "$weights" "$out/cohort.json" "$out/pose_chain.json"
        ;;
    nvs)
        speed="$run/dsec_metric_readout_pilot/constant.pt"
        python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
            "$deps/fast-feature-fields" "$weights" "$out/nvs_validation.json" --assets "$EPF_ASSETS" \
            --pose-chain "$out/pose_chain.json" --chain-speed "$speed" --preview "$out/nvs_validation.png"
        ;;
    strict)
        speed="$run/dsec_metric_readout_pilot/constant.pt"
        python -u evaluate_dsec_pose_chain.py "$EPF_DSEC" "$EPF_ASSETS" \
            "$weights" "$out/cohort.json" "$out/pose_chain.json"
        python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
            "$deps/fast-feature-fields" "$weights" "$out/nvs_strict.json" --assets "$EPF_ASSETS" \
            --pose-chain "$out/pose_chain.json" --chain-speed "$speed" --chain-split strict_holdout \
            --preview "$out/nvs_strict.png"
        ;;
    *) exit 2 ;;
esac
