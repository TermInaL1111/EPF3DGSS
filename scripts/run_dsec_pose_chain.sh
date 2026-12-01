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
mkdir -p "$out"
if [[ ! -s "$out/cohort.json" ]]; then
    python -u scripts/prepare_dsec_pose_chain.py "$EPF_DSEC" /data/userwj/datasets/DSEC/odometry \
        "$run/dsec_wide_nvs/cameras.json" scripts/dsec_full_split.json "$out/cohort.json"
fi
exec 9>"$run/epf-gpu1.lock"
flock 9
python -u evaluate_dsec_pose_chain.py "$EPF_DSEC" "$EPF_ASSETS" \
    "$run/visibility_fusion/visibility/step_012000.pt" "$out/cohort.json" "$out/pose_chain.json" "$@"
