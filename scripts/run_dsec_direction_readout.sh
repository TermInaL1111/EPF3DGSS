#!/usr/bin/env bash
# Evaluate direction supervision on the predefined DSEC validation sequences.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
export CUDA_VISIBLE_DEVICES=1
deps=/data/userwj/projects/epf-deps
run=/data/userwj/epf-runs
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
pilot="$run/dsec_metric_readout_pilot"
out="$run/dsec_direction_readout_val"
weights="$run/visibility_fusion/visibility/step_012000.pt"
mkdir -p "$out"
cp "$pilot"/{pairs.json,features.json,constant.jsonl} "$out/"
for arm in anchor adaptive; do
    python -u train_dsec_metric_readout.py fit "$out/features.json" "$out/$arm.pt" --mode "$arm" --steps 2000
done
mapfile -t validation < <(python -c 'import json; print("\n".join(json.load(open("scripts/dsec_full_split.json"))["val"]))')
(( ${#validation[@]} > 0 ))
exec 9>"$run/epf-gpu1.lock"
flock 9
python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
    "$deps/fast-feature-fields" "$weights" "$out/dsec.json" --assets "$EPF_ASSETS" \
    --direction-readouts "$out/anchor.pt" "$out/adaptive.pt" "$pilot/constant.pt" \
    --preview "$out/dsec.png" --sequences "${validation[@]}"
python scripts/summarize_dsec_metric_readout.py "$out" "$out/comparison.json" --direction
