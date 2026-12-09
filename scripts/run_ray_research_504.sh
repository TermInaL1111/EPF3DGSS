#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
study=${1:?queries or feedback}
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
work="$run/ray_research_504_1209"
base="$run/ray_heads_1208/supervised_train/step_012000.pt"
geometry="$run/eventscape_realm_20k/geometry/latest.pt"
case "$study" in
    queries) gpu=0 ;;
    feedback) gpu=1 ;;
    *) exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
mkdir -p "$work"
exec 9>"$run/epf-gpu$gpu.lock"
flock 9
sha256sum "$base" "$geometry" "$run/dsec_temporal_cameras/"{train,val}.json \
    "$run/eventscape_rgbd_cameras/"{train,val}.json > "$work/$study.inputs.sha256"
fit() {
    local path=$1 head=$2 checkpoint=$3
    shift 3
    python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" "$geometry" "$path" \
        --eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$run/eventscape_rgbd_cameras" \
        --dsec-temporal-cameras "$run/dsec_temporal_cameras" --geometry predicted --known-source-intrinsics \
        --head "$head" --init-head "$checkpoint" --target-offset 4 --image-size 504 --seed 11 --lpips \
        --lr 0.0001 --validation-only --report-source-depth "$@"
}

wide() {
    local folder=$1
    if [[ ! -s "$folder/wide.json" ]]; then
        python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
            "$deps/fast-feature-fields" "$folder/step_012000.pt" "$folder/wide.json" --assets "$EPF_ASSETS" \
            --report-source-geometry --report-coverage --preview "$folder/wide.png" --sequences zurich_city_01_{a,b,c,d,e,f}
    fi
}

loss=(--mse-weight 1 --source-raster-weight .5 --ray-alpha-weight .02 --lpips-weight .1)
if [[ "$study" == queries ]]; then
    manifest=${2:?Provide the immutable paired query manifest}
    sha256sum "$manifest" >> "$work/$study.inputs.sha256"
    variants=(predicted_near reference_far predicted_far reference_near)
    for phase in smoke train; do
        for arm in "${variants[@]}"; do
            options=(--dsec-span-training "$manifest" --dsec-span-replace --dsec-span-sources varying
                     --dsec-span-queries "${arm##*_}")
            if [[ "$arm" == reference_* ]]; then options+=(--train-reference-gauge); fi
            if [[ "$phase" == smoke ]]; then
                fit "$work/${arm}_smoke" ray_joint "$base" --steps 24 --val-limit 4 "${loss[@]}" "${options[@]}"
                fit "$work/${arm}_reload" ray_joint "$work/${arm}_smoke/step_000024.pt" --steps 0 --val-limit 4
                python scripts/audit_ray_research_504.py reload "$work" "$arm"
            else
                fit "$work/${arm}_train" ray_joint "$base" --steps 12000 --save-every 4000 --val-limit 144 "${loss[@]}" "${options[@]}"
                wide "$work/${arm}_train"
            fi
        done
    done
else
    for phase in smoke train; do
        for arm in feedback spatial_control; do
            head=ray_joint_feedback_spatial
            if [[ "$arm" == feedback ]]; then head=ray_joint_feedback; fi
            if [[ "$phase" == smoke ]]; then
                fit "$work/${arm}_smoke" "$head" "$base" --steps 24 --val-limit 4 "${loss[@]}"
                fit "$work/${arm}_reload" "$head" "$work/${arm}_smoke/step_000024.pt" --steps 0 --val-limit 4
                python scripts/audit_ray_research_504.py reload "$work" "$arm"
            else
                fit "$work/${arm}_train" "$head" "$base" --steps 12000 --save-every 4000 --val-limit 144 "${loss[@]}"
                wide "$work/${arm}_train"
            fi
        done
    done
fi
python scripts/audit_ray_research_504.py "$study" "$work"
