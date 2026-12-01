#!/usr/bin/env bash
# A frozen-decoder, matched-label teacher ablation with two GPU 1 slots.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
export CUDA_VISIBLE_DEVICES=1
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
eventscape=/data/userwj/datasets/EventScape
out="$run/matched_depth_teacher"
case "${1:-full}" in
    smoke) out="${out}_smoke"; steps=4; snapshot=4; val=4; limit=(--limit 1); mvsec_count=1; verify=() ;;
    full) steps=2000; snapshot=500; val=32; limit=(); mvsec_count=24; verify=(--full-cohort) ;;
    *) exit 2 ;;
esac
mkdir -p "$out"
train() {
    local arm="$1" weight="$2"
    exec 8>"$run/epf-gpu1-${arm}.lock"
    flock 8
    local resume=()
    if [[ -s "$out/$arm/latest.pt" ]]; then
        resume=(--resume)
    fi
    python -u train_dsec.py "$eventscape" "$EPF_ASSETS" "$out/$arm" --eventscape \
        --supervised-depth --distill-weight "$weight" --step-gating saag --realm --realm-progress-epochs 30 \
        --max-steps "$steps" --max-views 6 --val-limit "$val" --snapshot-every "$snapshot" "${resume[@]}"
}
train depth_supervised 0 > "$out/depth_supervised.log" 2>&1 &
without=$!
train depth_with_rgb_teacher 1 > "$out/depth_with_rgb_teacher.log" 2>&1 &
with=$!
failed=0
wait "$without" || failed=1
wait "$with" || failed=1
if (( failed )); then
    echo "One or both adaptation arms failed in $out"
    exit 1
fi
python scripts/verify_matched_teacher_study.py "$out" > "$out/training_verification.json"

a="$out/depth_supervised/latest.pt"
b="$out/depth_with_rgb_teacher/latest.pt"
f3="$deps/fast-feature-fields"
exec 9>"$run/epf-gpu1.lock"
flock 9
python -u evaluate_dsec_temporal_geometry.py "$EPF_DSEC" "$EPF_ASSETS" "$run/dsec_temporal_geometry_clips.json" \
    "$f3" "$out/dsec_geometry.json" "$a" "$b" --matched-depth-study \
    --lidar-reference "$run/dsec_temporal_geometry_lidar.json" "${limit[@]}"
python -u evaluate_eventscape_geometry.py "$eventscape/Town05_test.zip" "$EPF_ASSETS" \
    "$run/eventscape_rgbd_cameras/geometry_test.json" "$a" "$b" "$out/eventscape_geometry.json" \
    --matched-depth-study "${limit[@]}"
flight="$EPF_MVSEC/indoor_flying"
for arm in depth_supervised depth_with_rgb_teacher; do
    python -u evaluate_mvsec_geometry.py "$flight" "$flight/calibration/camchain-imucam-indoor_flying.yaml" \
        "$EPF_ASSETS" "$f3" "$out/$arm/latest.pt" "$out/mvsec_${arm}.json" --full-fov --count "$mvsec_count"
done
python scripts/verify_matched_teacher_study.py "$out" --evaluated "${verify[@]}" > "$out/comparison.json"
if [[ "${1:-full}" == full ]]; then
    backup="$run/weight_backups/2026-12-02_matched_teacher"
    mkdir -p "$backup"
    cp --reflink=auto "$out/training_verification.json" "$backup/"
    for arm in depth_supervised depth_with_rgb_teacher; do
        mkdir -p "$backup/$arm"
        cp --reflink=auto "$out/$arm/config.json" "$out/$arm"/step_*.pt "$backup/$arm/"
        (cd "$backup/$arm" && sha256sum config.json step_*.pt > SHA256SUMS && sha256sum -c SHA256SUMS)
    done
fi
