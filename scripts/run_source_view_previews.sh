#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
export CUDA_VISIBLE_DEVICES=1
deps=/data/userwj/projects/epf-deps
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
run=/data/userwj/epf-runs/source_view_supervision
flight="$EPF_MVSEC/indoor_flying"
arms=(target source)
plot_args=()
output="$run/source_view_comparison.png"
if [[ "${1:-}" == --rgb-teacher ]]; then
    arms=(source rgb_teacher)
    plot_args=(--rgb-teacher)
    output="$run/rgb_teacher_comparison.png"
fi
for arm in "${arms[@]}"; do
    out="$run/${arm}_12000"
    if [[ -s "$out/mvsec_preview.json" && -d "$out/mvsec_preview" ]]; then
        continue
    fi
    python -u dvlt_real_transfer.py "$flight" "$flight/calibration/camchain-imucam-indoor_flying.yaml" \
        "$EPF_ASSETS" "$out/latest.pt" "$deps/fast-feature-fields" "$EPF_ASSETS/f3.pth" \
        "$out/mvsec_preview.json" --known-source-intrinsics --calibrated-source-control \
        --preview-dir "$out/mvsec_preview"
done
MPLBACKEND=Agg python scripts/plot_source_view_supervision.py "$run" "$output" "${plot_args[@]}"
