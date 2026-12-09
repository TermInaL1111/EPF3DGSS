#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
gpu=${1:-1}
case "$gpu" in 0|1) ;; *) exit 2 ;; esac
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
work="$run/ray_research_504_1209"
base="$run/ray_heads_1208/supervised_train/step_012000.pt"
geometry="$run/eventscape_realm_20k/geometry/latest.pt"
camera="$run/dsec_wide_nvs/cameras.json"
archive="$PWD/results/ray_research_504_1209/contrast"
export CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"

fit() {
    local folder=$1 weight=$2
    shift 2
    python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" "$geometry" "$folder" \
        --eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$run/eventscape_rgbd_cameras" \
        --dsec-temporal-cameras "$run/dsec_temporal_cameras" --geometry predicted --known-source-intrinsics \
        --head ray_joint --init-head "$weight" --target-offset 4 --image-size 504 --seed 11 --lpips \
        --lr 0.0001 --validation-only --report-source-depth "$@"
}

loss=(--mse-weight 1 --source-raster-weight .5 --ray-alpha-weight .02 --lpips-weight .1)
(
    exec 9>"$run/epf-gpu$gpu.lock"
    flock 9
    inputs="$work/contrast.inputs.sha256"
    if [[ -e "$inputs" ]]; then
        sha256sum --status -c "$inputs"
    else
        sha256sum "$base" "$geometry" "$camera" "$run/dsec_temporal_cameras/"{train,val}.json \
            "$run/eventscape_rgbd_cameras/"{train,val}.json > "$inputs.tmp"
        mv "$inputs.tmp" "$inputs"
    fi
    for mode in control normalized; do
        arm="contrast_$mode"
        fit "$work/${arm}_smoke" "$base" --steps 24 --val-limit 4 "${loss[@]}" --source-event-contrast "$mode"
        fit "$work/${arm}_reload" "$work/${arm}_smoke/step_000024.pt" --steps 0 --val-limit 4
        python scripts/audit_ray_research_504.py reload "$work" "$arm"
    done
    python - "$work" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
rows = [list(map(json.loads, (root / f'contrast_{mode}_smoke/train.jsonl').read_text().splitlines()))
        for mode in ('control', 'normalized')]
for first, second in zip(*rows, strict=True):
    assert all(first[key] == second[key] for key in ('step', 'sequence', 'frame', 'source_events',
                                                    'source_event_pixels', 'source_event_counts_sha256'))
assert any(a['loss'] != b['loss'] for a, b in zip(*rows, strict=True))
PY
    for mode in control normalized; do
        folder="$work/contrast_${mode}_train"
        fit "$folder" "$base" --steps 12000 --save-every 4000 --val-limit 144 "${loss[@]}" \
            --source-event-contrast "$mode" --save-query-rasters
        if [[ ! -s "$folder/wide.json" ]]; then
            python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$camera" "$deps/fast-feature-fields" \
                "$folder/step_012000.pt" "$folder/wide.json" --assets "$EPF_ASSETS" --report-source-geometry \
                --report-coverage --preview "$folder/wide.png" --sequences zurich_city_01_{a,b,c,d,e,f} \
                --save-query-rasters "$folder/rasters_wide"
        fi
    done
    python scripts/audit_ray_research_504.py contrast "$work"
)

sha256sum --status -c "$work/contrast.inputs.sha256"
if [[ -s "$archive/archive.sha256" ]]; then
    (cd "$archive"; sha256sum --status -c archive.sha256)
    exit
fi
stage=$(mktemp -d "$PWD/results/ray_research_504_1209/.contrast.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
install -m 644 "$work/contrast.json" "$stage/validation.json"
install -m 644 "$work/contrast.inputs.sha256" "$stage/inputs.sha256"
selected=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"] or "")' "$work/contrast.json")
if [[ -n "$selected" ]]; then
    cp "$work/contrast.inputs.sha256" "$work/$selected.inputs.sha256"
    source scripts/ray_holdout_common.sh
    holdout "$selected" "$gpu"
    CUDA_VISIBLE_DEVICES= python scripts/audit_nvs_holdout_rasters.py "$work" "$work" supervised "$selected" \
        --control-work "$run/ray_heads_1208" --in-place --cpu-perceptual > "$stage/holdout.json"
fi
python - "$work" "$stage" "$selected" <<'PY'
from pathlib import Path
import sys

from archive_nvs_504 import copy_run

work, output = map(Path, sys.argv[1:3])
for name in ('contrast_control', 'contrast_normalized'):
    for phase in ('smoke', 'reload', 'train'):
        copy_run(output, f'{name}_{phase}', work)
if sys.argv[3]:
    copy_run(output, f'{sys.argv[3]}_holdout', work)
PY
(cd "$stage"; find . -type f ! -name archive.sha256 -print0 | sort -z | xargs -0 sha256sum > archive.sha256)
mv -T "$stage" "$archive"
trap - EXIT
