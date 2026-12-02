#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
export CUDA_VISIBLE_DEVICES=0
run=/data/userwj/epf-runs
out="$run/warm_geometry_refinement_20261202"
deps=/data/userwj/projects/epf-deps
base="$run/weight_backups/2026-12-02_photometric_sweep/octree_visibility_12k.pt"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
exec 9>"$run/epf-gpu0.lock"
flock 9
flock "$run/epf-gpu1.lock" true
a="$out/depth/latest.pt"
b="$out/depth_pose/latest.pt"
python - "$out" "$base" <<'PY'
import json
import sys
from pathlib import Path
import torch
from scripts.collect_motion_readout import digest
work, initial = map(Path, sys.argv[1:])
arms = ('depth', 'depth_pose')
def schedule(arm):
    rows = map(json.loads, (work / arm / 'train.jsonl').read_text().splitlines())
    return [(row['step'], row['sequence'], row['frames'], row['K']) for row in rows]
first, second = map(schedule, arms)
if first != second or [r[0] for r in first] != list(range(1, 2001)):
    raise ValueError('Incomplete or mismatched geometry training schedule')
base = torch.load(initial, map_location='cpu', weights_only=True)
report = {}
for arm in arms:
    directory = work / arm
    checkpoint = directory / 'latest.pt'
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if saved['step'] != 2000:
        raise ValueError(f'{arm}: wrong checkpoint')
    delta = saved['model']
    if not delta.keys() <= base['model'].keys():
        raise ValueError(f'{arm}: changed adapter set')
    scene = directory / 'frozen_scene.pt'
    torch.save(dict(base, model=base['model'] | delta), scene)
    report[arm] = dict(adapter_sha256=digest(checkpoint), scene_sha256=digest(scene))
(work / 'evaluation_weights.json').write_text(json.dumps(report, indent=2) + '\n')
PY
events=/data/userwj/datasets/EventScape
f3="$deps/fast-feature-fields"
flight="$EPF_MVSEC/indoor_flying"
calib="$flight/calibration/camchain-imucam-indoor_flying.yaml"
python -u evaluate_dsec_temporal_geometry.py "$EPF_DSEC" "$EPF_ASSETS" "$run/dsec_temporal_geometry_clips.json" \
    "$f3" "$out/dsec_geometry.json" "$a" "$b" --matched-depth-study \
    --lidar-reference "$run/dsec_temporal_geometry_lidar.json"
python -u evaluate_eventscape_geometry.py "$events/Town05_test.zip" "$EPF_ASSETS" \
    "$run/eventscape_rgbd_cameras/geometry_test.json" "$a" "$b" "$out/eventscape_geometry.json" --matched-depth-study
for arm in depth depth_pose; do
    path="$out/$arm"
    python -u evaluate_mvsec_geometry.py "$flight" "$calib" "$EPF_ASSETS" "$f3" "$path/latest.pt" \
        "$path/mvsec_geometry.json" --full-fov --count 24
    python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$f3" "$path/latest.pt" "$path/render" \
        --eventscape-root "$events" --eventscape-cameras "$run/eventscape_rgbd_cameras" \
        --dsec-temporal-cameras "$run/dsec_temporal_cameras" --head octree_pixel_visibility_only \
        --geometry predicted --known-source-intrinsics --target-offset 4 --steps 0 \
        --init-head "$path/frozen_scene.pt" --lpips --seed 11
    python -u dvlt_real_transfer.py "$flight" "$calib" "$EPF_ASSETS" "$path/frozen_scene.pt" "$f3" \
        "$EPF_ASSETS/f3.pth" "$path/mvsec_nvs.json" --known-source-intrinsics --lpips
done
