#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
arm="${1:?Specify short or varying}"
phase="${2:?Specify smoke or train}"
device="${3:?Specify physical GPU 0 or 1}"
case "$arm" in short|varying) ;; *) exit 2 ;; esac
case "$device" in 0|1) export CUDA_VISIBLE_DEVICES="$device" ;; *) exit 2 ;; esac

run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
base="$run/weight_backups/2026-12-02_photometric_sweep"
out="${4:-$run/span_training_20261204}"
folder="$out/${arm}_$phase"
manifest="$out/dsec_train.json"
dsec="$run/dsec_temporal_cameras"
eventscape="$run/eventscape_rgbd_cameras"
lock="$run/epf-gpu$device.lock"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"

case "$phase" in
    smoke)
        steps=24; printf -v step '%06d' "$steps"; limit=2; save=24
        wide=(--sequences zurich_city_01_a --per-sequence 1)
        if [[ "${EPF_SPAN_SMOKE_SHARE:-0}" == 1 ]]; then
            available=$(nvidia-smi --id="$device" --query-gpu=memory.free --format=csv,noheader,nounits)
            (( available >= 16000 ))
            lock="$run/epf-gpu$device-span-smoke.lock"
        fi
        ;;
    train)
        steps=12000; printf -v step '%06d' "$steps"; limit=144; save=4000
        wide=(--sequences zurich_city_01_{a,b,c,d,e,f})
        test -s "$out/smoke_audit.json"
        python - "$out/smoke_audit.json" "$manifest" <<'PY'
import hashlib
import json
import sys
from pathlib import Path
assert json.loads(Path(sys.argv[1]).read_bytes())['manifest_sha256'] == hashlib.sha256(
    Path(sys.argv[2]).read_bytes()).hexdigest()
PY
        ;;
    *) exit 2 ;;
esac
test -s "$manifest"
exec 9>"$lock"
flock 9
sha256sum -c "$base/input_sha256.txt"
sha256sum "$manifest" "$dsec"/{train,val}.json "$eventscape"/{train,val}.json > "$folder.cameras.sha256"
git rev-parse HEAD > "$folder.revision"
time python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
    "$base/event_dvlt_realm_20k.pt" "$folder" --eventscape-root /data/userwj/datasets/EventScape \
    --eventscape-cameras "$eventscape" --dsec-temporal-cameras "$dsec" --geometry predicted \
    --known-source-intrinsics --target-offset 4 --head octree_pixel_visibility_feature_readout \
    --init-head "$base/octree_visibility_12k.pt" --seed 11 --lpips --lr 1e-4 --validation-only \
    --report-source-depth --feature-readout-only --dsec-span-training "$manifest" --dsec-span-sources "$arm" \
    --steps "$steps" --val-limit "$limit" --save-every "$save"
if [[ ! -s "$folder/wide_$phase.json" ]]; then
    python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" "$deps/fast-feature-fields" \
        "$folder/step_$step.pt" "$folder/wide_$phase.json" --assets "$EPF_ASSETS" --report-source-geometry \
        --preview "$folder/wide_$phase.png" "${wide[@]}"
fi
if [[ "$phase" == train ]]; then
    stash="$run/weight_backups/2026-12-04_span_features/$arm"
    mkdir -p "$stash"
    cp --reflink=auto "$folder/config.json" "$folder"/step_*.pt "$stash/"
    (cd "$stash" && sha256sum config.json step_*.pt > SHA256SUMS && sha256sum -c SHA256SUMS)
fi
