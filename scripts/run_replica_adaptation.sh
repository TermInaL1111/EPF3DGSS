#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
arm="${1:?Specify color, gaussian or contrast}"
phase="${2:?Specify smoke or train}"
gpu="${3:?Specify GPU 0 or 1}"
case "$arm" in color|gaussian|contrast) ;; *) exit 2 ;; esac
case "$gpu" in 0|1) export CUDA_VISIBLE_DEVICES="$gpu" ;; *) exit 2 ;; esac
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
data=/data/userwj/datasets/event_replica
configs="$deps/IncEventGS/configs/SimuEvent"
base="$run/weight_backups/2026-12-02_photometric_sweep/octree_visibility_12k.pt"
work="$run/replica_adaptation_20261204"
split=results/replica_epf/adaptation_split_1204.json
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
lock="$run/epf-gpu$gpu.lock"
case "$phase" in
  smoke)
    steps=24
    available=$(nvidia-smi --id="$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
    (( available >= 32000 ))
    lock="$run/epf-gpu$gpu-replica-adaptation-smoke.lock"
    ;;
  train) steps=12000; test -s "$work/${arm}_smoke/validation/step_000024/results.json" ;;
  *) exit 2 ;;
esac
exec 9>"$lock"
flock 9
out="$work/${arm}_$phase"
printf -v last 'step_%06d' "$steps"
if [[ ! -s "$out/$last.pt" ]]; then
    python -u scripts/train_replica_appearance.py "$arm" "$steps" "$data" "$configs" "$EPF_ASSETS" "$base" \
        "$split" "$out"
fi
if [[ "$phase" == smoke ]]; then
    snapshots=($last)
else
    snapshots=(step_004000 step_008000 step_012000)
fi
for snapshot in "${snapshots[@]}"; do
    if [[ ! -s "$out/validation/$snapshot/results.json" ]]; then
        python -u evaluate_replica_epf.py "$data/room0" "$configs/replica_room0.yaml" "$EPF_ASSETS" \
            "$out/$snapshot.pt" "$out/validation/$snapshot"
    fi
done
if [[ "$arm" == contrast ]]; then
    for snapshot in "${snapshots[@]}"; do
        if [[ ! -s "$out/zero/$snapshot/results.json" ]]; then
            python -u evaluate_replica_epf.py "$data/room0" "$configs/replica_room0.yaml" "$EPF_ASSETS" \
                "$out/$snapshot.pt" "$out/zero/$snapshot" --zero-events
        fi
    done
    audit_phase=select
    [[ "$phase" != smoke ]] || audit_phase=smoke
    python scripts/audit_replica_adaptation.py "$audit_phase" "$out" "$split" "$out/validation_audit.json"
    exit 0
fi
if [[ "$phase" == train ]]; then
    summary="$out/selection.json"
    python scripts/audit_replica_adaptation.py select "$out" "$split" "$summary"
    selected=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["selected"] or "")' "$summary")
    if [[ -n "$selected" ]]; then
        for mode in real zero; do
            input=()
            [[ "$mode" != zero ]] || input=(--zero-events)
            for item in original selected; do
                weights="$base"
                [[ "$item" != selected ]] || weights="$out/$selected.pt"
                if [[ ! -s "$out/test/$item/$mode/results.json" ]]; then
                    python -u evaluate_replica_epf.py "$data/room2" "$configs/replica_room2.yaml" "$EPF_ASSETS" \
                        "$weights" "$out/test/$item/$mode" "${input[@]}"
                fi
            done
        done
        python scripts/audit_replica_adaptation.py test "$out" "$split" "$out/test.json"
    fi
fi
