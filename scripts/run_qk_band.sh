#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
band="${1:?Specify lowpass or highpass}"
phase="${2:?Specify smoke or train}"
device="${3:?Specify physical GPU 0 or 1}"
case "$band" in lowpass|highpass) ;; *) exit 2 ;; esac
case "$device" in 0|1) export CUDA_VISIBLE_DEVICES="$device" ;; *) exit 2 ;; esac
run=/data/userwj/epf-runs
backup="$run/weight_backups/2026-12-02_photometric_sweep"
out="${4:-$run/qk_band_20261203}"
dataset=/data/userwj/datasets/EventScape
mkdir -p "$out"
lock="$run/epf-gpu$device.lock"
case "$phase" in
    smoke)
        steps=24; save=24; val=2
        if [[ "${EPF_QK_SMOKE_SHARE:-0}" == 1 ]]; then
            free=$(nvidia-smi --id="$device" --query-gpu=memory.free --format=csv,noheader,nounits)
            (( free >= 28000 ))
            lock="$run/epf-gpu$device-qk-smoke.lock"
        fi
        ;;
    train)
        steps=12000; save=4000; val=32
        test -s "$out/smoke_audit.json"
        ;;
    *) exit 2 ;;
esac
exec 9>"$lock"
flock 9
sha256sum -c "$backup/input_sha256.txt"
directory="$out/${band}_$phase"
git rev-parse HEAD > "$directory.revision"
resume=()
if [[ "$phase" == train && -s "$directory/latest.pt" ]]; then
    resume=(--resume)
fi
time python -u train_dsec.py "$dataset" "$EPF_ASSETS" "$directory" --eventscape \
    --init-geometry "$backup/event_dvlt_realm_20k.pt" --supervised-depth --distill-weight .25 \
    --step-gating saag --refine-geometry depth_pose --max-views 12 --seed 10 --qk-band "$band" \
    --max-steps "$steps" --snapshot-every "$save" --val-limit "$val" "${resume[@]}"
if [[ "$phase" == train ]]; then
    stash="$run/weight_backups/2026-12-03_qk_band/$band"
    mkdir -p "$stash"
    cp --reflink=auto "$directory/config.json" "$directory"/step_*.pt "$stash/"
    (cd "$stash" && sha256sum config.json step_*.pt > SHA256SUMS && sha256sum -c SHA256SUMS)
fi
