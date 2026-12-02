#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh

case "${1:?Choose depth or depth_pose}" in
    depth) export CUDA_VISIBLE_DEVICES=0 ;;
    depth_pose) export CUDA_VISIBLE_DEVICES=1 ;;
    *) exit 2 ;;
esac
arm="$1"
run=/data/userwj/epf-runs
backup="$run/weight_backups/2026-12-02_photometric_sweep"
out="$run/warm_geometry_refinement_20261202"
mkdir -p "$out"
sha256sum -c "$backup/input_sha256.txt"
exec 9>"$run/epf-gpu$CUDA_VISIBLE_DEVICES.lock"
flock 9

common=(--eventscape --init-geometry "$backup/event_dvlt_realm_20k.pt" --supervised-depth
    --distill-weight .25 --step-gating saag --refine-geometry "$arm" --max-views 12 --seed 10)
dataset=/data/userwj/datasets/EventScape
python -u train_dsec.py "$dataset" "$EPF_ASSETS" "$out/${arm}_smoke" "${common[@]}" \
    --max-steps 4 --snapshot-every 4 --val-limit 2 > "$out/${arm}_smoke.log" 2>&1
python -u train_dsec.py "$dataset" "$EPF_ASSETS" "$out/$arm" "${common[@]}" \
    --max-steps 2000 --snapshot-every 500 --val-limit 32 > "$out/$arm.log" 2>&1

stash="$run/weight_backups/2026-12-02_warm_geometry/$arm"
mkdir -p "$stash"
cp --reflink=auto "$out/$arm/config.json" "$out/$arm"/step_*.pt "$stash/"
(cd "$stash" && sha256sum config.json step_*.pt > SHA256SUMS && sha256sum -c SHA256SUMS)
