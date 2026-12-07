#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
root=/data/userwj/epf-runs/nvs_504_1207
case "${1:-}" in
    pyramid)
        work="$root/pyramid"
        arms=(fixed dynamic)
        units=(epf-1207-pyramid-fixed-train.service epf-1207-pyramid-dynamic-train.service)
        audit=scripts/audit_nvs_504_pyramid.py
        launch=scripts/run_nvs_504_pyramid.sh
        validation="$work/validation_audit.json"
        ;;
    rgb)
        work="$root/rgb_objective"
        arms=(224 504)
        units=(epf-1207-rgb-224.service epf-1207-rgb-504.service)
        audit=scripts/audit_nvs_504_rgb_objective.py
        launch=scripts/run_nvs_504_rgb_objective.sh
        validation="$work/validation.json"
        ;;
    *) exit 2;;
esac
while systemctl --user is-active --quiet "${units[@]}"; do sleep 180; done
python "$audit" train > "$validation.tmp"
mv "$validation.tmp" "$validation"
bash "$launch" "${arms[0]}" holdout &
first=$!
bash "$launch" "${arms[1]}" holdout &
second=$!
wait "$first"
wait "$second"
python "$audit" holdout > "$work/holdout_audit.tmp"
mv "$work/holdout_audit.tmp" "$work/holdout_audit.json"
