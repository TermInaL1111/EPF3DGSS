#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
arm=${1:?short or visibility}
phase=${2:?smoke, train, replay, base224, base504, test, test224, scratch224 or scratch504}
gpu=${3:?GPU 0 or 1}
case "$gpu" in 0|1) export CUDA_VISIBLE_DEVICES="$gpu";; *) exit 2;; esac
run=/data/userwj/epf-runs
work="$run/nvs_504_1207"
deps=/data/userwj/projects/epf-deps
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
case "$arm" in
  short) head=octree_pixel
    init="$run/source_view_supervision/rgb_teacher_12000/latest.pt"
    opts=(--reference-sources --target-pixel-centers) ;;
  visibility) head=octree_pixel_visibility_only
    init="$run/visibility_fusion/visibility/step_012000.pt"
    opts=(--known-source-intrinsics) ;;
  *) exit 2 ;;
esac
dest="$work/${arm}_$phase"
mkdir -p "$work"
width=504
case "$phase" in
  smoke) extra=(--validation-only --steps 24 --val-limit 4 --save-every 24 --refit-training-scale) ;;
  train) test -s "$work/${arm}_smoke/val_000024.json"
    python - "$work" "$arm" <<'PY'
import json, sys
from pathlib import Path
root, arm = Path(sys.argv[1]), sys.argv[2]
a = json.loads((root / (arm + "_smoke/val_000024.json")).read_text())
b = json.loads((root / (arm + "_replay/val_000000.json")).read_text())
assert len(a) == len(b) == 4
for x, y in zip(a, b):
    assert (x["sequence"], x["frame"]) == (y["sequence"], y["frame"])
    assert all(abs(x[k] - y[k]) < .002 for k in ("matched_psnr", "zero_psnr"))
PY
    extra=(--validation-only --steps 12000 --val-limit 144 --save-every 4000 --refit-training-scale) ;;
  replay) init="$work/${arm}_smoke/step_000024.pt"
    extra=(--validation-only --steps 0 --val-limit 4) ;;
  base224|base504)
    width=${phase#base}
    extra=(--steps 0 --validation-only --val-limit 144) ;;
  scratch224|scratch504)
    [[ "$arm" == visibility ]]
    width=${phase#scratch}
    init="$work/$phase/step_012000.pt"
    extra=(--steps 0) ;;
  test224) width=224
    extra=(--steps 0) ;;
  test) init="$work/${arm}_train/step_012000.pt"
    extra=(--steps 0) ;;
  *) exit 2 ;;
esac
exec 9>"$run/epf-gpu$gpu.lock"
flock 9
sha256sum "$init" "$run/eventscape_realm_20k/geometry/latest.pt" > "$dest.sha256"
python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
    "$run/eventscape_realm_20k/geometry/latest.pt" "$dest" --eventscape-root /data/userwj/datasets/EventScape \
    --eventscape-cameras "$run/eventscape_rgbd_cameras" --dsec-temporal-cameras "$run/dsec_temporal_cameras" \
    --geometry predicted --head "$head" --target-offset 4 --seed 11 --lr 1e-4 --lpips --image-size "$width" \
    --init-head "$init" "${opts[@]}" "${extra[@]}"
