#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
arm=${1:?gray or supervised}
case "$arm" in gray) gpu=0 ;; supervised) gpu=1 ;; *) exit 2 ;; esac
export CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
exec 9>"$run/epf-gpu$gpu.lock"
flock 9
work="$run/ray_heads_1208"
weight="$work/${arm}_train/step_012000.pt"
python - "$work" "$weight" "$arm" <<'CHECK'
import json,sys,hashlib,pathlib
root,weight,arm=sys.argv[1:]
r=json.loads((pathlib.Path(root)/'refine.json').read_text())[arm]
with open(weight,'rb') as f: assert r['selected'] and hashlib.file_digest(f,'sha256').hexdigest()==r['sha256']
CHECK
for split in validation holdout; do
    folder="$work/inceventgs_$split/$arm"
    mkdir -p "$folder"
    clips=(dsec_zurich_01_a_2 dsec_zurich_01_b_2 dsec_zurich_city_01_c_2)
    if [[ "$split" == holdout ]]; then clips=(dsec_thun_00_a_2 eventscape_town05_seq0_0 eventscape_town05_seq1_0); fi
    for clip in "${clips[@]}"; do
        dataset="$EPF_DSEC"
        prefix=14
        if [[ "$clip" == dsec_zurich_city_01_c_2 ]]; then prefix=28; fi
        if [[ "$clip" == eventscape_* ]]; then dataset=/data/userwj/datasets/EventScape/Town05_test.zip; fi
        python -u evaluate_inceventgs_pair.py "$run/inceventgs/$clip" "$run/inceventgs/${clip}_holdout$prefix" \
            "$dataset" "$EPF_ASSETS" "$weight" "$folder/$clip.json" "$folder/$clip.png" \
            --zero-control --audit-orientation-gauge all
    done
done
