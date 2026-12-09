#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
work="$run/ray_heads_1208"
arm=${1:?heatmap, frequency, surface, plane or control}
width=${2:-504}
if [[ "$width" == 224 ]]; then
    work="$run/ray_heads_224_1209"
elif [[ "$width" != 504 ]]; then exit 2; fi
if [[ "$width" != 504 && ( "$arm" == detail || "$arm" == single_budget ) ]]; then
    printf '%s\n' 'This experiment uses 504 geometry inputs.' >&2
    exit 2
fi
extra=()
case "$arm" in
    depth) gpu=0; head=ray_depth; lock=0-pixel-transfer ;;
    gray) gpu=1; head=ray_gray; lock=1-pixel-transfer; extra=(--source-raster-weight .5) ;;
    joint) gpu=0; head=ray_joint; lock=0; extra=(--source-raster-weight .5) ;;
    supervised) gpu=1; head=ray_joint; lock=1; extra=(--source-raster-weight .5 --ray-alpha-weight .02 --lpips-weight .1) ;;
    detail) gpu=1; head=ray_joint_detail; lock=1; extra=(--source-raster-weight .5 --ray-alpha-weight .02 --lpips-weight .1) ;;
    surface) gpu=0; head=ray_surface; lock=0 ;;
    plane) gpu=1; head=ray_plane; lock=1 ;;
    heatmap) gpu=0; head=ray_heatmap; lock=0-pixel-transfer ;;
    single_budget) gpu=0; head=ray_single_budget; lock=0 ;;
    frequency) gpu=1; head=ray_frequency; lock=1-pixel-transfer ;;
    control) gpu=0; head=octree_pixel_visibility_pixel_attributes; lock=0 ;;
    *) exit 2 ;;
esac
if [[ "$width" == 224 && "$arm" == supervised ]]; then gpu=0; lock=0-pixel-transfer; fi
export CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
mkdir -p "$work"
exec 9>"$run/epf-gpu$lock.lock"
flock 9
geometry="$run/eventscape_realm_20k/geometry/latest.pt"
sha256sum "$geometry" "$run/dsec_temporal_cameras/"{train,val,test}.json "$run/eventscape_rgbd_cameras/"{train,val,test}.json > "$work/$arm.inputs.sha256"
fit() {
    local phase=$1
    shift
    if [[ "$phase" != reload ]]; then
        set -- "$@" "${extra[@]}"
        case "$arm" in depth|gray|joint|supervised|detail) set -- "$@" --report-source-depth ;; esac
    fi
    python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" "$geometry" "$work/${arm}_$phase" \
        --eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$run/eventscape_rgbd_cameras" \
        --dsec-temporal-cameras "$run/dsec_temporal_cameras" --geometry predicted --known-source-intrinsics \
        --head "$head" --target-offset 4 --image-size "$width" --seed 11 --lpips --lr 0.0003 --validation-only "$@"
}
fit smoke --steps 24 --save-every 24 --val-limit 4 --mse-weight 1
fit reload --steps 0 --init-head "$work/${arm}_smoke/step_000024.pt" --val-limit 4
python - "$work" "$arm" <<'PY'
import json,sys
from pathlib import Path
root, arm = Path(sys.argv[1]), sys.argv[2]
a,b = [json.loads((root/f'{arm}_{stage}'/f'val_{step:06d}.json').read_text()) for stage,step in [('smoke',24),('reload',0)]]
assert len(a)==len(b)==4
for x,y in zip(a,b):
    assert all(x[k]==y[k] for k in ('sequence','frame','matched_gaussian_count','zero_gaussian_count'))
    assert all(abs(x[k]-y[k])<.002 for k in ('matched_psnr','zero_psnr'))
PY
if [[ "$arm" =~ ^(surface|plane|depth|gray|joint|supervised|detail)$ ]]; then
    python - "$work" "$arm" "$width" <<'PYTEST'
import json, sys
from pathlib import Path
root, arm = Path(sys.argv[1]), sys.argv[2]
path = root / f'{arm}_smoke'
initial = json.loads((path/'initial_parameters.json').read_text())
ref = root if sys.argv[3]=='504' else root.parent/'ray_heads_1208'
base = json.loads((ref/'heatmap_train/initial_parameters.json').read_text())
assert all(initial[k]==v for k,v in base.items())
rows = [json.loads(line) for line in (path/'train.jsonl').read_text().splitlines()]
if arm not in ('surface','plane'):
    plane = ref/'plane_smoke'
    assert all(initial[k]==v for k,v in json.loads((plane/'initial_parameters.json').read_text()).items())
    a,b = [json.loads((p/'val_000000.json').read_text()) for p in (plane,path)]
    if sys.argv[3]=='504': assert max(abs(x[k]-y[k]) for x,y in zip(a,b,strict=True) for k in ('matched_psnr','zero_psnr'))<.002
    for name in ('disparity','radiance'):
        if any(k.startswith('gs_head.'+name+'.') for k in initial):
            assert any(v>0 for r in rows for k,v in r.get('parameter_grad_norms',{}).items()
                       if k.startswith('gs_head.'+name+'.'))
    if arm!='depth':
        assert any(r['aligned_source_pixels']>0 for r in rows)
    if arm in ('supervised','detail'):
        assert all(r['ray_alpha_loss']>=0 and r['lpips_loss']>0 for r in rows)
for branch in ('geometry','texture'):
    assert any(v>0 for r in rows for k,v in r.get('parameter_grad_norms',{}).items()
               if k.startswith('gs_head.background.'+branch+'.'))
assert all(r['matched_gaussian_count']==192000 for r in json.loads((path/'val_000024.json').read_text()))
PYTEST
fi
if [[ "$arm" == detail ]]; then
    python - "$work" <<'PYDETAIL'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
candidate = root / 'detail_smoke'
read = lambda path: json.loads(path.read_text())
initial = read(candidate / 'initial_parameters.json')
baseline = read(root / 'supervised_smoke/initial_parameters.json')
assert {k: v for k, v in initial.items() if not k.startswith('gs_head.detail_radiance.')} == baseline
for first, second in zip(read(candidate / 'val_000000.json'),
                         read(root / 'supervised_smoke/val_000000.json'), strict=True):
    assert all(first[key] == second[key] for key in ('sequence', 'frame', 'sources', 'target'))
    assert all(abs(first[key] - second[key]) < .002 for key in ('matched_psnr', 'zero_psnr'))
records = [json.loads(line) for line in (candidate / 'train.jsonl').read_text().splitlines()]
assert any(v > 0 for row in records for k, v in row.get('parameter_grad_norms', {}).items()
           if k.startswith('gs_head.detail_radiance.'))
PYDETAIL
fi
if [[ "$arm" == single_budget ]]; then
    python - "$work" <<'PYBUDGET'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
candidate = root / 'single_budget_smoke'
initial = json.loads((candidate / 'initial_parameters.json').read_text())
baseline = json.loads((root / 'plane_train/initial_parameters.json').read_text())
assert initial == {key: value for key, value in baseline.items() if not key.startswith('gs_head.background.')}
rows = json.loads((candidate / 'val_000024.json').read_text())
assert len(rows) == 4
assert all(row['matched_gaussian_count'] == row['zero_gaussian_count'] == 192000 for row in rows)
PYBUDGET
fi
fit train --steps 12000 --save-every 4000 --val-limit 144 --mse-weight 1
folder="$work/${arm}_train"
python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
    "$deps/fast-feature-fields" "$folder/step_012000.pt" "$folder/wide.json" --assets "$EPF_ASSETS" \
    --report-source-geometry --report-coverage --preview "$folder/wide.png" --sequences zurich_city_01_{a,b,c,d,e,f}
