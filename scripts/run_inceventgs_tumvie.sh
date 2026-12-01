#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
gpu="${EPF_INCEVENTGS_GPU:-0}"
case "$gpu" in 0|1) ;; *) exit 2;; esac
export CUDA_VISIBLE_DEVICES="$gpu"
deps=/data/userwj/projects/epf-deps
export PYTHONPATH="$deps/inceventgs-python:$PYTHONPATH"
prepared="$(realpath -e "$1")"
workspace="$(realpath -m "$2")"
mode="${3:-run}"
case "$mode" in check|run) ;; *) exit 2;; esac
mkdir -p "$workspace"
cd "$deps/IncEventGS"
python - "$prepared" "$workspace" "$EPF_ASSETS/inceventgs_marigold" "$mode" <<'PY'
from pathlib import Path
import sys

from config import load_config
from datasets.dataset import get_dataset
import numpy as np
import yaml

prepared, out, marigold = map(Path,sys.argv[1:4])
mode = sys.argv[4]
cfg = load_config('configs/TUM_VIE/mocap-desk2.yaml')
cfg['data'].update(datadir=str(prepared),output=str(out),exp_name='event_only',num_workers=0)
cfg['depthEst_pretrained_model_path'] = str(marigold)
if cfg['use_gt_pose_to_opt'] or cfg['mapping']['use_rgb_loss']:
    raise ValueError('Expected the upstream event-only pose configuration')
with (out/'tumvie_config.yaml').open('w') as stream:
    yaml.safe_dump(cfg,stream,sort_keys=False)
if mode == 'check':
    dataset = get_dataset(dict(cfg,evaluate_img=False))
    timestamps = dataset.poses_ts
    if len(timestamps)!=40 or not (np.diff(timestamps)>0).all():
        raise ValueError('The official IncEventGS desk2 configuration expects 40 consecutive timestamps')
    print('Upstream TUM-VIE loader:',len(timestamps),'timestamps,',len(dataset.events),'events')
PY
if [[ "$mode" == run ]]; then
    test -s "$EPF_ASSETS/inceventgs_marigold/unet/diffusion_pytorch_model.safetensors"
    test -s "$EPF_ASSETS/inceventgs_marigold/marigold_depth_estimation.py"
    exec 9>"/data/userwj/epf-runs/epf-gpu${gpu}.lock"
    flock 9
    /usr/bin/time -f 'elapsed_seconds=%e max_rss_kib=%M' python -u main.py --config "$workspace/tumvie_config.yaml"
fi
