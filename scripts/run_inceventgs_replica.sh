#!/usr/bin/env bash
# Register and fit Replica using the released scene configurations.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
scene="${1:?Provide a Replica scene}"
case "$scene" in office0|office2|office3|room0|room2) ;; *) exit 2 ;; esac
mode="${2:-check}"
case "$mode" in check|run) ;; *) exit 2 ;; esac
gpu="${3:-0}"
case "$gpu" in 0|1) ;; *) exit 2 ;; esac
repo="$PWD"
deps=/data/userwj/projects/epf-deps
root="/data/userwj/datasets/event_replica/$scene"
run="/data/userwj/epf-runs"
out="$run/inceventgs/replica_official/$scene"
weights="$EPF_ASSETS/inceventgs_marigold"
mkdir -p "$out"
export PYTHONPATH="$deps/inceventgs-python:$PYTHONPATH"
cd "$deps/IncEventGS"
if [[ "$mode" == check ]]; then
    CUDA_VISIBLE_DEVICES='' python - "$scene" "$root" "$out" "$weights" \
        "$repo/results/replica_epf/$scene/results.json" <<'PY'
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml

from config import load_config
from datasets.dataset import get_dataset

name, root, output, weights, epf = sys.argv[1:]
path = f'configs/SimuEvent/replica_{name}.yaml'
config = load_config(path)
if config['use_gt_pose_to_opt'] or config['mapping']['use_rgb_loss'] or not config['evaluate_img']:
    raise ValueError('Expected the published event-only optimization and upstream image evaluation')
config['data'].update(datadir=root, output=output, exp_name='event_only', num_workers=0)
config['depthEst_pretrained_model_path'] = weights
out, root = Path(output), Path(root)
(out/'event_only/img_eval/gt').mkdir(parents=True, exist_ok=True)
dataset = get_dataset(config)
reference = json.loads(Path(epf).read_text())
fit = reference['upstream_fit_frames']
query = [row['target_frame'] for row in reference['rows']]
if (list(dataset.val_img_idx) != query or len(dataset)!=len(reference['trajectory']['frames'])
        or not np.array_equal(dataset.poses_ts, dataset.original_gt_poses_ts[fit])
        or not np.array_equal(dataset.poses_ts[1:],reference['trajectory']['timestamps_seconds'])):
    raise ValueError('The IncEventGS loader and existing EPF reference disagree on fit or query timestamps')

def digest(path):
    with Path(path).open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()

if digest(path) != reference['config_sha256'] or digest(root/'traj.txt') != reference['reference_pose_sha256']:
    raise ValueError('The official Replica config or reference trajectory changed since EPF evaluation')
registered = dict(scene=name, upstream_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                  official_config_sha256=digest(path), epf_evaluation_sha256=digest(epf),
                  marigold_sources_sha256=digest(Path(weights)/'unet/diffusion_pytorch_model.safetensors'),
                  train_frames=fit, query_frames=query, source_events_loaded=len(dataset.events),
                  source_events_span_seconds=float(dataset.events[-1,2]-dataset.events[0,2]),
                  query_policy='held-out RGB targets interleaved with the official event fitting span')
with (out/'config.yaml').open('x') as stream:
    yaml.safe_dump(config, stream, sort_keys=False)
registered['resolved_config_sha256'] = digest(out/'config.yaml')
with (out/'cohort.json').open('x') as stream:
    json.dump(registered, stream, indent=2, allow_nan=False)
    stream.write('\n')
print(name, len(fit), len(query), len(dataset.events))
PY
    exit
fi

test -s "$out/cohort.json"
test -s "$weights/unet/diffusion_pytorch_model.safetensors"
test -s "$weights/marigold_depth_estimation.py"
python - "$out" <<'PY'
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys

out = Path(sys.argv[1])
cohort = json.loads((out / 'cohort.json').read_text())
with (out / 'config.yaml').open('rb') as stream:
    checksum = file_digest(stream, 'sha256').hexdigest()
if (checksum != cohort['resolved_config_sha256']
        or subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip() != cohort['upstream_commit']):
    raise ValueError('The resolved official configuration or upstream revision changed')
PY
export CUDA_VISIBLE_DEVICES="$gpu"
export TORCH_EXTENSIONS_DIR="$run/inceventgs/torch_extensions/gpu$gpu"
mkdir -p "$TORCH_EXTENSIONS_DIR"
exec 9>"$run/epf-gpu${gpu}.lock"
flock 9
/usr/bin/time -f 'elapsed_seconds=%e max_rss_kib=%M' -o "$out/runtime.log" \
    python -u main.py --config "$out/config.yaml" > "$out/optimization.log" 2>&1
