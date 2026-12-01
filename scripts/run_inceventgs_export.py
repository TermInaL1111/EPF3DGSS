"""Run unmodified IncEventGS and save the live gsplat scene for later scoring."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch


def optimize(upstream, path, seed):
    sys.path.insert(0, str(upstream))
    from config import load_config
    from main import SLAM

    config = load_config(str(path))
    if config['use_gt_pose_to_opt'] or config['mapping']['use_rgb_loss'] or not config['opt_pose']:
        raise ValueError('Expected event-only optimization without reference camera inputs')
    output = Path(config['data']['output']) / config['data']['exp_name']
    for name in ('initialization', 'tracking', 'BA', 'global_BA', 'depth_for_new_gs', 'img_eval/gt', 'img_eval/est'):
        (output / name).mkdir(parents=True, exist_ok=True)
    checkpoint = output / 'scene.pt'
    if checkpoint.exists():
        raise FileExistsError(checkpoint)
    shutil.copyfile(path, output / path.name)
    (output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    start = perf_counter()
    slam = SLAM(config)
    slam.run()
    torch.cuda.synchronize()
    duration = perf_counter() - start
    frames = sorted(slam.est_c2w_data)
    source_count = config['data']['training_end_index']
    if set(range(1, source_count)) - set(frames):
        raise ValueError('The optimizer did not return every fitted frame pose')
    result = dict(
        splats={k: p.detach().cpu() for k, p in slam.splats.items()},
        frames=frames,
        timestamps=[float(slam.est_c2w_ts[i]) for i in frames],
        camera_to_world=torch.stack([slam.est_c2w_data[i].detach().cpu() for i in frames]),
        controls={int(i): (float(slam.ctrl_knot_ts_all[i]), pose.detach().cpu().as_subclass(torch.Tensor))
                  for i, pose in slam.ctrl_knot_se3_all.items()},
        config_sha256=sha256(path.read_bytes()).hexdigest(),
        upstream_commit=subprocess.check_output(['git', '-C', str(upstream), 'rev-parse', 'HEAD'],
                                                 text=True).strip(),
        optimization_seconds=duration, seed=seed, background=config['mapping']['background'],
        near_plane=slam.gs_cfg.near_plane, far_plane=slam.gs_cfg.far_plane,
        rasterize_mode='antialiased' if slam.gs_cfg.antialiased else 'classic',
        packed=slam.gs_cfg.packed,
    )
    temporary = checkpoint.with_suffix('.tmp')
    torch.save(result, temporary)
    temporary.replace(checkpoint)
    print(f'Exported {len(frames)} poses and {len(result["splats"]["means"])} splats to {checkpoint}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('upstream', type=Path)
    parser.add_argument('config', type=Path)
    parser.add_argument('--seed', type=int, default=20)
    args = parser.parse_args()
    optimize(args.upstream, args.config, args.seed)
