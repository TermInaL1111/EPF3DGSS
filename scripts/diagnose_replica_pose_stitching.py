"""Compare Replica clip and whole-trajectory pose errors without using reference poses to stitch."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from statistics import fmean
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import torch
import yaml

from evaluate_replica_epf import cohort, load_voxels, predict_trace_clips
from evaluate_tumvie_trajectory import append_clip
from event_dvlt import EventDVLT, load_scene_weights
from scripts.review_inceventgs_archive import sim3_errors


def rmse(errors):
    return float(np.sqrt(np.square(errors).mean()))


def fused_trace(clips, length, baseline):
    """Find each clip's Sim(3) gauge from common predicted timestamps."""
    motion = float(np.median(np.linalg.norm(np.diff(baseline[:, :3, 3], axis=0),axis=1)))
    if motion <= 1e-10:
        raise ValueError('Cannot align a stationary prediction')
    offsets = []
    edges = []
    for i,(start, local) in enumerate(clips):
        anchor = baseline[start:start+len(local)]
        rotation = Rotation.from_matrix(anchor[:,:3,:3] @ local[:,:3,:3].transpose(0,2,1)).mean()
        xyz = rotation.apply(local[:,:3,3])
        fixed = anchor[:,:3,3]
        centered = xyz - xyz.mean(0)
        scale = (centered * (fixed-fixed.mean(0))).sum() / max(np.square(centered).sum(),1e-12)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f'Nonpositive overlap scale at {start}')
        offsets.append(np.r_[rotation.as_rotvec(), fixed.mean(0) - scale*xyz.mean(0), np.log(scale)])
        for j,(earlier, old) in enumerate(clips[:i]):
            end = min(earlier + len(old), start + len(local))
            if end > start:
                edges.append((j,i,slice(start-earlier,end-earlier),slice(0,end-start)))

    def convert(parameters):
        gauges = np.vstack((np.zeros(7),parameters.reshape(-1,7)))
        result = []
        for (_,clip), parameters in zip(clips,gauges,strict=True):
            rotation = Rotation.from_rotvec(parameters[:3])
            xyz = np.exp(parameters[6]) * rotation.apply(clip[:,:3,3]) + parameters[3:6]
            result.append((xyz, rotation.as_matrix() @ clip[:,:3,:3]))
        return result

    def residual(parameters):
        transformed = convert(parameters)
        residuals = []
        for a,b,ai,bi in edges:
            ax,ar = transformed[a]
            bx,br = transformed[b]
            residuals.append(((ax[ai] - bx[bi])/motion).ravel())
            relative = ar[ai] @ br[bi].transpose(0,2,1)
            residuals.append(Rotation.from_matrix(relative).as_rotvec().ravel())
        return np.concatenate(residuals)

    initial = np.array(offsets[1:]).ravel()
    solution = least_squares(residual,initial,loss='soft_l1',max_nfev=120)
    trajectories = convert(solution.x)
    centers = np.empty((length,3))
    for frame in range(length):
        estimates = [xyz[frame-start] for (start, clip),(xyz,_) in zip(clips,trajectories,strict=True)
                     if start <= frame < start+len(clip)]
        centers[frame] = np.mean(estimates,axis=0)
    return centers, float(solution.cost), bool(solution.success)


@torch.inference_mode()
def evaluate(args):
    summary = {}
    model = EventDVLT(args.assets).cuda().eval()
    steps, f3 = load_scene_weights(model,torch.load(args.weights,map_location='cpu',weights_only=True))
    if f3:
        raise ValueError('Expected the no-F³ EPF checkpoint')
    for scene in args.scenes:
        root = args.root / scene
        config = yaml.safe_load((args.configs/f'replica_{scene}.yaml').read_text())
        times = np.loadtxt(root/'poses_ts.txt')
        reference = np.loadtxt(root/'traj.txt').reshape(-1,4,4)
        fit, _, _ = cohort(config,len(times))
        tracked = fit[1:]
        expected = reference[tracked,:3,3]
        raster = config['cam']
        stream = np.load(root/'event_threshold_0.1/gray_events_data.npy',mmap_mode='r')
        voxels = load_voxels(stream,times,fit,(raster['W'],raster['H']))
        clips = list(predict_trace_clips(model,voxels,tracked,steps))
        sequential = None
        local = []
        for start, poses in clips:
            sequential, _ = append_clip(sequential,poses,start)
            selected = expected[start:start+len(poses)]
            errors,_ = sim3_errors(poses[:,:3,3],selected)
            local.append(dict(start=int(tracked[start]), end=int(tracked[start+len(poses)-1]),
                              ate_m=rmse(errors), predicted_c2w=poses.tolist()))
        timer = perf_counter()
        global_centers, cost, converged = fused_trace(clips,len(tracked),sequential)
        seconds = perf_counter()-timer
        archived = json.loads((args.baseline/scene/'results.json').read_text())['trajectory']
        previous = archived['ate_m']
        base = rmse(sim3_errors(sequential[:,:3,3],expected)[0])
        if abs(previous-base) > .0001:
            raise ValueError(f'{scene}: could not replay the existing stitched trajectory')
        summary[scene] = dict(
            frames=tracked.tolist(), reference_centers=expected.tolist(), clips=local,
            local_ate_m=fmean(c['ate_m'] for c in local), sequential_ate_m=base,
            joint_ate_m=rmse(sim3_errors(global_centers,expected)[0]), convergence=converged,
            joint_cost=cost, joint_seconds=seconds, joint_centers=global_centers.tolist(),
            sequential_centers=sequential[:,:3,3].tolist(),
        )
        print(scene,summary[scene]['local_ate_m'],base,summary[scene]['joint_ate_m'],flush=True)
    with args.weights.open('rb') as stream:
        checksum = file_digest(stream,'sha256').hexdigest()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(dict(weights_sha256=checksum, results=summary),stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','configs','assets','weights','baseline','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('scenes',nargs='+')
    evaluate(parser.parse_args())
