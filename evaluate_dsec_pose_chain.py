"""Compare direct and stitched pose estimation on the same DSEC event times."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean, median
from time import perf_counter

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from dsec_data import DSECSequence
from dvlt.common.geometry import umeyama_alignment
from dvlt.common.rays import rays_to_pose
from dvlt.metric.pose import compute_pose_metrics
from evaluate_tumvie_trajectory import append_clip
from event_dvlt import EventDVLT, load_scene_weights, voxelize


ARMS = ('direct_two','direct_six','chain_four')


def endpoint_scores(predicted, reference):
    endpoints = predicted[[0,-1]]
    expected = reference[[0,-1]]
    rotation = Rotation.from_matrix(expected[-1,:3,:3].T @ endpoints[-1,:3,:3])
    translation = endpoints[-1,:3,3]
    target = expected[-1,:3,3]
    norm = np.linalg.norm(translation)*np.linalg.norm(target)
    if norm <= 1e-10:
        raise ValueError('Degenerate endpoint translation direction')
    direction = np.rad2deg(np.arccos(np.clip(translation@target/norm,-1,1)))
    pair_metrics = compute_pose_metrics(torch.from_numpy(endpoints),torch.from_numpy(expected),thresholds=(3,20,30))
    return dict(endpoint_rotation_deg=float(np.rad2deg(rotation.magnitude())),
                endpoint_translation_direction_deg=float(direction),
                **{f'endpoint_auc{a}':float(pair_metrics[f'Auc_{a}']) for a in (3,20,30)})


def score_trajectory(predicted, reference):
    measurements = endpoint_scores(predicted,reference)
    if len(predicted) > 2:
        estimates = torch.from_numpy(predicted)
        target = torch.from_numpy(reference)
        x,y = estimates[:,:3,3],target[:,:3,3]
        rotation,translation,scale = umeyama_alignment(x.T,y.T)
        error = torch.linalg.vector_norm(scale*x@rotation.T+translation-y,dim=-1)
        pose = compute_pose_metrics(estimates,target,thresholds=(3,20,30))
        measurements.update(ate_m=float(error.square().mean().sqrt()),
                            **{f'all_pairs_auc{a}':float(pose[f'Auc_{a}']) for a in (3,20,30)})
    return measurements


@torch.inference_mode()
def evaluate(args, manifest):
    model = EventDVLT(args.assets).cuda().eval()
    steps,use_f3 = load_scene_weights(model,torch.load(args.weights,map_location='cpu',weights_only=True))
    if use_f3:
        raise ValueError('DSEC chaining uses the frozen no-F³ EPF model')

    def predict(voxel):
        views = voxel.shape[1]
        field = voxel.new_zeros((1,views,32,96,128))
        with torch.autocast('cuda',dtype=torch.bfloat16):
            tokens,pos,_ = model.geometry(voxel,field,steps=steps)
            raw = model.backbone._decode(tokens,168,224,1,views,pos)
        rays = raw['rays'].float()
        pose,_ = rays_to_pose(rays,torch.ones_like(rays[...,0]),168,224,14)
        pose = pose[0].double().cpu().numpy()
        return np.linalg.solve(pose[:1],pose)

    def solve(arm, voxel):
        scales = []
        if arm == 'direct_two':
            pose = predict(voxel[:,[0,-1]])
        elif arm == 'direct_six':
            pose = predict(voxel)
        else:
            pose = None
            for start in range(voxel.shape[1]-3):
                pose,scale = append_clip(pose,predict(voxel[:,start:start+4]),start)
                scales.append(scale)
        return pose,scales

    rows = []
    for group in ('validation','geometry_development','strict_holdout'):
        for name,windows in manifest.get(group,{}).items():
            if name in manifest['excluded_strict_holdout']:
                raise ValueError('The chain experiment must exclude strict holdout')
            with closing(DSECSequence(args.root,name,window_us=manifest['event_window_us'],monocular=True)) as source:
                for window in windows:
                    frames = window['frames']
                    times = source.times[frames]
                    voxel = torch.stack([voxelize(source.packet(0,i)) for i in frames])[None].cuda()
                    reference = np.asarray(window['event_c2w'])
                    if not rows:
                        for shape in (2,4,6):
                            predict(voxel[:,:shape])
                    arms = {}
                    for arm in ARMS:
                        torch.cuda.synchronize()
                        start = perf_counter()
                        try:
                            pose,scales = solve(arm,voxel)
                            torch.cuda.synchronize()
                            elapsed = perf_counter()-start
                            arms[arm] = dict(scores=score_trajectory(pose,reference),event_c2w=pose.tolist(),
                                             overlap_scale_factors=scales,forward_seconds=elapsed)
                        except ValueError as error:
                            arms[arm] = dict(error=str(error))
                    rows.append(dict(split=group,sequence=name,frames=frames,timestamps_us=times.tolist(),
                                     reference_event_c2w=window['event_c2w'],arms=arms))
                    if args.limit and len(rows) >= args.limit:
                        return rows,steps
            print(name,len(rows),'windows',flush=True)
    return rows,steps


def summarize(rows):
    summary = {}
    for group in sorted({row['split'] for row in rows}):
        items = [row for row in rows if row['split']==group]
        paired = [row for row in items if all('scores' in row['arms'][arm] for arm in ARMS)]
        scores = {}
        for arm in ARMS:
            usable = [row['arms'][arm] for row in paired]
            if usable:
                scores[arm] = {metric:fmean(row['scores'][metric] for row in usable) for metric in usable[0]['scores']}
                scores[arm]['forward_seconds_median'] = median(row['forward_seconds'] for row in usable)
        summary[group] = dict(windows=len(items),paired_windows=len(paired),
                              failures={arm:sum('error' in row['arms'][arm] for row in items) for arm in ARMS},
                              sequences=sorted({row['sequence'] for row in items}),scores=scores)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','assets','weights','manifest','out'):
        p.add_argument(key,type=Path)
    p.add_argument('--limit',type=int)
    args = p.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if tuple(manifest['source_offsets'])!=(0,10,20,30,40,50):
        p.error('Expected six evenly spaced event timestamps over 50 DSEC frames')
    rows,steps = evaluate(args,manifest)
    report = dict(event_window_us=manifest['event_window_us'],steps=steps,
                  weights_sha256=sha256(args.weights.read_bytes()).hexdigest(),
                  manifest_sha256=sha256(args.manifest.read_bytes()).hexdigest(),summary=summarize(rows),rows=rows)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
