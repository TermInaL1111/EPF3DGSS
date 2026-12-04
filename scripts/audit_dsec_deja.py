"""Replay the same DSEC event-grid pixels with paired teacher and student resolutions."""
import argparse
from contextlib import closing
from hashlib import file_digest
import json
from pathlib import Path
from statistics import fmean
from time import monotonic

import cv2
import numpy as np
import torch
from torch.nn.functional import interpolate

from dsec_data import DSECSequence, camera_matrix
from dvlt.common.geometry import umeyama_alignment
from dvlt.common.rays import rays_to_pose
from dvlt.metric.pose import compute_pose_metrics
from evaluate_dsec_temporal_geometry import (align_pointmap, depth_scores, project_points, reference_depth,
                                              rgb_remap, teacher_input)
from event_dvlt import EventDVLT, load_rgb, voxelize


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def aligned(pred, gt):
    # Match the native RGB re-evaluation including NumPy's even-sample median convention.
    p, g = pred.double(), gt.double()
    scale = g.quantile(.5) / p.quantile(.5)
    depth = (scale*p + (g-scale*p).quantile(.5)).clamp_min(1e-6)
    return float(((depth-g).abs()/g).mean()), float((torch.maximum(depth/g, g/depth)<1.25).double().mean())


def metrics(raw, depth, mask, target, truth, poses, calibration, width, height):
    p, g = depth[mask], target[mask]
    result = depth_scores(p, g)
    result['unscaled_absrel'] = float(((p-g).abs()/g).mean())
    result['window_affine_absrel'], result['window_affine_delta1'] = aligned(p, g)
    views = [aligned(z[m], t[m]) for z, t, m in zip(depth, target, mask, strict=True) if m.any()]
    result['view_affine_absrel'], result['view_affine_delta1'] = map(fmean, zip(*views))
    rays = raw['rays'].float()
    cameras, k = rays_to_pose(rays, torch.ones_like(rays[..., 0]), height, width, 14)
    cameras = torch.linalg.solve(cameras[0, 0], cameras[0])
    k = k[0].clone()
    ratio = k.new_tensor([640/width, 480/height])
    k[:, :2, :2] *= ratio[:, None]
    k[:, :2, 2] = (k[:, :2, 2]+.5)*ratio-.5
    result['fx_ratio'] = float((k[:, 0, 0]/calibration[:, 0, 0]).median())
    for label, intrinsics in [('predicted', k), ('calibrated', calibration)]:
        points = project_points(depth, cameras, intrinsics, mask)
        error = (align_pointmap(points, truth)-truth).norm(dim=-1)/truth.norm(dim=-1).clamp_min(1e-8)
        result[label+'_point_absrel'] = float(error.mean())
        result[label+'_inlier25'] = float((error < .25).float().mean())
    x, y = cameras[:, :3, 3].double(), poses[:, :3, 3].double()
    rotation, translation, scale = umeyama_alignment(x.T, y.T)
    result['ate_m'] = float((scale*(x @ rotation.T)+translation-y).square().sum(-1).mean().sqrt())
    result['auc20'] = float(compute_pose_metrics(cameras.double(), poses.double(), thresholds=(20,))['Auc_20'])
    return result


@torch.inference_mode()
def run(args):
    start = monotonic()
    width, height = args.width, args.width*3//4
    run = args.work
    paths = dict(clips=run/'dsec_temporal_geometry_clips.json', lidar=run/'dsec_temporal_geometry_lidar.json',
                 reference=run/'dsec_temporal_geometry_teacher.json', teacher=args.assets/'dvlt.safetensors',
                 student=run/'eventscape_realm_20k/geometry/latest.pt')
    read = lambda name: json.loads(paths[name].read_bytes())
    clips, lidar = read('clips'), read('lidar')['sequences']
    old = {(r['sequence'], r['start']): r for r in read('reference')['rows']}
    state = torch.load(paths['student'], map_location='cpu', weights_only=True)
    assert state['step'] == 20000 and not state['config']['f3']
    assert not set(clips['sequences']).intersection(state['config']['train'])
    student = EventDVLT(args.assets).cuda().eval()
    missing = student.load_state_dict(state['model'], strict=False)
    assert not missing.unexpected_keys
    assert not any(p.requires_grad and n in missing.missing_keys and not n.startswith(
        ('event_adapter.', 'gs_head.', 'geometry_features.', 'field_features.', 'log_metric_scale'))
        for n, p in student.named_parameters())
    teacher = load_rgb(args.assets)
    teacher.inference_steps = 16
    rows = []
    for name, seq in clips['sequences'].items():
        with closing(DSECSequence(args.root, name, window_us=50000, monocular=True)) as data:
            grid, support = rgb_remap(data.calib)
            low = cv2.resize(support.astype(np.float32), (224,168), interpolation=cv2.INTER_AREA)
            mask = cv2.resize((low >= 1-1e-6).astype(np.float32), (640,480), interpolation=cv2.INTER_LINEAR)
            support = torch.as_tensor(mask >= 1-1e-6, device='cuda')
            k = torch.as_tensor(camera_matrix(data.calib['intrinsics']['camRect0']['camera_matrix']),
                                device='cuda', dtype=torch.float32).expand(18,-1,-1)
            for frames in seq['windows']:
                ref = old[name,frames[0]]
                pose = lidar[name][str(frames[0])]
                assert pose['frames'] == ref['frames'] == frames and len(frames) == 18
                poses = torch.as_tensor(pose['event_c2w'], device='cuda', dtype=torch.float32)
                gt = torch.as_tensor(np.stack([reference_depth(data,i) for i in frames]), device='cuda')
                valid = (gt>=.1) & (gt<=50) & support
                assert int(valid.sum()) == ref['scored_pixels']
                truth = project_points(gt, poses, k, valid)
                voxel = torch.stack([voxelize(data.packet(0,i)) for i in frames])[None].cuda()
                field = voxel.new_zeros((1,18,32,96,128))
                rgb = teacher_input(data, frames, grid, (width,height))
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    tokens, pos, _ = student.geometry(voxel, field, steps=16, image_size=(height,width))
                    outputs = dict(student=student.backbone._decode(tokens,height,width,1,18,pos),
                                   teacher=teacher.forward_inference(rgb))
                row = dict(sequence=name, frames=frames, pixels=int(valid.sum()))
                for arm, raw in outputs.items():
                    z = interpolate(raw['depth'][0].float().permute(0,3,1,2), size=(480,640),
                                    mode='bilinear', align_corners=False)[:,0]
                    assert torch.isfinite(z[valid]).all() and (z[valid]>0).all()
                    row[arm] = metrics(raw, z, valid, gt, truth, poses, k, width, height)
                rows.append(row)
                if len(rows) == args.limit:
                    break
        print(name, len(rows), round(monotonic()-start,1), flush=True)
        if len(rows) == args.limit:
            break
    assert len(rows) == (args.limit or len(old))
    scores = {a:{m:fmean(r[a][m] for r in rows) for m in rows[0][a]} for a in ('student','teacher')}
    report = dict(size=[width,height], steps=16, windows=len(rows), sha256={a:digest(p) for a,p in paths.items()},
                  seconds=monotonic()-start, scores=scores, rows=rows)
    print(scores, flush=True)
    tmp = args.output.with_suffix('.tmp')
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    tmp.replace(args.output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root','assets','work','output'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--width', type=int, choices=[224,504], required=True)
    parser.add_argument('--limit', type=int)
    run(parser.parse_args())
